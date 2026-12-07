"""
Build the 2J_SS cell table from Sylvia Spruytte's parameter file (thermal/ss_tandem.py; spec
docs/tpv_ss_tandem_cell_spec.md, section 5).

    python tools/generate_ss_tandem_table.py --params data/ss_tandem_params.json --out data/ss_tandem_2J.npz [--plot-maps]

Axes from the parameter file's grid: T_design_C, dEg_eV (bottom-gap offset) and dT_emitter_C = T_emitter -
T_design (the offset, not the absolute emitter temperature, so the efficiency kink at T_emitter = T_design, where
the current-limiting junction switches, always sits on a grid node). Arrays: Eb_opt[T_design], Et[T_design, dEg]
(top gap of the designed cell), eta_inband[T_design, dEg, dT] (what the optimizer uses), and for reporting only
eta_total, P_max, Q_above, Q_below, T_cell_C (blackbody spectrum).

Self-check (the script exits non-zero if it fails): at >= 300 random off-grid points, the table interpolation
(ss_tandem.Table, the same lookup the 2J_SS case uses) vs the direct model: max |error| <= 0.15 pt in eta_inband
and <= 0.001 eV in Eb_opt. Writes the .npz (axes, arrays, meta JSON: the parameter file, generator version, date,
git commit, self-check) and <out>_design.csv (design points: dEg = 0, dT = 0).
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thermal import ss_tandem as S                       # noqa: E402

ARRAYS = ('eta_inband', 'eta_total', 'P_max', 'Q_above', 'Q_below', 'T_cell_C')


def build(params_path, out, workers=None, n_check=300, seed=0, plot_maps=False, say=print):
    t0 = time.perf_counter()
    p, pf = S.load_params(params_path)
    pd = asdict(p)
    if p.n_junctions != 2:
        raise SystemExit(f"n_junctions = {p.n_junctions}: the design rule and table are 2-junction only")
    T_ax, dE_ax, dT_ax = (S.axis(pf['grid'][k]) for k in ('T_design_C', 'dEg_eV', 'dT_emitter_C'))
    say(f"{pf.get('label')}: grid {len(T_ax)} T_design x {len(dE_ax)} dEg x {len(dT_ax)} dT "
        f"= {len(T_ax) * len(dE_ax) * len(dT_ax):,} cells")
    workers = workers or min(os.cpu_count() or 1, 20)
    with ProcessPoolExecutor(workers) as ex:
        blocks = list(ex.map(S.table_block, [(float(t), dE_ax, dT_ax, pd) for t in T_ax]))
        t_tab = time.perf_counter() - t0
        say(f"table: {t_tab:.1f} s")
        # self-check at random off-grid points against the direct model
        rng = np.random.default_rng(seed)
        pts = np.column_stack([rng.uniform(T_ax[0], T_ax[-1], n_check), rng.uniform(dE_ax[0], dE_ax[-1], n_check),
                               rng.uniform(dT_ax[0], dT_ax[-1], n_check)])
        direct = list(ex.map(S.direct_point, [(float(a), float(b), float(c), pd) for a, b, c in pts], chunksize=4))
    data = dict(T_design_C=T_ax, dEg_eV=dE_ax, dT_emitter_C=dT_ax,
                Eb_opt=np.array([b['Eb_opt'] for b in blocks]), Et=np.array([b['Et'] for b in blocks]))
    for k in ARRAYS:
        data[k] = np.array([b[k] for b in blocks])
    meta = dict(params=pf, label=pf.get('label'), source=pf.get('source'), generator_version=S.GENERATOR_VERSION,
                date=S.today(), git_commit=S.git_commit(), params_file=os.path.abspath(params_path))
    tmp = out + '.tmp.npz'
    np.savez_compressed(tmp, meta=json.dumps(meta), **data)
    tab = S.Table(tmp)
    eta_tab = np.array([tab.eta_inband(T_d + dT, T_d, dE) for T_d, dE, dT in pts]).ravel()
    eb_tab = tab.Eb_spline(pts[:, 0])
    eta_dir = np.array([d[1] for d in direct])
    eb_dir = np.array([d[0] for d in direct])
    e_eta = (eta_tab - eta_dir) * 100
    e_eb = eb_tab - eb_dir
    check = dict(n_points=int(n_check), seed=int(seed), eta_inband_max_pt=float(np.abs(e_eta).max()),
                 eta_inband_rms_pt=float(np.sqrt(np.mean(e_eta ** 2))), Eb_opt_max_eV=float(np.abs(e_eb).max()),
                 limits=dict(eta_inband_max_pt=0.15, Eb_opt_max_eV=0.001))
    check['passed'] = bool(check['eta_inband_max_pt'] <= 0.15 and check['Eb_opt_max_eV'] <= 0.001)
    meta['self_check'] = check
    meta['seconds'] = round(time.perf_counter() - t0, 1)
    os.remove(tmp)
    say(f"self-check at {n_check} random points: eta_inband max {check['eta_inband_max_pt']:.3f} pt, RMS "
        f"{check['eta_inband_rms_pt']:.3f} pt (limit 0.15); Eb_opt max {check['Eb_opt_max_eV'] * 1e3:.3f} meV "
        f"(limit 1): {'PASSED' if check['passed'] else 'FAILED'}")
    if not check['passed']:
        return None, meta
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, meta=json.dumps(meta), **data)
    csv_path = os.path.splitext(out)[0] + '_design.csv'
    i0, j0 = int(np.argmin(np.abs(dE_ax))), int(np.argmin(np.abs(dT_ax)))
    with open(csv_path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['T_design_C', 'Et_eV', 'Eb_eV', 'bin_edge_um', 'eta_total_pct', 'eta_inband_pct', 'P_max_W_cm2',
                    'Q_above_W_cm2', 'Q_below_W_cm2', 'T_cell_C'])
        for k, T_d in enumerate(T_ax):
            w.writerow([f"{T_d:g}", f"{data['Et'][k, i0]:.4f}", f"{data['Eb_opt'][k]:.4f}",
                        f"{S.HC_EV_UM / data['Eb_opt'][k]:.4f}", f"{data['eta_total'][k, i0, j0] * 100:.3f}",
                        f"{data['eta_inband'][k, i0, j0] * 100:.3f}", f"{data['P_max'][k, i0, j0]:.4f}",
                        f"{data['Q_above'][k, i0, j0]:.4f}", f"{data['Q_below'][k, i0, j0]:.4f}",
                        f"{data['T_cell_C'][k, i0, j0]:.3f}"])
    say(f"wrote {out} and {csv_path} ({meta['seconds']:.0f} s)")
    if plot_maps:
        paths, _ = S.plot_maps(p, os.path.dirname(os.path.abspath(out)), label=pf.get('label', 'SS'))
        say('maps: ' + ', '.join(paths))
    return out, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--params', default=S.PARAMS_FILE)
    ap.add_argument('--out', default=S.TABLE_FILE)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--n-check', type=int, default=300)
    ap.add_argument('--plot-maps', action='store_true')
    a = ap.parse_args(argv)
    out, meta = build(a.params, a.out, a.workers, a.n_check, plot_maps=a.plot_maps)
    return 0 if out else 1


if __name__ == '__main__':
    sys.exit(main())
