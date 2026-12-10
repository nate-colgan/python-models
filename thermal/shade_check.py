"""Shade-thickness check of a finished batch: each case's optimum re-evaluated at detailed settings with only the
shade thickness changed. Every other design variable, the layout and lead_w stay at the optimum's values; the
heater, sizing and stick counts are re-solved by evaluate_design as usual.

It is a lower bound on what a free shade thickness would gain: the other variables do not re-adapt.

Notebook: [opt_shade_check] in the optimizer notebook. Writes opt_runs/<batch>_shade_check.csv.
"""
import csv
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INCH = 0.0254
KEEP = ('f', 'feasible', 'violations', 'RTE', 'capex_total', 'lifetime_cost', 'obj_cost', 'loss_pct_day',
        'N_ps', 'N_h', 'D_tank', 'shade_cost', 'E_hold_MWh', 'T_min_C')


def optimum_design(run_dir):
    """The case's optimum design: optimum.json (RTE-target / maximum-RTE cases), else report_inputs.json 'best'."""
    p = os.path.join(run_dir, 'optimum.json')
    if os.path.exists(p):
        return dict(json.load(open(p))['design'])
    p = os.path.join(run_dir, 'report_inputs.json')
    if os.path.exists(p):
        b = json.load(open(p)).get('best')
        b = b[0] if isinstance(b, list) else b
        if b and b.get('design'):
            return dict(b['design'])
    return None


def case_dirs(batch):
    """(case name, run folder) of the batch's finished cases, in batch order, from its log."""
    out, seen = [], set()
    with open(os.path.join(ROOT, 'opt_runs', batch + '.log'), encoding='utf-8', errors='replace') as fh:
        for ln in fh:
            if ' run folder ' not in ln or '] run folder ' not in ln:
                continue
            name = ln.split('[', 1)[1].split('] run folder ', 1)[0]
            p = ln.split('] run folder ', 1)[1].strip()
            p = p if os.path.isabs(p) else os.path.join(ROOT, p)
            if p not in seen and optimum_design(p) is not None:
                seen.add(p)
                out.append((name, p))
    return out


def one(run_dir, base_cfg, t_in):
    """Evaluate the optimum of run_dir at detailed settings with a t_in inch shade."""
    os.chdir(ROOT)
    from thermal import optimize as O
    opt = json.load(open(os.path.join(run_dir, 'inputs.json')))['opt']
    d = optimum_design(run_dir)
    d['shade_thickness'] = t_in * INCH
    t0 = time.perf_counter()
    try:
        r = O.evaluate(d, base_cfg, opt, fidelity=O.DETAILED)
    except Exception as e:                           # noqa: BLE001
        return run_dir, t_in, dict(error=f"{type(e).__name__}: {e}", sec=time.perf_counter() - t0)
    return run_dir, t_in, dict({k: r.get(k) for k in KEEP}, sec=time.perf_counter() - t0)


def _progress(r):
    """Progress-line text of one evaluation; never raises (a design stopped early has no RTE or capex)."""
    try:
        if 'error' in r:
            return f"FAILED {r['error']}"
        s = f"({r.get('sec', 0) / 60:.1f} min)"
        if r.get('RTE') is None:
            return f"infeasible, stopped early: {r.get('violations')}  {s}"
        cap = f"${r['capex_total'] / 1e6:,.1f}M" if r.get('capex_total') is not None else '-'
        return (f"RTE {r['RTE'] * 100:6.2f}%  capex {cap}" + ('' if r.get('feasible') else
                f"  infeasible: {r.get('violations')}") + f"  {s}")
    except Exception as e:                           # noqa: BLE001
        return f"(could not format result: {e})"


def _short(name):
    """'$250/MWh flux 10 W/cm2' from the full case name."""
    obj = 'RTE max' if 'RTE max' in name else next((w for w in name.split() if w.startswith('$')), name)
    flux = name.split(' flux ', 1)[1] if ' flux ' in name else ''
    return f"{obj} flux {flux}".strip()


def run(batch, inches=(1.5, 2.0, 3.0, 4.0, 5.0), workers=20, cases=None):
    """Re-evaluate every finished case of `batch` (e.g. 'batch_20261207_174732') at each shade thickness in
    `inches`; the optimum's own thickness is always included as the baseline. `cases`: optional substrings, only
    cases whose name contains one of them. Prints progress and a table per case; returns the rows."""
    b = json.load(open(os.path.join(ROOT, 'opt_runs', batch + '_inputs.json')))
    base_cfg = b['base_cfg']
    todo = case_dirs(batch)
    if cases:
        todo = [(n, p) for n, p in todo if any(c in n for c in cases)]
    base_t = {p: round(optimum_design(p)['shade_thickness'] / INCH, 4) for _, p in todo}
    jobs = [(p, t) for _, p in todo for t in sorted(set(inches) | {base_t[p]})]
    print(f"{len(todo)} cases, {len(jobs)} detailed evaluations on {workers} workers (one thread each; several "
          f"minutes per evaluation, its time shown on its line); a line per finished evaluation", flush=True)
    res, t0 = {}, time.perf_counter()
    # one math-library thread per worker process (as optimize.run_de / rte_target._eval_many): otherwise every
    # worker starts one thread per core and the machine thrashes
    thr = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
    env = {k: os.environ.get(k) for k in thr}
    for k in thr:
        os.environ[k] = '1'
    try:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) as ex:
            futs = [ex.submit(one, p, base_cfg, t) for p, t in jobs]
            for i, f in enumerate(as_completed(futs), 1):
                p, t, r = f.result()
                res[(p, t)] = r
                name = next(n for n, q in todo if q == p)
                print(f"  {i:3d}/{len(jobs)} {(time.perf_counter() - t0) / 60:5.1f} min  {_short(name):24s} {t:5.3g} in  "
                      + _progress(r), flush=True)
    finally:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    rows = []
    print(f"\nChange vs each case's optimum ({', '.join(sorted({f'{v:g}' for v in base_t.values()}))} in shade). "
          "f = the case's objective (lower is better).")
    for name, p in todo:
        base = res.get((p, base_t[p]), {})
        print(f"\n{name}\n  {'shade in':>8} {'feas':>5} {'RTE %':>7} {'dRTE pt':>7} {'capex $M':>9} {'dcapex':>7} "
              f"{'life $M':>8} {'dlife':>7} {'df':>7} {'loss %/d':>8} {'sticks':>6}")
        for t in sorted(set(inches) | {base_t[p]}):
            r = res.get((p, t), {})
            row = dict(case=name, run=os.path.basename(p), shade_in=t, base=t == base_t[p])
            if 'error' in r or r.get('RTE') is None:
                print(f"  {t:8.3g}  {r.get('error') or r.get('violations')}")
                rows.append(dict(row, error=r.get('error') or str(r.get('violations'))))
                continue

            def num(d, k):                       # a float, or nan when missing / not a number
                try:
                    return float(d.get(k))
                except (TypeError, ValueError):
                    return float('nan')

            def rel(k):
                b_ = num(base, k)
                return (num(r, k) / b_ - 1) * 100 if b_ else float('nan')
            feas = bool(r.get('feasible'))
            dR = (num(r, 'RTE') - num(base, 'RTE')) * 100
            vals = dict(feasible=feas, RTE_pct=num(r, 'RTE') * 100, dRTE_pt=dR, capex_M=num(r, 'capex_total') / 1e6,
                        dcapex_pct=rel('capex_total'), lifetime_cost_M=num(r, 'lifetime_cost') / 1e6,
                        dlife_pct=rel('lifetime_cost'), f=num(r, 'f'), df_pct=rel('f'),
                        loss_pct_day=num(r, 'loss_pct_day'), N_ps=r.get('N_ps'), D_tank=r.get('D_tank'),
                        violations=str(r.get('violations') or ''))
            try:
                print(f"  {t:8.3g} {str(feas):>5} {vals['RTE_pct']:7.2f} {dR:+7.2f} {vals['capex_M']:9.1f} "
                      f"{vals['dcapex_pct']:+6.1f}% {vals['lifetime_cost_M']:8.1f} {vals['dlife_pct']:+6.1f}% "
                      f"{vals['df_pct']:+6.2f}% {vals['loss_pct_day']:8.3f} {str(r.get('N_ps') or '-'):>6}"
                      + ('' if feas else f"  infeasible: {r.get('violations')}") + ('  <- optimum' if row['base'] else ''))
            except Exception as e:               # noqa: BLE001
                print(f"  {t:8.3g}  (could not format: {e}) {vals}")
            rows.append(dict(row, **vals))
    path = os.path.join(ROOT, 'opt_runs', batch + '_shade_check.csv')
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten {path}  ({(time.perf_counter() - t0) / 60:.1f} min)")
    return rows
