"""
Capex vs RTE curves from RTE-target runs (objective.mode 'min_capex', thermal/batch.py).

Every run folder of an RTE-target case holds its optimum (optimum.json: the trimmed design at detailed
settings, written by the batch; older folders: the best logged design, screening settings) and its case
(inputs.json: batch_case, case_setup, rte_target). Runs are grouped by setup (cost scenario, rating, cycle,
overrides / tag: the case name without the RTE target), one curve per setup.

    runs = runs_from_log('opt_runs/batch_<time>.log')       # or find_runs() / a list of folders
    tab = collect(runs)                                      # list of dicts, one per run
    fig = plot(tab, y='capex_total')                         # or 'capex_per_kW', 'capex_per_kWh', 'capex0'
    save_csv(tab, 'opt_runs/rte_curve.csv')
"""
import csv
import glob
import json
import os
import re

import numpy as np

# categorical slots, fixed order (dataviz reference palette, light mode)
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
TEXT, TEXT2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
YLABELS = {'capex_total': 'capex + O&M opex [$M]', 'capex0': 'capex, installed [$M]',
           'capex_per_kW': 'capex + O&M opex per kW rated [$/kW]',
           'capex_per_kWh': 'capex + O&M opex per kWh stored [$/kWh]'}


def find_runs(pattern='opt_runs/*_rte*'):
    """Run folders of RTE-target cases (folder names with _rte<target>)."""
    return sorted(d for d in glob.glob(pattern) if os.path.isdir(d))


def runs_from_log(log):
    """Run folders a batch log names ('run folder <path>' lines), in order."""
    out = []
    with open(log, encoding='utf-8') as fh:
        for ln in fh:
            m = re.search(r'run folder (\S+)', ln)
            if m and m.group(1) not in out:
                out.append(m.group(1).strip())
    return out


def names_from_log(log):
    """{run folder: case name} from a batch log ('[<case>] run folder <path>' lines): a run reused by a later
    batch is shown under that batch's case name (its setup), not the name it ran under."""
    out = {}
    with open(log, encoding='utf-8') as fh:
        for ln in fh:
            m = re.search(r'\[(.+?)\] run folder (\S+)', ln)
            if m:
                out[m.group(2).strip()] = m.group(1)
    return out


def _case_of(run, inp, names):
    return (names or {}).get(run) or inp.get('batch_case') or os.path.basename(run)


def _setup_label(case):
    """A case name without its target (RTE target, 'RTE max' or an electricity price)."""
    return re.sub(r'\s*(?:RTE (?:[\d.]+%|max)|\$[\d.]+/MWh)', '', case or '').strip()


def load_optimum(run):
    """A run folder's case and optimum: (inputs.json dict, opt, optimum) with the optimum from optimum.json
    (RTE-target / maximum-RTE runs: detailed settings) or else the best feasible logged design (status
    'screening'). -> None when the folder has no inputs.json or no feasible design."""
    from . import optimize as O
    p = os.path.join(run, 'inputs.json')
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        inp = json.load(fh)
    opt = inp.get('opt') or {}
    po = os.path.join(run, 'optimum.json')
    if os.path.exists(po):
        with open(po, encoding='utf-8-sig') as fh:
            b = json.load(fh)
    else:
        ok = [r for r in O.load_log(run) if r.get('feasible')]
        if not ok:
            return None
        b = dict(min(ok, key=O.obj_rank),
                 trim_status='max RTE (screening)' if O.objective_mode(opt) == 'max_rte' else 'screening')
    return inp, opt, b


def collect(runs, names=None):
    """One dict per run: setup, case, rte_target, RTE, capex_total, capex0, capex_per_kW, capex_per_kWh,
    status (trim status, or 'screening' when the run has no optimum.json), N_ps, N_h, layout, P_rated_MW,
    duration_hr, run. Maximum-RTE runs (objective.mode 'max_rte'): rte_target None, status 'max RTE' (the
    right end of the setup's curve). Other runs, and runs without a feasible design, are skipped. names:
    {run: case name} (names_from_log) instead of the name each run ran under."""
    from . import optimize as O
    out = []
    for run in runs:
        got = load_optimum(run)
        if got is None or not O.capex_modes(got[1]):
            continue
        inp, opt, b = got
        max_rte = O.objective_mode(opt) == 'max_rte'
        P = float(opt.get('P_rated') or 0.0)
        dur = float(opt.get('duration_hr') or 0.0)
        case = _case_of(run, inp, names)
        out.append(dict(setup=_setup_label(case), case=case, rte_target=None if max_rte else O.rte_floor(opt),
                        RTE=b['RTE'],
                        capex_total=b['capex_total'], capex0=b.get('capex0'),
                        capex_per_kW=b['capex_total'] / (P / 1e3) if P else np.nan,
                        capex_per_kWh=b['capex_total'] / (P * dur / 1e3) if P and dur else np.nan,
                        status=b.get('trim_status') or '-', N_ps=b.get('N_ps'), N_h=b.get('N_h'),
                        layout=b.get('layout'), P_rated_MW=P / 1e6, duration_hr=dur, run=run))
    out.sort(key=lambda r: (r['setup'], r['RTE']))
    return out


def fronts(runs, names=None, all_objectives=False):
    """The minimum-capex edge of every logged design per setup: the Pareto front (O.pareto: lowest capex + O&M opex
    for at least that RTE) of all designs of the setup's RTE-target and maximum-RTE runs (all_objectives: its
    electricity-price runs too) that met every constraint except the RTE target, screening settings.
    -> {setup: dict(RTE=[...], capex_total=[...], n=designs)}"""
    from . import optimize as O
    pool = {}
    for run in runs:
        p = os.path.join(run, 'inputs.json')
        if not os.path.exists(p):
            continue
        with open(p) as fh:
            inp = json.load(fh)
        if not all_objectives and not O.capex_modes(inp.get('opt') or {}):
            continue
        s = _setup_label(_case_of(run, inp, names))
        pool.setdefault(s, []).extend(r for r in O.load_log(run) if 'capex_total' in r and r.get('RTE') is not None
                                      and set(r.get('violations') or {}) <= {'rte'})
    out = {}
    for s, rows in pool.items():
        f = O.pareto(rows)
        if f:
            out[s] = dict(RTE=[r['RTE'] for r in f], capex_total=[r['capex_total'] for r in f], n=len(rows))
    return out


def save_csv(tab, path):
    keys = ['setup', 'rte_target', 'RTE', 'capex_total', 'capex0', 'capex_per_kW', 'capex_per_kWh', 'status',
            'N_ps', 'N_h', 'layout', 'P_rated_MW', 'duration_hr', 'case', 'run']
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(tab)
    return path


def limiting(status):
    """An RTE-target point trimmed into its band (filled circle): not 'not limiting', screening or maximum RTE."""
    return status not in ('not limiting', 'screening') and not status.startswith('max RTE')


def plot(tab, y='capex_total', title=None, ax=None, fronts=None):
    """Capex vs net RTE, one line per setup (fixed color order by first appearance). Filled markers: the
    target limits the design (trimmed into the band); hollow: not limiting (the cheapest design beats the
    target); diamond: the setup's maximum-RTE run; x: screening only (no trim). fronts
    (from fronts(runs)): each setup's minimum-capex edge of all its logged designs as a thin step line in its
    color (y 'capex_total', 'capex_per_kW' or 'capex_per_kWh'). -> matplotlib figure"""
    import matplotlib.pyplot as plt
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        fig.patch.set_facecolor('#fcfcfb')
    else:
        fig = ax.figure
    ax.set_facecolor('#fcfcfb')
    scale = 1e6 if y in ('capex_total', 'capex0') else 1.0
    setups = list(dict.fromkeys(r['setup'] for r in tab))
    if len(setups) > len(COLORS):
        raise ValueError(f"{len(setups)} setups: at most {len(COLORS)} per figure (split the list)")
    for k, s in enumerate(setups):
        pts = sorted([r for r in tab if r['setup'] == s], key=lambda r: r['RTE'])
        c = COLORS[k]
        xs = [r['RTE'] * 100 for r in pts]
        ys = [r[y] / scale for r in pts]
        ax.plot(xs, ys, '-', color=c, lw=2, label=s, zorder=2)
        fr = (fronts or {}).get(s)
        if fr and y in ('capex_total', 'capex_per_kW', 'capex_per_kWh') and np.isfinite(pts[0][y]):
            k_y = 1.0 / scale if y == 'capex_total' else pts[0][y] / pts[0]['capex_total']   # $ -> plotted unit
            ax.plot([v * 100 for v in fr['RTE']], [v * k_y for v in fr['capex_total']],
                    drawstyle='steps-pre', color=c, lw=1.0, alpha=0.5, zorder=1)
        for r, xv, yv in zip(pts, xs, ys):
            st = r['status']
            if st.startswith('max RTE'):
                ax.plot(xv, yv, 'D', mfc=c, mec='#fcfcfb', ms=9, mew=1.5, zorder=3)
            elif st == 'screening':
                ax.plot(xv, yv, 'x', color=c, ms=8, mew=2, zorder=3)
            elif st == 'not limiting':
                ax.plot(xv, yv, 'o', mfc='#fcfcfb', mec=c, ms=8, mew=2, zorder=3)
            else:
                ax.plot(xv, yv, 'o', mfc=c, mec='#fcfcfb', ms=8, mew=1.5, zorder=3)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel('net round-trip efficiency, life average [%]', color=TEXT)
    ax.set_ylabel(YLABELS.get(y, y), color=TEXT)
    ax.set_title(title or 'Minimum capex vs round-trip efficiency', color=TEXT, loc='left')
    from matplotlib.lines import Line2D
    h, lab = ax.get_legend_handles_labels()
    kinds = []
    if any(limiting(r['status']) for r in tab):
        kinds.append(Line2D([], [], ls='none', marker='o', mfc=TEXT2, mec='#fcfcfb', ms=8,
                            label='target limiting (trimmed)'))
    if any(r['status'] == 'not limiting' for r in tab):
        kinds.append(Line2D([], [], ls='none', marker='o', mfc='#fcfcfb', mec=TEXT2, mew=2, ms=8,
                            label='target not limiting'))
    if any(r['status'].startswith('max RTE') for r in tab):
        kinds.append(Line2D([], [], ls='none', marker='D', mfc=TEXT2, mec='#fcfcfb', ms=8,
                            label='highest RTE of the setup'))
    if fronts:
        kinds.append(Line2D([], [], color=TEXT2, lw=1.0, alpha=0.6, label='min-capex edge of all designs (screening)'))
    if any(r['status'] == 'screening' for r in tab):
        kinds.append(Line2D([], [], ls='none', marker='x', color=TEXT2, mew=2, ms=8, label='screening only'))
    ax.legend(h + kinds, lab + [k.get_label() for k in kinds], frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.tight_layout()
    return fig
