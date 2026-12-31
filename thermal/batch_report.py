"""
Batch summary report (Word): one document per batch of optimizer cases (thermal/batch.py).

    path = write_batch_report('opt_runs/batch_<time>.log')     # -> opt_runs/batch_<time>_summary.docx

Case labels: what every case shares is stated once (Overview); each case is named only by what varies (case
facets: _facets / _vary / _label). Baseline wording: 'carbon block', 'full deposition'.

Reads the batch log (the cases in order, their run folders, skipped and unreachable cases) and every run
folder's optimum (thermal/rte_curve.load_optimum: optimum.json at detailed settings for RTE-target and
maximum-RTE cases, else the best logged design). Sections:
  - overview: outcomes, the capex range and the cost of each step in RTE, the highest RTE reached
  - capex + O&M opex vs RTE plot (thermal/rte_curve.plot; RTE-target and maximum-RTE cases, one line per setup)
  - sweeps over a fixed design variable (batch case key fix, e.g. the cell flux target): net RTE, capex,
    standing loss (%/day) and footprint vs the fixed value (one panel each, one line per objective), a
    comparison table of every case, and for the lowest, middle and highest value of each objective a to-scale
    plan / elevation of the whole plant and the run's own cycle time-series figure (figures/cycle_timeseries.png)
  - case outcomes table
  - the optimal designs' key parameters side by side, one table per operating mode (results, plant incl. the
    liner inner T at the target flux), with a to-scale plan / elevation of the mode's lowest-RTE, elbow and
    highest-RTE designs (_section_picks, _plant_geometry)
  - capex and opex breakdown side by side, one table per operating mode
  - elbow designs by operating mode: one column per mode's elbow design (net RTE, breakeven electricity price,
    capex total / per kWh / per kW, capex + O&M opex, capex breakdown with shares; _elbow_table)
Terms: capex = the installed cost; opex = O&M (cell replacements, bare-area cleanings) + electricity (the energy
lost at the price, standing losses included), present value at economics.discount_rate; net RTE = conversion only
(heater supply, inverters, cells, stick non-cell area, parasitic loads); standing loss = every insulation and
heater-lead loss, %/day of the stored heat, reported on its own (optimum.json standing_pct_day; older runs: the
insulation alone, loss_pct_day).
  - setup and design-variable bounds of the batch
The batch writes it at its end (settings batch_report); notebook cell [opt_batch_report] writes it for any log.
"""
import datetime as _dt
import io
import os
import re

import numpy as np

from .properties import storage_key as _storage_key

INCH = 0.0254
SHORT = {'tank (containment, insulation, supports, foundation)': 'tank',
         'liners (grafoil walls, CFC floor)': 'liners',
         'shades (RGF vanes, axles, drives)': 'shades',
         'storage graphite': 'storage medium', 'storage carbon block': 'storage medium',
         'storage petcoke': 'storage medium',
         'cavity walls (iso graphite)': 'cavity wall plates (petcoke bed)'}


def parse_log(log):
    """The batch's cases in order from its log: list of dict(name, run, skipped (reason), no_feasible
    (highest RTE text), failed, added (a maximum-RTE case the batch added)); and dict(start, end, hours)."""
    cases, by = [], {}
    meta = dict(start=None, hours=None)
    head = re.compile(r'=== case \d+/\d+( \(added\))?: (.+?)(?:: the highest RTE of the setup)? ===\s*$')
    with open(log, encoding='utf-8') as fh:
        lines = fh.read().splitlines()
    for ln in lines:
        m = head.search(ln)
        if m:
            c = dict(name=m.group(2), run=None, skipped=None, no_feasible=None, failed=False, added=bool(m.group(1)))
            cases.append(c)
            by[c['name']] = c
            continue
        if meta['start'] is None and re.match(r'\d\d:\d\d:\d\d batch of', ln):
            meta['start'] = ln[:8]
        m = re.search(r'batch done in ([\d.]+) h', ln)
        if m:
            meta['hours'] = float(m.group(1))
        m = re.match(r'\d\d:\d\d:\d\d \[(.+?)\] (.*)$', ln)
        if m and m.group(1) in by:
            c, msg = by[m.group(1)], m.group(2)
            if msg.startswith('run folder '):
                c['run'] = msg[len('run folder '):].strip()
            elif msg.startswith('skipped: '):
                c['skipped'] = msg[len('skipped: '):]
            elif msg.startswith('no design reaches'):
                c['no_feasible'] = msg
        m = re.match(r'\d\d:\d\d:\d\d case (.+?) FAILED', ln)
        if m and m.group(1) in by:
            by[m.group(1)]['failed'] = True
    return cases, meta


def _max_rte_reached(run):
    """Highest RTE among a run's designs that met every constraint except the RTE target (None: none)."""
    from . import optimize as O
    v = [r['RTE'] for r in O.load_log(run) if r.get('RTE') is not None and set(r.get('violations') or {}) <= {'rte'}]
    return max(v) if v else None


def _target_text(name, opt=None):
    from . import optimize as O
    if opt:
        m = O.objective_mode(opt)
        if m == 'min_capex':
            return f"RTE {O.rte_floor(opt) * 100:g}%"
        if m == 'max_rte':
            return 'RTE max'
        return f"${opt['economics']['elec_price']:g}/MWh"
    m = re.search(r'RTE (?:[\d.]+%|max)|\$[\d.]+/MWh', name)
    return m.group(0) if m else '-'


STATUS = {'in band': 'in band', 'not limiting': 'target not limiting', 'cheaper above band': 'cheaper above band',
          'not reached': 'band not reached', 'max RTE': 'highest RTE (weak capex weight)',
          'max RTE (screening)': 'highest RTE (screening)',
          'screening': 'screening settings'}


def collect(log):
    """Cases of the batch with their optimum: parse_log + rte_curve.load_optimum per run folder.
    -> (cases [dict(name, target, outcome, setup, run, inp, opt, b, max_reached, ...)], meta)"""
    from . import rte_curve as RC
    cases, meta = parse_log(log)
    for c in cases:
        c.update(inp=None, opt=None, b=None, max_reached=None)
        got = RC.load_optimum(c['run']) if c['run'] and os.path.isdir(c['run']) else None
        if got:
            c['inp'], c['opt'], c['b'] = got
        elif c['run'] and os.path.isdir(c['run']):
            c['max_reached'] = _max_rte_reached(c['run'])
            p = os.path.join(c['run'], 'inputs.json')
            if os.path.exists(p):
                import json
                with open(p) as fh:
                    c['opt'] = (json.load(fh).get('opt') or None)
        c['target'] = _target_text(c['name'], c['opt'])
        c['setup'] = RC._setup_label(re.sub(r'\s*\$[\d.]+/MWh', '', c['name']))
        c['facets'] = _facets(c)
        if c['b'] is not None:
            c['outcome'] = STATUS.get(c['b'].get('trim_status'), c['b'].get('trim_status') or 'best logged design')
        elif c['skipped']:
            c['outcome'] = 'skipped: ' + c['skipped']
        elif c['run'] and c['max_reached'] is not None:
            c['outcome'] = f"no feasible design (highest RTE reached {c['max_reached'] * 100:.2f}%)"
        elif c['run']:
            c['outcome'] = 'no feasible design'
        else:
            c['outcome'] = 'failed' if c['failed'] else 'no result'
    return cases, meta


AXIS = {'avg_flux': 'Cell flux target [W_t/cm2]'}     # axis label of a fixed design variable


def _fixed(c):
    """{name: value} of a case's fixed design variables (batch case key fix; {} for none or not known)."""
    return dict(((c.get('inp') or {}).get('case_setup') or {}).get('fix') or {})


def sweep_groups(cases):
    """Sweeps over one fixed design variable (batch case key fix): {(variable, label): [cases, by value]} of
    the cases with an optimum, label = the setup without the fixed value plus the objective ('...: $250/MWh',
    '...: RTE max'). Groups with 2 or more values only."""
    from . import batch as B
    groups = {}
    for c in cases:
        fx = _fixed(c)
        if c['b'] is None or len(fx) != 1:
            continue
        (k, v), = fx.items()
        lab = f"{c['setup'].replace(B.fix_text(fx), '').strip()}: {c['target']}"
        groups.setdefault((k, lab), []).append(c)
    return {g: sorted(cs, key=lambda c: float(next(iter(_fixed(c).values()))))
            for g, cs in groups.items() if len(cs) >= 2}


def _in_rte_plot(c, cases):
    """A case for the capex vs RTE figure: a capex-mode optimum, and for a case with a fixed variable, only when
    its setup (that fixed value) has 2 or more such points (a curve); single points go to the sweep figure."""
    from . import optimize as O
    if c['b'] is None or not O.capex_modes(c['opt']):
        return False
    return not _fixed(c) or sum(1 for d in cases if d['setup'] == c['setup'] and d['b'] is not None
                                and O.capex_modes(d['opt'])) >= 2


def _objective_label(c, with_setup=False, lab=None):
    """Short label of a sweep group's objective: 'minimum lifetime cost at $250/MWh' / 'maximum RTE' / ..."""
    from . import optimize as O
    m = O.objective_mode(c['opt'])
    t = ('maximum RTE' if m == 'max_rte' else f"minimum capex + O&M opex at {c['target']}" if m == 'min_capex'
         else f"minimum lifetime cost at {c['target']}")
    return f"{lab.rsplit(': ', 1)[0]}: {t}" if with_setup and lab else t


def _footprint_m2(b):
    D = b.get('D_tank')
    return np.pi * float(D) ** 2 / 4 if D is not None else np.nan


# the sweep's comparison quantities: key, label, unit, value of an optimum, format
SWEEP_PARAMS = [
    ('RTE', 'Net RTE (life average, conversion only)', '%', lambda b: b['RTE'] * 100, '.2f'),
    ('capex', 'Capex (installed)', '$M', lambda b: b.get('capex', b.get('capex0', np.nan)) / 1e6, ',.1f'),
    ('loss', 'Standing loss (insulation + heater leads)', '%/day',
     lambda b: b.get('standing_pct_day', b.get('loss_pct_day', np.nan)), '.3f'),
    ('footprint', 'System footprint (tank plan area)', 'm2', _footprint_m2, ',.0f'),
]


def _sweep_keys(groups):
    """The facets (besides the fixed variable) that tell the sweep lines apart."""
    return [k for k in _vary([c for cs in groups.values() for c in cs]) if k != 'fix']


def _sweep_labels(groups):
    """Line label of each sweep group: what varies between the lines (e.g. 'clean cells', or '$250/MWh, clean
    cells'); the objective when nothing else varies."""
    keys = _sweep_keys(groups)
    return {g: _label(cs[0], keys, _objective_label(cs[0])) for g, cs in groups.items()}


def _sweep_overview(groups):
    from . import optimize as O
    out = []
    labels = _sweep_labels(groups)
    for (k, lab), cs in groups.items():
        x = [float(_fixed(c)[k]) for c in cs]
        what, _, unit = AXIS.get(k, k).partition(' [')
        unit = ' ' + unit.rstrip(']') if unit else ''
        if O.objective_mode(cs[0]['opt']) == 'max_rte':
            i = int(np.argmax([c['b']['RTE'] for c in cs]))
            best = f"highest net RTE {cs[i]['b']['RTE'] * 100:.2f}% at {x[i]:g}{unit}"
        else:
            i = int(np.argmin([O.obj_cost(c['b']) for c in cs]))
            best = (f"lowest {'capex + O&M opex' if O.capex_modes(cs[i]['opt']) else 'lifetime cost'} "
                    f"${O.obj_cost(cs[i]['b']) / 1e6:,.1f}M at {x[i]:g}{unit} (net RTE {cs[i]['b']['RTE'] * 100:.2f}%)")
        rte = [c['b']['RTE'] * 100 for c in cs]
        obj = _objective_label(cs[0])
        name = labels[(k, lab)] if labels[(k, lab)] != obj else ''
        out.append(f"Sweep, {obj}" + (f", {name}" if name else '') + f", {what.lower()} {min(x):g} to {max(x):g}{unit}: "
                   f"{best}; net RTE {min(rte):.1f}% to {max(rte):.1f}% over the sweep.")
    return out


def _sweep_figure(groups):
    """One panel per comparison quantity (SWEEP_PARAMS) vs the fixed variable, one line of points per group."""
    import matplotlib.pyplot as plt
    from . import rte_curve as RC
    labels = _sweep_labels(groups)
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2))
    var = next(iter(groups))[0]
    for j, ((k, lab), cs) in enumerate(groups.items()):
        x = [float(_fixed(c)[k]) for c in cs]
        col = RC.COLORS[j % len(RC.COLORS)]
        for ax, (key, name, unit, fn, _) in zip(axes.flat, SWEEP_PARAMS):
            ax.plot(x, [fn(c['b']) for c in cs], '-o', color=col, lw=2, ms=6, label=labels[(k, lab)])
    for ax, (key, name, unit, fn, _) in zip(axes.flat, SWEEP_PARAMS):
        ax.set_title(name, fontsize=10)
        ax.set_xlabel(AXIS.get(var, var))
        ax.set_ylabel(f"{name.split(' (')[0]} [{unit}]")
        ax.grid(True, color='#e5e5e5', lw=0.8)
        ax.spines[['top', 'right']].set_visible(False)
    h, lab = axes.flat[0].get_legend_handles_labels()
    rows = (len(lab) + 1) // 2
    fig.legend(h, lab, loc='lower center', ncol=min(len(lab), 2), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04 + 0.03 * rows, 1, 1))
    return fig


def _sweep_table_rows(groups):
    """Comparison table: one row per case, a heading row per group."""
    labels = _sweep_labels(groups)
    rows = []
    for (k, lab), cs in groups.items():
        rows.append([(labels[(k, lab)], {'bold': True})] + [''] * 7)
        for c in cs:
            b = c['b']
            rows.append([f"{float(_fixed(c)[k]):g}"] + [_f(fn(b), fmt) for _, _, _, fn, fmt in SWEEP_PARAMS[:2]]
                        + [_f(_om(b) / 1e6, ',.1f')]
                        + [_f(fn(b), fmt) for _, _, _, fn, fmt in SWEEP_PARAMS[2:]]
                        + [f"{_f(b.get('D_tank'), '.1f')} x {_f(b.get('H_tank'), '.1f')}",
                           f"{b.get('N_ps', '-')} + {b.get('N_h', '-')}"])
    return rows


def sweep_picks(cs):
    """The lowest, middle and highest fixed value of a sweep group (fewer when it has fewer cases)."""
    idx = sorted({0, (len(cs) - 1) // 2, len(cs) - 1})
    return [cs[i] for i in idx]


def _case_caption(c, k):
    """One line describing a sweep case's plant (for its figures)."""
    b = c['b']
    d = b.get('design') or {}
    what, _, unit = AXIS.get(k, k).partition(' [')
    unit = ' ' + unit.rstrip(']') if unit else ''
    return (f"{what.lower()} {float(_fixed(c)[k]):g}{unit}: {b.get('N_ps', '-')} sticks + {b.get('N_h', '-')} heaters "
            f"({b.get('layout') or d.get('layout') or '-'}), stick {_f(d.get('ps_side', np.nan) * 1e3, '.0f')} mm square x "
            f"{_f(d.get('L'), '.2f')} m in a {_f(d.get('liner_side', np.nan) * 1e3, '.0f')} mm liner, block "
            f"{_f(d.get('H_block'), '.2f')} m tall, {_f(d.get('T_max_C'), '.0f')} / {_f(b.get('T_min_C'), '.0f')} C, "
            f"tank {_f(b.get('D_tank'), '.1f')} m dia x {_f(b.get('H_tank'), '.1f')} m; net RTE {b['RTE'] * 100:.2f}%, "
            f"capex ${b['capex0'] / 1e6:,.1f}M.")


def _sweep_section(doc, groups, fig_no):
    """The sweep part of the batch report (from write_batch_report) -> the last figure number used."""
    import matplotlib.pyplot as plt
    from .report import DIM, WARN
    var = next(iter(groups))[0]
    what = AXIS.get(var, var).split(' [')[0].lower()
    labels = _sweep_labels(groups)
    doc.h1(f"Sweep: {what} fixed, every other design variable optimized")
    doc.para(f"Each point is one optimizer run with {var} held at that value and every other design variable "
             f"searched. Electricity-price cases minimize the lifetime cost (capex + opex: cell replacements, "
             f"cleanings and the energy lost over the life at that price; best design at the optimizer's screening "
             f"settings). Maximum-RTE cases maximize "
             f"net RTE with a very weak capex weight (checked at detailed settings). Standing loss: the heat lost "
             f"through the insulation per day, averaged over the cycle, as a % of the heat stored over the full block "
             f"swing. Footprint: the tank's plan area (pi D^2 / 4).")
    fig_no += 1
    fig = _sweep_figure(groups)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=170, bbox_inches='tight')
    plt.close(fig)
    each = ' / '.join(FACET_NAME[k] for k in _sweep_keys(groups)) or 'objective'
    doc.figure(buf.getvalue(), f"Net RTE, capex, standing loss and footprint of each run's optimum vs the "
               f"{what}, one line per {each}.", f'Figure {fig_no}')
    doc.table([AXIS.get(var, var), 'net RTE %', 'capex $M', 'O&M opex $M', 'standing loss %/day',
               'footprint m2', 'tank dia x height m', 'sticks + heaters'], _sweep_table_rows(groups),
              widths=[1.0, 0.6, 0.75, 0.7, 0.75, 0.7, 0.9, doc.width - 5.4], size=7.5)
    doc.para("Capex: the installed cost, with soft costs. O&M opex: cell replacements and bare-area cleanings over "
             "the life, with soft costs. Net RTE: life average (clean and worn cells), conversion only (heater "
             "supply, inverters, cells, stick non-cell area, floor and heat-rejection fans). Standing loss: every "
             "insulation and heater-lead loss, % of the stored heat per day (design-cycle average).",
             size=8.5, color=DIM)
    doc.h2(f"Plant layout: lowest, middle and highest {what}")
    unit = AXIS.get(var, var).partition(' [')[2].rstrip(']')
    for g, cs in groups.items():
        picks = [(f"{float(_fixed(c)[var]):g} {unit}".strip(), c) for c in sweep_picks(cs)]
        fig_no = _plant_section_figure(doc, picks, fig_no, f"{labels[g]}: the optimum at the lowest, middle and "
                                       f"highest {what}. " + PLANT_CAPTION + " The cavity-level view (liner, shade "
                                       "vanes, webs) is in each run's own report.")
    doc.h2(f"Temperatures over the cycle: lowest, middle and highest {what}")
    cap = ("One cycle of the run's optimum (detailed settings, clean cells): temperatures, powers per stick / heater, "
           "and cell flux with the shade position during the discharge.")
    for g, cs in groups.items():
        for c in sweep_picks(cs):
            path = os.path.join(c['run'], 'figures', 'cycle_timeseries.png') if c.get('run') else None
            head = f"{labels[g]}, {_case_caption(c, var)}"
            if path and os.path.exists(path):
                fig_no += 1
                with open(path, 'rb') as fh:
                    doc.figure(fh.read(), f"{head} {cap}", f'Figure {fig_no}')
            else:
                doc.para(f"{head} No cycle_timeseries.png in the run folder (its full-cycle step did not run).",
                         size=8.5, color=WARN)
    return fig_no


def _signed_M(v):
    return f"{'+' if v >= 0 else '-'}${abs(v) / 1e6:,.1f}M"


def _at_bounds(b, opt, tol=0.03):
    """Design variables of the optimum within tol of a bound (searched variables only): 'L (max)', ..."""
    from . import optimize as O
    try:
        x = O.encode(b['design'], opt)
    except (KeyError, TypeError, ValueError):
        return '-'
    bd = np.array(O.var_bounds(opt), float)
    names = [v[0] for v in O.design_vars(opt)]
    out = []
    for i, (lo, hi) in enumerate(bd):
        if hi <= lo:
            continue
        if x[i] - lo <= tol * (hi - lo):
            out.append(f"{names[i]} (min)")
        elif hi - x[i] <= tol * (hi - lo):
            out.append(f"{names[i]} (max)")
    return ', '.join(out) or 'none'


def _f(v, fmt):
    try:
        return format(float(v), fmt) if v is not None and np.isfinite(float(v)) else '-'
    except (TypeError, ValueError):
        return '-'


STORAGE_NAME = {'carbon_block': 'carbon block', 'petcoke_25mm': 'petcoke bed, 25 mm',
                'petcoke_mix': 'petcoke bed, 25 + 2 mm', 'iso_graphite': 'iso graphite block'}


def _om(b):
    """O&M opex over the life [$]: cell replacements + bare-area cleanings (capex_total - capex0 in older records)."""
    v = b.get('opex_om')
    return v if v is not None else float(b.get('capex_total') or 0.0) - float(b.get('capex0') or 0.0)


def _deposit_rows(b, opt):
    """Deposit rows of one optimum (thin-film deposit optics records, deposition.model 'film'; none for older or
    linear-model records): replacement / cleaning thresholds, the cells' deposit over the life with no replacement
    (per-cycle deposit x cycles over the life, x the gas-director factor) and the replacement interval."""
    if b.get('deposition_model') != 'film' or b.get('cell_replace_nm') is None:
        return []
    eco = (opt or {}).get('economics') or {}
    gd = b.get('gas_director') or {}
    n_life = float(eco.get('cycles_per_year') or np.nan) * float(eco.get('lifetime_yr') or np.nan)
    d_life = float(b.get('dep_nm_per_cycle') or 0.0) * float(gd.get('cell_factor_applied') or 1.0) * n_life
    yr = b.get('rep_interval_yr')
    return [('Cell replacement / bare cleaning threshold [nm]',
             f"{_f(b['cell_replace_nm'], 'g')} / {_f(b.get('bare_clean_nm'), 'g')}"),
            ('Cell deposit over the life, no replacement [nm]', _f(d_life, '.3f')),
            ('Cell replacement interval [yr]', _f(yr, ',.0f') if yr is not None and yr < 1e4 else 'never')]


def _design_rows(c):
    """(label, text) rows of one optimum for the side-by-side table; None label = group heading."""
    from . import optimize as O
    b, opt = c['b'], c['opt']
    d = b['design']
    P = float(opt.get('P_rated') or 0.0)
    dur = float(opt.get('duration_hr') or 0.0)
    hs = b.get('heater') or {}
    rows = [
        (None, 'Results'),
        ('Net RTE, life average, conversion only [%]', _f(b['RTE'] * 100, '.2f')),
        ('Standing loss [%/day of the stored heat]', _f(b.get('standing_pct_day'), '.2f')),
        ('Standing loss [MWh/day of grid electricity]', _f(b.get('standing_MWh_day'), ',.1f')),
        ('Net RTE with every loss of the design cycle [%]', _f(b.get('RTE_hold', np.nan) * 100, '.2f')),
        ('Result', c['outcome']),
    ] + ([('Highest RTE found [%] (its capex + O&M opex)',
           f"{_f(b['max_rte_found'] * 100, '.2f')} ({_f(b.get('max_rte_capex', np.nan) / 1e6, ',.1f')} $M)")]
         if b.get('max_rte_found') is not None else []) + [
        ('Capex, installed [$M]', _f(b['capex0'] / 1e6, ',.1f')),
        ('Capex per kW rated [$/kW]', _f(b['capex0'] / (P / 1e3), ',.0f') if P else '-'),
        ('Capex per kWh stored [$/kWh]', _f(b['capex0'] / (P * dur / 1e3), ',.0f') if P and dur else '-'),
        ('O&M opex over the life [$M]', _f(_om(b) / 1e6, ',.1f')),
        ('Electricity opex over the life [$M]', '-' if O.capex_modes(opt) else _f(b.get('loss_cost', np.nan) / 1e6, ',.1f')),
        ('Cell replacements / bare cleanings', f"{b.get('n_rep', '-')} / {b.get('n_clean', '-')}"),
    ] + _deposit_rows(b, opt) + [
        ('Energy lost over the life [GWh]', _f(b.get('E_lost_life_MWh', np.nan) / 1e3, ',.0f')),
    ] + ([('Breakeven electricity price vs the next lower-RTE design [$/MWh]', _be_text(c['breakeven_prev'])),
          ('Breakeven electricity price vs the cheapest design [$/MWh]', _be_text(c['breakeven_cheap']))]
         if 'breakeven_prev' in c else []) + [
        (None, 'Plant'),
        ('Layout', str(b.get('layout') or d.get('layout') or '-')),
        ('Powersticks / heaters', f"{b.get('N_ps', '-')} / {b.get('N_h', '-')}"),
        ('Powerstick [mm square x m long]', f"{_f(d['ps_side'] * 1e3, '.0f')} x {_f(d['L'], '.2f')}"),
        ('Stick cavity (liner) [mm square]', _f(d['liner_side'] * 1e3, '.0f')),
        ('Cell flux target [W_t/cm2]', _f(d['avg_flux'], '.2f')),
        ('Liner inner T at the target flux [C]', _f(c.get('liner_T_C'), '.0f')),
        ('Block height [m]', _f(d['H_block'], '.2f')),
        ('Block T_max / T_min [C]', f"{_f(d['T_max_C'], '.0f')} / {_f(b.get('T_min_C'), '.0f')}"),
        ('Block swing [C]', _f(b.get('swing'), '.0f')),
        ('Insulation side / top [m]', f"{_f(d['t_side'], '.2f')} / {_f(d['t_top'], '.2f')}"),
        ('Bottom stack L_bot [m]', _f(d.get('L_bot'), '.2f')),
        ('Storage medium', STORAGE_NAME.get(_storage_key(b.get('storage_material')), b.get('storage_material'))),
        ('Storage medium mass [t]', _f(b.get('m_storage_t'), ',.0f')),
        ('Shade thickness [in]', _f(d['shade_thickness'] / INCH, '.2f')),
        ('Heater power [kW each]', _f(hs.get('P_heater', np.nan) / 1e3, ',.0f')),
        ('Grid interconnect [MW]', _f(b.get('interconnect_kW', np.nan) / 1e3, ',.1f')),
        ('Tank [m dia x m tall]', f"{_f(b.get('D_tank'), '.1f')} x {_f(b.get('H_tank'), '.1f')}"),
    ]
    w = b.get('wall')
    if w:                                            # petcoke bed: iso-graphite cavity-wall plates
        rows += [(None, 'Cavity walls (petcoke bed)'),
                 ('Wall plate stick / heater cavity [mm]', f"{_f(w['t_s'] * 1e3, '.0f')} / {_f(w['t_h'] * 1e3, '.0f')}"),
                 ('Bed pressure on the walls [kPa]', _f(w['p'] / 1e3, '.1f')),
                 ('Wall plates [t] (cost $M)', f"{_f(w['m_t'], ',.0f')} ({_f(w['cost'] / 1e6, ',.2f')})")]
    gd = b.get('gas_director')
    if gd:                                           # gas director on the stick (thermal/gas_curtain.py)
        rows += [(None, 'Gas director'),
                 ('Stick area bare / curtain gap / active / inactive',
                  f"{gd['f_bare']:.3f} / {gd['f_gap']:.3f} / {gd['f_cell']:.3f} / {gd['f_inact']:.3f}"),
                 ('Curtain-gap heat [kW per stick] (% of the cell heat)',
                  f"{_f(gd['Q_gap_kW'], ',.1f')} ({_f(gd['gap_pct_of_cell'], '.1f')})"),
                 ('Supply slot width [mm]', _f(gd['w_slot_mm'], '.2f')),
                 ('Blower [kW per stick / kW plant]', f"{_f(gd['P_blower_kW'], ',.2f')} / {_f(gd['P_blower_plant_kW'], ',.0f')}"),
                 ('Blower energy [MWh per cycle]', _f(gd['E_blower_MWh'], ',.1f')),
                 ('Cell deposition factor', _f(gd['cell_factor_applied'], 'g')),
                 ('Deposit per cycle, bare / cells [pm]',
                  f"{_f(gd['d_nm'] * 1e3, '.3f')} / {_f(gd['d_cells_nm'] * 1e3, '.3f')}")]
    if 'lead_w' in d or b.get('E_lead_lost_MWh') is not None:
        rows += [(None, 'Heater leads'),
                 ('Lead loss weight lead_w [$/MWh]', _f(d.get('lead_w'), '.0f')),
                 ('Lead losses [MWh per cycle]', _f(b.get('E_lead_lost_MWh'), ',.1f'))]
    return rows


def _breakeven(cs):
    """Breakeven electricity price [$/MWh] of each design of one operating mode: the price at which its extra
    capex + O&M opex (capex_total, the curve's own cost) over a lower-RTE design equals the electricity opex it
    saves, (cost_B - cost_A) / (E_A - E_B), E = the energy lost (AC in - net AC out, every loss of the design
    cycle, standing losses included: E_lost_life_MWh) per year x the annuity factor at economics.discount_rate over economics.lifetime_yr: the
    discounted MWh the optimizer's electricity opex prices (undiscounted lifetime MWh at rate 0). Along the
    mode's front: designs deduplicated (same RTE and cost), those another design beats on both RTE and cost
    dropped, sorted by RTE. Sets c['breakeven_prev'] (vs the next lower-RTE front design) and
    c['breakeven_cheap'] (vs the cheapest design): None for the cheapest design or without energy-lost data,
    'dominated' off the front, 'no energy saved' when the higher-RTE design loses as much over the design cycle
    (RTE is conversion only; a larger standing loss can outweigh it)."""
    def key(b):
        return round(float(b['RTE']), 5), round(float(b['capex_total']), -3)

    def e_disc(c):
        eco = (c.get('opt') or {}).get('economics') or {}
        Y = float(eco.get('lifetime_yr') or 30.0)
        r = float(eco.get('discount_rate') or 0.0)
        return float(c['b']['E_lost_life_MWh']) / Y * ((1.0 - (1.0 + r) ** -Y) / r if r else Y)
    pts = {}
    for c in cs:
        b = c['b']
        if b.get('E_lost_life_MWh') is not None:
            pts.setdefault(key(b), (float(b['RTE']), float(b['capex_total']), e_disc(c)))
    front = sorted(p for k, p in pts.items()
                   if not any(q != p and q[0] >= p[0] and q[1] <= p[1] for q in pts.values()))
    fkeys = [(round(p[0], 5), round(p[1], -3)) for p in front]

    def price(a, b):
        dE = a[2] - b[2]
        return (b[1] - a[1]) / dE if dE > 0 else 'no energy saved'
    for c in cs:
        c['breakeven_prev'] = c['breakeven_cheap'] = None
        if c['b'].get('E_lost_life_MWh') is None:
            continue
        k = key(c['b'])
        if k not in fkeys:
            c['breakeven_prev'] = c['breakeven_cheap'] = 'dominated'
            continue
        i = fkeys.index(k)
        if i > 0:
            c['breakeven_prev'] = price(front[i - 1], front[i])
            c['breakeven_cheap'] = price(front[0], front[i])


def _be_text(v):
    if v is None or isinstance(v, str):
        return v or '-'
    return _f(v, ',.0f')


def _elbow_table(doc, elbows):
    """One column per operating mode: its elbow design's net RTE (conversion only), standing loss, all-in RTE,
    breakeven electricity prices, capex (installed: total, per kWh stored, per kW rated), O&M opex, capex + O&M
    opex, and the installed capex breakdown ($M and share of the capex). elbows: {mode: (label, case)}
    (_section_picks' middle design; breakeven from _breakeven)."""
    from .report import DIM
    cols = list(elbows.items())
    items = list(dict.fromkeys(k for _, (_, c) in cols for k, _ in _capex_rows(c)))
    items = [k for k in items if any(abs(dict(_capex_rows(c)).get(k, 0.0)) >= 0.05e6 for _, (_, c) in cols)]

    def col(c, lab):
        b, opt = c['b'], c['opt']
        P = float(opt.get('P_rated') or 0.0)
        dur = float(opt.get('duration_hr') or 0.0)
        cap = float(b.get('capex0') or 0.0)
        v = dict(_capex_rows(c))
        return ([lab,
                 _f(b['RTE'] * 100, '.2f'),
                 _f(b.get('standing_pct_day', b.get('loss_pct_day')), '.2f'),
                 _f(b.get('RTE_hold', np.nan) * 100, '.2f'),
                 _be_text(c.get('breakeven_prev')),
                 _be_text(c.get('breakeven_cheap')),
                 _f(cap / 1e6, ',.1f'),
                 _f(cap / (P * dur / 1e3), ',.0f') if P and dur else '-',
                 _f(cap / (P / 1e3), ',.0f') if P else '-',
                 _f(_om(b) / 1e6, ',.1f'),
                 _f(b['capex_total'] / 1e6, ',.1f'),
                 '']
                + [f"{_f(v[k] / 1e6, ',.1f')} ({_f(100 * v[k] / cap, '.0f')}%)" if k in v and cap else '-'
                   for k in items])
    labels = (['Elbow case (RTE target)', 'Net RTE, life average, conversion only [%]',
               'Standing loss [%/day of the stored heat]',
               'Net RTE with every loss of the design cycle [%]',
               'Breakeven electricity price vs the next lower-RTE design [$/MWh]',
               'Breakeven electricity price vs the cheapest design [$/MWh]',
               'Capex, installed [$M]', 'Capex per kWh stored [$/kWh]', 'Capex per kW rated [$/kW]',
               'O&M opex over the life [$M]', 'Capex + O&M opex [$M]',
               ('Capex breakdown, installed [$M (share of capex)]', {'bold': True})] + items)
    vals = [col(c, lab) for _, (lab, c) in cols]
    rows = [[labels[i]] + [v[i] for v in vals] for i in range(len(labels))]
    label_w = 2.6
    w = (doc.width - label_w) / len(cols)
    doc.table([''] + [s for s, _ in cols], rows, widths=[label_w] + [w] * len(cols), size=8)
    doc.para("Elbow: the design of each operating mode farthest below the straight line from its lowest- to its "
             "highest-RTE point on the capex + O&M opex vs RTE curve (both axes scaled to that line; the middle "
             "design of the plant figures). Capex: installed, incl. soft costs; per kWh stored = / (rated power x "
             "discharge duration). O&M opex: cell replacements and bare cleanings over the life, present value at "
             "the setup's discount rate. Items under $0.05M in every column are not shown. Breakeven electricity "
             "price: see Optimal designs.", size=8.5, color=DIM)


def _capex_rows(c):
    b, opt = c['b'], c['opt']
    soft = 1 + float(opt['economics'].get('soft_cost_frac', 0.0))
    return [(SHORT.get(k, k.split(' (')[0]), v * soft) for k, v in (b.get('capex_lines') or {}).items()]


def _opex_rows(c):
    """Opex items over the life [$], present value like the objective: O&M (cell replacements, bare cleanings;
    their nominal costs scaled to the O&M present value opex_om, so the two share one discount ratio) and, at an
    electricity price, the electricity (the energy lost). Older records without opex_om_nominal: nominal."""
    from . import optimize as O
    b = c['b']
    rep, cln = b.get('n_rep', 0) * b.get('rep_cost', 0.0), b.get('n_clean', 0) * b.get('clean_cost', 0.0)
    nom = b.get('opex_om_nominal')
    pv = (float(b['opex_om']) / float(nom)) if nom and b.get('opex_om') is not None else 1.0
    out = [('cell replacements', rep * pv), ('bare cleanings', cln * pv)]
    if not O.capex_modes(c['opt']):
        out.append(('electricity (energy lost)', b.get('loss_cost', 0.0)))
    return out


def _storage(c):
    """A case's storage medium (batch case key storage, else the run's overrides, else the case name;
    'carbon_block' when none; the old name 'graphite' read as 'carbon_block')."""
    s = ((c.get('inp') or {}).get('case_setup') or {}).get('storage')
    s = s or (((c.get('opt') or {}).get('overrides') or {}).get('storage') or {}).get('material')
    if not s:
        from . import batch as B
        s = next((k for k, (lab, _) in B.STORAGE_LABEL.items() if ' ' + lab in (c.get('name') or '')), None)
    return _storage_key(s)


def _deposition(c):
    """A case's deposition setting (batch case key deposition, else the run's overrides, else the case name):
    'all' (default), 'bare' or 'none'."""
    from . import batch as B
    d = ((c.get('inp') or {}).get('case_setup') or {}).get('deposition')
    d = d or (((c.get('opt') or {}).get('overrides') or {}).get('deposition') or {}).get('surfaces')
    if not d:
        d = next((k for k, (lab, _) in B.DEPOSITION_LABEL.items() if ' ' + lab in (c.get('name') or '')), None)
    return str(d or 'all').lower()


def _variant(c):
    """(storage medium, deposition setting): the cases a mode puts side by side."""
    return _storage(c), _deposition(c)


REFERENCE = ('carbon_block', 'all')       # the variant the others are compared with: carbon block, full deposition
DEPOSITION_NAME = {'all': 'full deposition', 'bare': 'clean cells', 'none': 'no deposition'}


def _dep_name(d):
    """'full deposition' / 'clean cells' / 'no deposition' / 'gas director (cell deposit x0.1)' of a setting."""
    from . import batch as B
    if d in DEPOSITION_NAME:
        return DEPOSITION_NAME[d]
    try:
        return B.deposition_label(d)[0]
    except (ValueError, TypeError):
        return str(d)

# A case's description, part by part (_facets). The report states the parts every case shares once (Overview,
# _common_text) and names each case only by the parts that vary (_vary, _label): over the batch in the case
# table, within a table in its column headings, over a group in its heading (_group_head). MODE_FACETS: the
# operating mode; each mode gets its own tables and figures.
FACETS = ('plant', 'tag', 'storage', 'deposition', 'cells', 'fix', 'cycle', 'charge', 'discharge', 'ratio', 'objective')
MODE_FACETS = ('plant', 'cycle', 'charge', 'discharge', 'ratio')
FACET_NAME = {'plant': 'plant', 'tag': 'case tag', 'storage': 'storage medium', 'deposition': 'deposition',
              'cells': 'cell cost', 'fix': 'fixed design variable', 'cycle': 'cycle length', 'charge': 'charge time',
              'discharge': 'discharge time', 'ratio': 'charge:discharge', 'objective': 'objective'}


def _facets(c):
    """{facet: text} of a case (FACETS; '' where the case does not give it): plant 'NOAK 25 MW', tag (the batch
    case tag), storage ('carbon block', ...), deposition ('full deposition' / 'clean cells' / 'no deposition'),
    cells (a cell-cost override), fix ('flux 10 W/cm2'), cycle / charge / discharge / ratio, objective ('$25/MWh',
    'RTE 44%', 'RTE max (standing <= 1%/day)')."""
    from . import batch as B
    n = c.get('name') or ''
    f = dict.fromkeys(FACETS, '')
    m = re.match(r'(\S+) ([\d.]+) MW', n)
    f['plant'] = m.group(0) if m else ''
    m = re.search(r'standing <= ([\d.]+)%/day', n)
    f['objective'] = (c.get('target') or '') + (f" (standing <= {m.group(1)}%/day)" if m else '')
    for k, pat in (('cycle', r'[\d.]+ h cycle'), ('charge', r'[\d.]+ h charge(?!:)'),
                   ('discharge', r'[\d.]+ h discharge'), ('ratio', r'charge:discharge [\d.]+:1')):
        m = re.search(pat, n)
        f[k] = m.group(0) if m else ''
    f['storage'] = STORAGE_NAME.get(_storage(c), _storage(c))
    f['deposition'] = _dep_name(_deposition(c))
    fx = B.fix_text(_fixed(c)).strip()
    for lab, unit in ([] if fx else getattr(B, 'FIX_LABEL', {}).values()):
        m = re.search(rf"\b{re.escape(lab)} [\d.]+" + (rf" {re.escape(unit)}" if unit else ''), n)
        if m:
            fx = m.group(0)
            break
    f['fix'] = fx
    cc = (((c.get('opt') or {}).get('overrides') or {}).get('costs') or {}).get('cell_per_cm2')
    f['cells'] = f"cells ${float(cc):g}/cm2" if cc is not None else ''
    m = re.search(r'\[([^\]]+)\]', n)
    f['tag'] = m.group(1) if m else ''
    return f


def _vary(cases, keys=FACETS):
    """The facets (FACETS order) whose text differs among the cases."""
    return [k for k in keys if len({c['facets'][k] for c in cases}) > 1]


def _label(c, keys, empty=''):
    """A case named by the given facets (those it has), joined by commas; `empty` when none."""
    return ', '.join(c['facets'][k] for k in keys if c['facets'][k]) or empty


def _common_text(cases):
    """The parts of the case description every case shares (stated once, in the Overview)."""
    v = set(_vary(cases))
    return _label(cases[0], [k for k in FACETS if k not in v]) if cases else ''


def _group_head(cs, all_cases):
    """Heading of a group of cases (an operating mode): the facets that vary over all_cases but not within the
    group ('' when none)."""
    inner = set(_vary(cs))
    return _label(cs[0], [k for k in _vary(all_cases) if k not in inner])


def _cap1(t):
    return t[:1].upper() + t[1:]


def _medium(c):
    """'carbon block, full deposition' / 'petcoke bed, 25 mm, clean cells' / ... of a case."""
    return _label(c, ('storage', 'deposition'))


def _mode(c):
    """Key of a case's operating mode (MODE_FACETS): the cases of one mode share its tables and figures. In a batch
    without RTE-target cases (no capex vs RTE curves: price and maximum-RTE cases, sweeps) every case is one group,
    so a sweep over e.g. the charge ratio sits in one table (c['mode_key'], set by write_batch_report)."""
    return c.get('mode_key', ' | '.join(c['facets'][k] for k in MODE_FACETS))


def _any_bed(cases):
    """True when any case is another variant than the carbon block with full deposition (another storage medium
    or deposition setting)."""
    return any(_variant(c) != REFERENCE for c in cases)


def _side_by_side(doc, cases, rows_of, label_w=2.1, max_cols=6, size=7.5):
    """Tables with one column per case (chunks of max_cols): rows_of(case) -> [(label, text)], None label = group
    heading. Rows are matched by label: every row any case has, in order, '-' where a case lacks it. Column
    headings: the case facets that vary within the table."""
    keys = _vary(cases)
    for k in range(0, len(cases), max_cols):
        part = cases[k:k + max_cols]
        cols = [rows_of(c) for c in part]
        order = []                                   # (is heading, label) in order, merged over the cases
        for col in cols:
            prev = None
            for lab, txt in col:
                key = (lab is None, txt if lab is None else lab)
                if key not in order:
                    order.insert(order.index(prev) + 1 if prev is not None else 0, key)
                prev = key
        vals = [{lab: txt for lab, txt in col if lab is not None} for col in cols]
        rows = []
        for head, lab in order:
            rows.append([(lab, {'bold': True})] + [''] * len(part) if head
                        else [lab] + [v.get(lab, '-') for v in vals])
        w = (doc.width - label_w) / len(part)
        doc.table([''] + [_label(c, keys, c['target']) for c in part], rows, widths=[label_w] + [w] * len(part),
                  size=size)


def _liner_T_C(c):
    """Liner inner-face temperature [C] at the design's target flux (cells.liner_T_at_flux), from the run's own
    config copy (report_inputs.json base_yaml), else the YAML its inputs.json names; None when not known."""
    import json
    from . import optimize as O
    from .build import load_config
    from .cells import liner_T_at_flux
    if not c.get('run') or c['b'] is None:
        return None
    try:
        base = None
        p = os.path.join(c['run'], 'report_inputs.json')
        if os.path.exists(p):
            with open(p, encoding='utf-8-sig') as fh:
                base = json.load(fh).get('base_yaml')
        if not isinstance(base, dict):
            y = (c.get('inp') or {}).get('base_yaml')
            if not y or not os.path.exists(y):
                return None
            base = load_config(y)
        d = dict(c['b']['design'])
        d.setdefault('T_min_guess_C', c['b'].get('T_min_C', d['T_max_C'] - 500.0))
        return liner_T_at_flux(O.design_cfg(base, d, c['opt'])) - 273.15
    except Exception as e:                                     # noqa: BLE001
        print(f"batch report: liner T of {c['name']}: {type(e).__name__}: {e}")
        return None


def _section_picks(cs):
    """The lowest-RTE, elbow and highest-RTE designs of one mode -> [(label, case)]. RTE-target and
    maximum-RTE cases only when the mode has any; cases with the same optimum count once; the elbow is the
    intermediate design farthest below the line from the lowest- to the highest-RTE point, with both axes
    scaled so that line runs corner to corner."""
    from . import optimize as O
    ok = [c for c in cs if c['b'] is not None]
    pool = [c for c in ok if O.capex_modes(c['opt'])] or ok
    same = {}
    for c in pool:
        same.setdefault((round(c['b']['RTE'], 5), round(c['b']['capex_total'] / 1e3)), []).append(c)
    pts = sorted(same.values(), key=lambda g: g[0]['b']['RTE'])
    if len(pts) > 3:
        x = np.array([g[0]['b']['RTE'] for g in pts])
        y = np.array([g[0]['b']['capex_total'] for g in pts])
        xn = (x - x[0]) / ((x[-1] - x[0]) or 1.0)
        yn = (y - y[0]) / ((y[-1] - y[0]) or 1.0)
        e = 1 + int(np.argmax((xn - yn)[1:-1]))
        pts = [pts[0], pts[e], pts[-1]]

    def label(g):
        if len(g) == 1:
            return g[0]['target']
        return f"{g[0]['target']} to {g[-1]['target']} (one design)"
    return [(label(g), g[0]) for g in pts]


def _media_picks(cs):
    """One design per storage medium when a mode compares media: each medium's lowest-lifetime-cost design at
    the first electricity price of the mode, else its maximum-RTE design. -> ([(title, case)], what) or None"""
    from . import optimize as O
    ok = [c for c in cs if c['b'] is not None and not _fixed(c)]
    media = list(dict.fromkeys(_variant(c) for c in ok))
    if len(media) < 2:
        return None
    price = [c for c in ok if not O.capex_modes(c['opt'])]
    if price:
        pool = [c for c in price if c['target'] == price[0]['target']]
        what = f"the lowest-lifetime-cost design at {price[0]['target']} (screening settings)"
    else:
        pool = [c for c in ok if O.objective_mode(c['opt']) == 'max_rte'] or ok
        what = 'the highest-RTE design'
    picks = []
    keys = [k for k in _vary(ok) if k != 'objective']
    for m in media:
        c = next((c for c in pool if _variant(c) == m), None)
        if c is not None:
            lab = _label(c, keys, _medium(c))
            picks.append((f"{lab}\n{c['target']} optimum" if price else f"{lab}\nhighest RTE", c))
    return picks, what


def _plant_geometry(b):
    """Plan and elevation geometry of an optimum from its saved numbers (layout.plan rebuilds the cluster);
    None when a number is missing."""
    from . import layout as LY
    d = b.get('design') or {}
    keys_b = ('N_ps', 'pitch', 'r_in', 'heater_cavity_side', 'D_hot', 'D_tank', 'H_tank')
    keys_d = ('H_block', 'L', 't_side', 't_top', 'L_bot')
    pat = b.get('layout') or d.get('layout')
    if pat is None or any(b.get(k) is None for k in keys_b) or any(d.get(k) is None for k in keys_d):
        return None
    try:
        lay = LY.plan(pat, int(b['N_ps']))
        p = float(b['pitch'])
        S, S_h = LY.square_side(float(b['r_in'])), float(b['heater_cavity_side'])
        ha, hb = b.get('heater_cavity_a'), b.get('heater_cavity_b')
        rect = bool(ha and hb and abs(float(ha) - float(hb)) > 1e-6)      # hairpin heater: rectangular cavity
        try:
            if rect and b.get('cavity_rot') is not None and b.get('heater_cavity_rot') is not None:
                rot, hrot = float(b['cavity_rot']), float(b['heater_cavity_rot'])
            elif rect:
                rot, hrot, _ = LY.webs_rect(pat, S, float(ha), float(hb), p)
            else:
                (rot, _), hrot = LY.webs(pat, S, S_h, p), 0.0
        except Exception:                                      # noqa: BLE001
            rot, hrot = 0.0, 0.0
        hcav = LY._rect(float(ha), float(hb), rot + hrot) if rect else LY._square(S_h, rot)
        return dict(pattern=pat, N_ps=lay['N'], N_h=lay['N_h'], sticks=np.array(lay['sticks']) * p,
                    heaters=np.array(lay['heaters']) * p, outline=LY.graphite_outline(lay) * p,
                    cav=LY._square(S, rot), hcav=hcav, S=S, S_h=S_h, pitch=p,
                    stick=LY._square(float(d.get('ps_side') or 0.75 * S), rot),
                    D_hot=float(b['D_hot']), D_tank=float(b['D_tank']), H_tank=float(b['H_tank']),
                    H=float(d['H_block']), L=float(d['L']), t_side=float(d['t_side']), t_top=float(d['t_top']),
                    L_bot=float(d['L_bot']), t_rgf=float((b.get('columns') or {}).get('rgf_t') or 0.0))
    except Exception as e:                                     # noqa: BLE001
        print(f"batch report: plant geometry: {type(e).__name__}: {e}")
        return None


PLANT_COL = dict(shell='#4d4d4d', ins='#efe3c2', graphite='#a6a6a6', stick='#2F6DB5', stick_cav='#cfe0f5',
                 heater='#C8432F', heater_cav='#f6d2cb', bottom='#d9cfb4')


def _plant_figure(items):
    """Plan (top row) and elevation (bottom row) of several plants at one common scale.
    items: [(title, case, geometry)] -> figure"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle, Patch
    from .cycle import _cut
    col = PLANT_COL
    n = len(items)
    R = 0.52 * max(g['D_tank'] for _, _, g in items)
    Hm = max(g['H_tank'] for _, _, g in items) + 0.04 * R
    w = 9.6 / max(n, 2)
    fig, axs = plt.subplots(2, n, figsize=(9.6 if n > 1 else 5.0, w * (2 * R + Hm) / (2 * R) + 2.4),
                            gridspec_kw={'height_ratios': [2 * R, Hm]}, squeeze=False)
    for j, (title, c, g) in enumerate(items):
        ap, ae = axs[0, j], axs[1, j]
        r_i, r_o, r_t = 0.5 * g['D_hot'], 0.5 * g['D_hot'] + g['t_side'], 0.5 * g['D_tank']
        # nearest-center row: the elevation cut
        P = np.vstack([g['sticks'], g['heaters']])
        y0 = float(P[np.argmin(np.hypot(*P.T)), 1])
        # ---- plan
        ap.add_patch(Circle((0, 0), r_t, fc='white', ec=col['shell'], lw=1.0))
        ap.add_patch(Circle((0, 0), r_o, fc=col['ins'], ec='k', lw=.4))
        ap.add_patch(Circle((0, 0), r_i, fc=col['ins'], ec='k', lw=.6))
        ap.add_patch(Polygon(g['outline'], closed=True, fc=col['graphite'], ec='k', lw=.4))
        for xy in g['sticks']:
            ap.add_patch(Polygon(g['cav'] + xy, fc=col['stick'], ec='none'))
        for xy in g['heaters']:
            ap.add_patch(Polygon(g['hcav'] + xy, fc=col['heater'], ec='none'))
        ap.plot([-r_t, r_t], [y0, y0], c='k', ls='--', lw=.8)
        ap.set_title(title, fontsize=8.5)
        # ---- elevation
        t_r = g.get('t_rgf', 0.0)                            # base RGF sheet between the bottom stack and the block
        z_b = g['L_bot'] + t_r
        z_t = z_b + g['H']
        ae.add_patch(Rectangle((-r_t, 0), 2 * r_t, g['H_tank'], fc='white', ec=col['shell'], lw=1.0))
        ae.add_patch(Rectangle((-r_o, 0), 2 * r_o, z_t + g['t_top'], fc=col['ins'], ec='k', lw=.4))
        ae.add_patch(Rectangle((-r_i, 0), 2 * r_i, g['L_bot'], fc=col['bottom'], ec='k', lw=.4))
        if t_r > 0:
            ae.add_patch(Rectangle((-r_i, g['L_bot']), 2 * r_i, t_r, fc='#8c6d9e', ec='none'))
        ch = _cut(g['outline'], y0)
        if ch:
            ae.add_patch(Rectangle((ch[0], z_b), ch[1] - ch[0], g['H'], fc=col['graphite'], ec='k', lw=.4))
        for pts, shape, fc, ec in ((g['sticks'], g['cav'], col['stick_cav'], col['stick']),
                                   (g['heaters'], g['hcav'], col['heater_cav'], col['heater'])):
            for xy in pts:
                cx = _cut(shape + xy, y0)
                if cx:
                    ae.add_patch(Rectangle((cx[0], z_b), cx[1] - cx[0], g['H'], fc=fc, ec=ec, lw=.3))
                    cs_ = _cut(g['stick'] + xy, y0) if shape is g['cav'] else None
                    if cs_:                                   # the powerstick, where the cut crosses it
                        ae.add_patch(Rectangle((cs_[0], z_t - g['L']), cs_[1] - cs_[0], g['L'], fc=col['stick'],
                                               ec='none'))
        ae.plot([-r_t, r_t], [z_t + g['t_top']] * 2, c='k', lw=.4)
        b = c['b']
        ae.set_xlabel(f"tank {g['D_tank']:.1f} m dia x {g['H_tank']:.1f} m\nside / top insulation {g['t_side']:.2f} / "
                      f"{g['t_top']:.2f} m\nblock {g['H']:.2f} m, powerstick {g['L']:.2f} m\nbottom stack "
                      f"{g['L_bot']:.2f} m" + (f" + RGF sheet {t_r * 1e3:.0f} mm" if t_r > 0 else '')
                      + f"\n{g['N_ps']} sticks + {g['N_h']} heaters ({g['pattern']})\nnet RTE "
                      f"{b['RTE'] * 100:.2f}%, capex ${b['capex0'] / 1e6:,.1f}M", fontsize=7)
        for a, ylim in ((ap, (-R, R)), (ae, (0, Hm))):
            a.set_xlim(-R, R)
            a.set_ylim(*ylim)
            a.set_aspect('equal')
            a.tick_params(labelsize=7)
            a.spines[['top', 'right']].set_visible(False)
        if j:
            ap.set_yticklabels([])
            ae.set_yticklabels([])
        else:
            ap.set_ylabel('[m]', fontsize=8)
            ae.set_ylabel('height [m]', fontsize=8)
    bed = any(_storage(c) != 'carbon_block' for _, c, _ in items)
    leg = [Patch(fc=col['graphite'], ec='k', label='storage medium (carbon block or petcoke bed)' if bed
                 else 'carbon block'),
           Patch(fc=col['ins'], ec='k', label='insulation (side, top; hot zone outside the storage medium)'),
           Patch(fc=col['stick'], label='stick cavity / powerstick'),
           Patch(fc=col['heater'], label='heater cavity'),
           Patch(fc=col['bottom'], ec='k', label='bottom stack'),
           Patch(fc='white', ec=col['shell'], label='tank shell; above the top insulation: headspace')]
    fig.legend(handles=leg, loc='lower center', ncol=3, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def _plant_section_figure(doc, picks, fig_no, caption):
    """Embed the plan / elevation figure of picks [(title, case)] -> the figure number used (unchanged: none)."""
    import matplotlib.pyplot as plt
    from .report import DIM
    items, missing = [], []
    for title, c in picks:
        g = _plant_geometry(c['b'])
        (items if g else missing).append((title, c, g))
    if items:
        fig = _plant_figure(items)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=170, bbox_inches='tight')
        plt.close(fig)
        fig_no += 1
        doc.figure(buf.getvalue(), caption, f'Figure {fig_no}')
    if missing:
        doc.para("Not drawn (its optimum lacks a saved plant number): " + ', '.join(t for t, _, _ in missing) + '.',
                 size=8.5, color=DIM)
    return fig_no


PLANT_CAPTION = ("Top: plan (tank shell, side insulation, hot-zone circle, carbon block outline, stick cavities blue, "
                 "heater cavities red); the dashed line is the elevation cut, through the row of cavities nearest the "
                 "center. Bottom: elevation along that cut (bottom stack, block with the cavities the row cuts, "
                 "powersticks of length L hanging from the block top, top insulation, headspace up to the tank "
                 "height). All panels at one scale.")


def _setup_overview(s, cs, all_cases, nf, base):
    """One overview bullet of a setup: its lowest-lifetime-cost optimum at each price, its RTE-target range (with
    the cost of each step in RTE), its highest RTE; base {target: optimum of the reference variant (carbon
    block, full deposition)} adds the difference to it for another storage medium / deposition setting."""
    from . import optimize as O
    done = [c for c in cs if c['b'] is not None and not _fixed(c)]

    def vs(c):
        g = base.get(c['target'])
        if g is None or _variant(c) == REFERENCE:
            return ''
        key = 'capex_total' if O.capex_modes(c['opt']) else 'lifetime_cost'
        ref = 'the carbon block' if _deposition(c) == 'all' else 'full deposition'
        return (f" ({_signed_M(c['b'][key] - g[key])} {'capex + O&M opex' if key == 'capex_total' else 'lifetime cost'}, "
                f"{(c['b']['RTE'] - g['RTE']) * 100:+.2f} pt RTE vs {ref})")
    parts = []
    for c in done:
        if not O.capex_modes(c['opt']):
            parts.append(f"lowest lifetime cost at {c['target']}: net RTE {c['b']['RTE'] * 100:.2f}%, capex "
                         f"${c['b']['capex0'] / 1e6:,.1f}M, lifetime cost (capex + opex) "
                         f"${c['b']['lifetime_cost'] / 1e6:,.1f}M" + vs(c))
    pts = sorted([c for c in done if _in_rte_plot(c, all_cases)], key=lambda c: c['b']['RTE'])
    if any(O.objective_mode(c['opt']) == 'min_capex' for c in pts):
        a, z = pts[0]['b'], pts[-1]['b']
        txt = (f"RTE targets: net RTE {a['RTE'] * 100:.1f}% to {z['RTE'] * 100:.1f}% for capex + O&M opex "
               f"${a['capex_total'] / 1e6:,.1f}M to ${z['capex_total'] / 1e6:,.1f}M")
        steps = []
        for p, q in zip(pts[:-1], pts[1:]):
            dr = (q['b']['RTE'] - p['b']['RTE']) * 100
            if dr > 0.05:
                steps.append(f"{p['b']['RTE'] * 100:.1f} to {q['b']['RTE'] * 100:.1f}%: "
                             f"{_signed_M((q['b']['capex_total'] - p['b']['capex_total']) / dr)} per point")
        parts.append(txt + (' (' + '; '.join(steps) + ')' if steps else ''))
    top = [c for c in done if O.objective_mode(c['opt']) == 'max_rte']
    miss = [c for c in nf if c['setup'] == s]
    if top:
        b = top[0]['b']
        parts.append(f"highest RTE {b['RTE'] * 100:.2f}% at capex + O&M opex ${b['capex_total'] / 1e6:,.1f}M" + vs(top[0]))
    elif miss and max((c['max_reached'] or 0.0) for c in miss):
        parts.append(f"highest RTE seen in the unreachable cases {max(c['max_reached'] or 0.0 for c in miss) * 100:.2f}%")
    return '; '.join(parts)


def _overview(doc, cases, meta):
    """Overview section: what every case shares (stated once) and what varies, outcome counts and sweeps, then per
    operating mode one bullet per setup (named by what varies within the mode)."""
    done = [c for c in cases if c['b'] is not None]
    nf = [c for c in cases if c['b'] is None and c['run'] and not c['skipped']]
    sk = [c for c in cases if c['skipped']]
    vary = _vary(cases)
    lines = []
    common = _common_text(cases)
    if common:
        lines.append(f"Common to every case: {common}.")
    if vary:
        lines.append("The cases differ only in " + '; '.join(
            f"{FACET_NAME[k]} ({', '.join(dict.fromkeys(c['facets'][k] or 'none' for c in cases))})" for k in vary)
            + ". Every case below is named by these alone.")
    lines.append(f"{len(cases)} cases: {len(done)} with an optimum, {len(nf)} with no feasible design, {len(sk)} skipped"
                 + (f"; batch run time {meta['hours']:.1f} h." if meta.get('hours') is not None else '.'))
    doc.bullets(lines + _sweep_overview(sweep_groups(cases)))
    modes = {}
    for c in cases:
        modes.setdefault(_mode(c), []).append(c)
    for mode, cs in modes.items():
        media = _any_bed(cs)
        base = {}
        for c in cs:
            if media and c['b'] is not None and _variant(c) == REFERENCE and not _fixed(c):
                base.setdefault(c['target'], c['b'])
        vk = [k for k in _vary(cs) if k != 'objective']
        items = []
        for s in dict.fromkeys(c['setup'] for c in cs):
            sc = [c for c in cs if c['setup'] == s]
            txt = _setup_overview(s, sc, cases, nf, base)
            if txt:
                lab = _label(sc[0], vk)
                items.append((f"{lab}: " if lab else '') + txt + '.')
        if items:
            head = _group_head(cs, cases)
            if head and len(modes) > 1:
                doc.para('', bold_prefix=head)
            doc.bullets(items)


def _cell_model(cl):
    """The cell model of a run's cells inputs, as text."""
    if cl.get('efficiency') is not None:
        return f"flat {float(cl['efficiency']) * 100:.0f}%"
    if cl.get('case') in (None, 'fit'):
        return 'quadratic fit in the emitter temperature'
    dT = cl.get('design_T_C')
    return f"{cl['case']} (designed for " + (f"{float(dT):.0f} C)" if dT is not None else "the emitter T at the target flux)")


def _flat(d, pre=''):
    """{'a': {'b': 1}} -> {'a.b': 1}"""
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def _setup_rows(opt, media=None, deposition=None):
    """Setup table of a case's inputs; media: the storage media of the mode's cases (shown when not only the
    carbon block). Case overrides shown in other rows (cycle, discharge / charge time, storage) are left out."""
    from . import optimize as O
    eco = opt.get('economics') or {}
    cyc = eco.get('cycles_per_year')
    rows = [('Cost scenario', str(O.scenario_name(opt) or 'none').upper()),
            ('Plant rating x discharge', f"{float(opt.get('P_rated', 0)) / 1e6:g} MW x {float(opt.get('duration_hr', 0)):g} h"),
            ('Design charge time', f"{float(opt.get('charge_hr', 0)):g} h"),
            ('Cycle', f"{8760.0 / float(cyc):.0f} h ({float(cyc):.1f} cycles per year)" if cyc else '-'),
            ('Life, soft costs, discount rate', f"{float(eco.get('lifetime_yr', 0)):g} yr, "
                                                f"+{float(eco.get('soft_cost_frac', 0)) * 100:.0f}%, "
                                                f"{float(eco.get('discount_rate', 0) or 0) * 100:g}% real (opex)"),
            ('Cell model', _cell_model(opt.get('cells') or {})),
            ('Layouts searched', str((opt.get('layout') or {}).get('pattern', '-')))]
    if media and set(media) != {'carbon_block'}:
        rows.append(('Storage media', '; '.join(STORAGE_NAME.get(m, m) for m in media)))
    dep_txt = {'all': 'full deposition (cells and bare area)', 'bare': 'clean cells (bare area only)',
               'none': 'no deposition (switched off)'}
    rows.append(('Carbon deposition on the stick', '; '.join(
        dep_txt.get(d) or f"{_dep_name(d)} (full deposition on the bare area, gas director on the stick)"
        for d in (deposition or [O.deposition_surfaces(opt)]))))
    shown = {'economics.cycles_per_year', 'duration_hr', 'charge_hr', 'storage.material', 'deposition.surfaces',
             'gas_curtain.enabled', 'gas_curtain.cell_deposition_factor'}
    ov = {k: v for k, v in _flat(opt.get('overrides')).items() if k not in shown}
    rows.append(('Other case overrides', ', '.join(f"{k} = {v:g}" if isinstance(v, float) else f"{k} = {v}"
                                                   for k, v in ov.items()) or 'none'))
    return rows


def write_batch_report(log, out_path=None):
    """Write the batch summary report (module docstring). -> path of the .docx"""
    import matplotlib.pyplot as plt
    from . import optimize as O
    from . import rte_curve as RC
    from .report import _Doc, _git, DIM, WARN
    cases, meta = collect(log)
    curves = any(c['opt'] and O.objective_mode(c['opt']) == 'min_capex' for c in cases)
    for c in cases:
        c['mode_key'] = ' | '.join(c['facets'][k] for k in MODE_FACETS) if curves else ''
    out_path = out_path or re.sub(r'\.log$', '', log) + '_summary.docx'
    stamp = re.search(r'batch_(\d{8})_(\d{6})', os.path.basename(log))
    when = (_dt.datetime.strptime(''.join(stamp.groups()), '%Y%m%d%H%M%S').strftime('%Y-%m-%d %H:%M')
            if stamp else meta.get('start') or '-')
    doc = _Doc()
    doc.title(f"Optimizer batch summary: {os.path.basename(log)[:-4] if log.endswith('.log') else log}",
              f"Batch started {when}; report generated {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')}; "
              f"code {_git()}. Log {log}.")
    doc.h1('Overview')
    _overview(doc, cases, meta)
    done = [c for c in cases if c['b'] is not None]

    # capex vs RTE
    names = {c['run']: c['name'] for c in cases if c['run']}     # reused runs: this batch's case names
    curve = [c for c in done if _in_rte_plot(c, cases)]          # single fixed-variable points: sweep figure
    curve_setups = {c['setup'] for c in curve}
    tab = RC.collect([c['run'] for c in curve], names=names)
    fig_no = 0
    if tab:
        fig_no += 1
        doc.h1('Capex + O&M opex vs round-trip efficiency')
        fig = RC.plot(tab, y='capex_total', fronts=RC.fronts([c['run'] for c in cases if c['run'] and os.path.isdir(c['run'])
                                                              and c['setup'] in curve_setups], names=names,
                                                             all_objectives=True))
        ax = fig.axes[0]
        setups = list(dict.fromkeys(r['setup'] for r in tab))
        # the lowest-lifetime-cost designs at an electricity price (same setup): squares in the setup's color
        priced = [c for c in done if not O.capex_modes(c['opt']) and not _fixed(c) and c['setup'] in setups]
        for c in priced:
            ax.plot(c['b']['RTE'] * 100, c['b']['capex_total'] / 1e6, 's', mfc=RC.COLORS[setups.index(c['setup'])],
                    mec='#fcfcfb', ms=8, mew=1.5, zorder=3)
        # legend: each line (setup) named by what varies between the lines (the rest is in the Overview)
        of = {c['setup']: c for c in cases}
        lkeys = [k for k in _vary([of[s] for s in setups if s in of]) if k != 'objective']
        leg = ax.get_legend()
        hs = list(getattr(leg, 'legend_handles', None) or leg.legendHandles)
        labs = [t.get_text() for t in leg.get_texts()]
        labs = [_label(of[t], lkeys, 'optimum at each RTE target') if t in of else t for t in labs]
        if priced:
            from matplotlib.lines import Line2D
            hs.append(Line2D([], [], ls='none', marker='s', mfc=RC.TEXT2, mec='#fcfcfb', ms=8))
            labs.append(f"lowest lifetime cost at {priced[0]['target']} (screening)")
        ax.legend(hs, labs, frameon=False, fontsize=8.5, labelcolor=RC.TEXT)
        dashed = False
        for k, s in enumerate(setups):        # unreachable targets without a maximum-RTE case: highest RTE seen
            if any(r['setup'] == s and r['status'].startswith('max RTE') for r in tab):
                continue
            hi = [c['max_reached'] for c in cases if c['setup'] == s and c['max_reached'] is not None]
            if hi:
                dashed = True
                ax.axvline(max(hi) * 100, color=RC.COLORS[k], ls='--', lw=1.2, zorder=1)
                ax.annotate(f"highest RTE seen\n{max(hi) * 100:.2f}% (no optimum)", (max(hi) * 100, 0.5),
                            xycoords=('data', 'axes fraction'), xytext=(-6, 0), textcoords='offset points',
                            ha='right', va='center', fontsize=8, color=RC.TEXT2)
                ax.set_xlim(right=max(ax.get_xlim()[1], max(hi) * 100 + 0.3))
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=170, bbox_inches='tight')
        plt.close(fig)
        st = [r['status'] for r in tab]
        cap = ["Minimum capex + O&M opex (installed cost + cell replacements + cleanings over the life, incl. soft "
               "costs; no electricity) vs net RTE (conversion only)"
               + (f", one line per {' / '.join(FACET_NAME[k] for k in lkeys)}." if lkeys else '.')]
        if any(RC.limiting(v) for v in st):
            cap.append("Filled circles: an RTE target limits the design (trimmed into the target band at detailed "
                       "settings).")
        if 'not limiting' in st:
            cap.append("Hollow circles: the cheapest design already beats the RTE target.")
        if any(v.startswith('max RTE') for v in st):
            cap.append("Diamonds: the setup's maximum-RTE case (highest RTE, with a very weak capex weight; detailed "
                       "settings).")
        if 'screening' in st:
            cap.append("x: screening settings only.")
        if priced:
            cap.append("Squares: the setup's lowest-lifetime-cost design at an electricity price (capex + opex, the "
                       "opex incl. the energy lost over the life at that price; plotted at its capex + O&M opex; "
                       "screening settings).")
        cap.append("Thin step line: the lowest capex + O&M opex of any design the setup's runs logged at or above that RTE "
                   "(screening settings), which shows the curve's shape between the optimized points.")
        if dashed:
            cap.append("Dashed line: the highest RTE any design reached in a setup's unreachable cases, when it has no "
                       "maximum-RTE case.")
        if any(c['b'] is None and c['run'] for c in cases):
            cap.append("Targets no design reached have no point (see the case table).")
        doc.figure(buf.getvalue(), ' '.join(cap), f'Figure {fig_no}')

    # sweeps over a fixed design variable (batch case key fix)
    groups = sweep_groups(cases)
    if groups:
        fig_no = _sweep_section(doc, groups, fig_no)

    # case outcomes
    doc.h1('Cases')
    keys = _vary(cases)
    rows = []
    for c in cases:
        b = c['b']
        col = None if b is not None else (DIM if c['skipped'] else WARN)
        cell = (lambda t: (t, {'color': col}) if col else t)
        rows.append([cell(_label(c, keys, c['target'])), cell(c['outcome']),
                     _f(b['RTE'] * 100, '.2f') if b else '-',
                     _f(b.get('capex0', np.nan) / 1e6, ',.1f') if b else '-',
                     _f(b['capex_total'] / 1e6 if O.capex_modes(c['opt']) else b.get('lifetime_cost', np.nan) / 1e6,
                        ',.1f') if b else '-',
                     os.path.basename(os.path.normpath(c['run'])) if c['run'] else '-'])
    doc.table(['case', 'outcome', 'net RTE %', 'capex $M', 'objective $M', 'run folder'],
              rows, widths=[2.0, 1.7, 0.55, 0.65, 0.6, 1.6], size=7.5)
    doc.para("Net RTE: life average (clean and worn cells), conversion only (heater supply, inverters, cells, "
             "stick non-cell area, floor and heat-rejection fans; the insulation and heater-lead losses are the "
             "standing loss, reported apart). Capex: installed. Objective: capex + O&M opex for RTE-target and "
             "maximum-RTE cases, capex + opex (incl. electricity) for price cases. RTE-target "
             "and maximum-RTE optima are at detailed settings; the others (lowest lifetime cost at an electricity "
             "price) at the optimizer's screening settings, so compare RTE within one kind of case. Each case's run "
             "folder holds its full report.", size=8.5, color=DIM)

    if done:
        for c in done:                               # liner inner-face T at the target flux (~0.1 s each)
            c['liner_T_C'] = _liner_T_C(c)
        modes = {}
        for c in done:
            modes.setdefault(_mode(c), []).append(c)
        doc.h1('Optimal designs')
        elbows = {}                                  # mode heading -> its elbow design (capex vs RTE curves only)
        heads = {s: _group_head(cs, done) for s, cs in modes.items()}
        for s, cs in modes.items():
            head = heads[s]
            if head and len(modes) > 1:
                doc.h2(head)
            if not all(_fixed(c) for c in cs):       # a capex vs RTE curve (not a fixed-variable sweep)
                _breakeven(cs)
            _side_by_side(doc, cs, _design_rows)
            if all(_fixed(c) for c in cs):           # a sweep: its plant figures are in the sweep section
                continue
            mp = _media_picks(cs)
            if mp and len(mp[0]) >= 2:
                bed = any(_storage(c) not in ('carbon_block', 'iso_graphite') for _, c in mp[0])
                each = ' / '.join(FACET_NAME[k] for k in _vary([c for _, c in mp[0]]) if k != 'objective')
                fig_no = _plant_section_figure(doc, mp[0], fig_no, _cap1(
                    (f"{head}: " if head else '') + f"{mp[1]} of each {each or 'variant'}. "
                    + (PLANT_CAPTION.replace('carbon block outline', 'outline of the storage medium (carbon block '
                                             'or petcoke bed)') if bed else PLANT_CAPTION)))
                continue
            picks = _section_picks(cs)
            if len(picks) == 3:
                elbows[head or 'all cases'] = picks[1]
            if len(picks) >= 2:
                fig_no = _plant_section_figure(doc, picks, fig_no, (f"{head}: t" if head else 'T') + "he lowest-RTE, elbow and highest-RTE "
                                               "designs (elbow: the design farthest below the straight line from the "
                                               "lowest- to the highest-RTE point of the capex vs RTE curve, both axes "
                                               "scaled to that line). " + PLANT_CAPTION)
        doc.para("Liner inner T at the target flux: the liner inner-face temperature at which the design's clean cells "
                 "absorb the cell flux target (for bandgap-optimized cells designed for the target flux, the design "
                 "emitter temperature).", size=8.5, color=DIM)
        if any('breakeven_prev' in c for c in done):
            doc.para("Breakeven electricity price: the price of electricity at which a design's extra capex + O&M "
                     "opex over a lower-RTE design of the same operating mode is paid back by the electricity it "
                     "saves: (capex + O&M opex difference) / (energy lost difference), energy lost = AC in - net AC "
                     "out over the design cycle (conversion and standing losses), one price for charge and discharge, discounted as "
                     "the electricity opex (an equal yearly cost at the setup's discount rate). Above this price the "
                     "higher-RTE design has the lower capex + opex. 'Next lower-RTE design': the step from the "
                     "previous distinct design on the curve (the marginal price); 'cheapest design': from the mode's "
                     "cheapest design. Only designs on the mode's front count (no other design has both a higher "
                     "RTE and a lower capex + O&M opex); 'dominated': another design beats this one on both; 'no energy "
                     "saved': the higher conversion RTE is offset by a larger standing loss.",
                     size=8.5, color=DIM)
        doc.h1('Capex and opex breakdown')
        items = list(dict.fromkeys(k for c in done for k, _ in _capex_rows(c)))
        oitems = list(dict.fromkeys(k for c in done for k, _ in _opex_rows(c)))
        small = set()
        for s, cs in modes.items():
            vals = [dict(_capex_rows(c)) for c in cs]
            keep = [k for k in items if any(abs(v.get(k, 0.0)) >= 0.05e6 for v in vals)]
            small |= {k for k in items if k not in keep and any(k in v for v in vals)}
            priced = any(not O.capex_modes(c['opt']) for c in cs)

            def capex_rows(c, keep=keep, priced=priced):
                v, o = dict(_capex_rows(c)), dict(_opex_rows(c))
                b = c['b']
                return ([(None, 'Capex (installed)')] + [(k, _f(v[k] / 1e6, ',.1f') if k in v else '-') for k in keep]
                        + [('capex', _f(b['capex0'] / 1e6, ',.1f')), (None, 'Opex over the life')]
                        + [(k, _f(o[k] / 1e6, ',.1f') if k in o else '-') for k in oitems
                           if priced or k != 'electricity (energy lost)']
                        + [('opex', _f(sum(o.values()) / 1e6, ',.1f'))]
                        + ([('capex + opex (lifetime cost)', _f(b['lifetime_cost'] / 1e6, ',.1f')
                             if not O.capex_modes(c['opt']) else '-')] if priced else []))
            if heads[s] and len(modes) > 1:
                doc.h2(heads[s])
            _side_by_side(doc, cs, capex_rows, label_w=1.9)
        doc.para("$M incl. soft costs. Opex: every cell replacement and bare cleaning over the life, and (price cases) "
                 "the electricity bought to cover the energy lost over the life (every loss of the design cycle, "
                 "standing losses included), as a "
                 "present value at the setup's discount rate (each replacement and cleaning at its year, the "
                 "electricity as an equal yearly cost). '-': the item does not apply to that design."
                 + (f" Under $0.05M in every case (not shown): {', '.join(sorted(small))}." if small else ''),
                 size=8.5, color=DIM)
        if elbows:
            doc.h1('Elbow designs by operating mode')
            _elbow_table(doc, elbows)

    # setup and bounds
    from . import batch as B
    setups, media_of, mode_cases = {}, {}, {}
    for c in cases:                     # one per operating mode (a sweep's fixed values, the storage media: one setup)
        s = _mode(c)
        media_of.setdefault(s, []).append(_variant(c))
        mode_cases.setdefault(s, []).append(c)
        if c['opt'] and s not in setups:
            setups[s] = c['opt']
    if setups:
        doc.h1('Setup and search bounds')
        for s, opt in setups.items():
            head = _group_head(mode_cases[s], cases)
            if head and len(setups) > 1:
                doc.h2(head)
            doc.kv(_setup_rows(opt, list(dict.fromkeys(m for m, _ in media_of[s])),
                               list(dict.fromkeys(d for _, d in media_of[s]))), w0=2.4)
        opt = next(iter(setups.values()))
        bnd = []
        for v in O.design_vars(opt):
            lo, hi = float(v[1]), float(v[2])
            bnd.append([v[0], f"{lo:g}", f"{hi:g}", 'pinned' if hi <= lo else ('integer' if v[3] else ''),
                        v[4] if len(v) > 4 else ''])
        doc.h2('Design-variable bounds (first case of the batch)')
        doc.table(['variable', 'min', 'max', '', 'meaning'], bnd, widths=[0.9, 0.6, 0.6, 0.6, doc.width - 2.7], size=7.5)
    doc.save(out_path)
    return out_path
