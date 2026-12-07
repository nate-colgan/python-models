"""
Batch summary report (Word): one document per batch of optimizer cases (thermal/batch.py).

    path = write_batch_report('opt_runs/batch_<time>.log')     # -> opt_runs/batch_<time>_summary.docx

Reads the batch log (the cases in order, their run folders, skipped and unreachable cases) and every run
folder's optimum (thermal/rte_curve.load_optimum: optimum.json at detailed settings for RTE-target and
maximum-RTE cases, else the best logged design). Sections:
  - overview: outcomes, the capex range and the cost of each step in RTE, the highest RTE reached
  - capex vs RTE plot (thermal/rte_curve.plot; RTE-target and maximum-RTE cases, one line per setup)
  - sweeps over a fixed design variable (batch case key fix, e.g. the cell flux target): net RTE, lifetime
    capex, standing loss (%/day) and footprint vs the fixed value (one panel each, one line per objective), a
    comparison table of every case, and for the lowest, middle and highest value of each objective a to-scale
    plan / elevation of the whole plant and the run's own cycle time-series figure (figures/cycle_timeseries.png)
  - case outcomes table
  - the optimal designs' key parameters side by side, one table per operating mode (results, plant incl. the
    liner inner T at the target flux), with a to-scale plan / elevation of the mode's lowest-RTE, elbow and
    highest-RTE designs (_section_picks, _plant_geometry)
  - lifetime capex breakdown side by side, one table per operating mode
  - setup and design-variable bounds of the batch
The batch writes it at its end (settings batch_report); notebook cell [opt_batch_report] writes it for any log.
"""
import datetime as _dt
import io
import os
import re

import numpy as np

INCH = 0.0254
SHORT = {'tank (containment, insulation, supports, foundation)': 'tank',
         'liners (grafoil walls, CFC floor)': 'liners',
         'shades (RGF vanes, axles, drives)': 'shades'}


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


AXIS = {'avg_flux': 'Cell flux target [W/cm2]'}     # axis label of a fixed design variable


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
    t = ('maximum RTE' if m == 'max_rte' else f"minimum lifetime capex at {c['target']}" if m == 'min_capex'
         else f"minimum lifetime cost at {c['target']}")
    return f"{lab.rsplit(': ', 1)[0]}: {t}" if with_setup and lab else t


def _footprint_m2(b):
    D = b.get('D_tank')
    return np.pi * float(D) ** 2 / 4 if D is not None else np.nan


# the sweep's comparison quantities: key, label, unit, value of an optimum, format
SWEEP_PARAMS = [
    ('RTE', 'Net RTE (life average)', '%', lambda b: b['RTE'] * 100, '.2f'),
    ('capex', 'Lifetime capex', '$M', lambda b: b['capex_total'] / 1e6, ',.1f'),
    ('loss', 'Standing loss (insulation)', '%/day', lambda b: b.get('loss_pct_day', np.nan), '.3f'),
    ('footprint', 'System footprint (tank plan area)', 'm2', _footprint_m2, ',.0f'),
]


def _sweep_labels(groups):
    multi = len({lab.rsplit(': ', 1)[0] for (_, lab) in groups}) > 1
    return {g: _objective_label(cs[0], multi, g[1]) for g, cs in groups.items()}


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
            best = (f"lowest {'lifetime capex' if O.capex_modes(cs[i]['opt']) else 'lifetime cost'} "
                    f"${O.obj_cost(cs[i]['b']) / 1e6:,.1f}M at {x[i]:g}{unit} (net RTE {cs[i]['b']['RTE'] * 100:.2f}%)")
        rte = [c['b']['RTE'] * 100 for c in cs]
        out.append(f"Sweep, {labels[(k, lab)]} ({lab.rsplit(': ', 1)[0]}), {what.lower()} {min(x):g} to {max(x):g}{unit}: "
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
                        + [_f(b.get('capex0', np.nan) / 1e6, ',.1f')]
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
            f"lifetime capex ${b['capex_total'] / 1e6:,.1f}M.")


def _sweep_section(doc, groups, fig_no):
    """The sweep part of the batch report (from write_batch_report) -> the last figure number used."""
    import matplotlib.pyplot as plt
    from .report import DIM, WARN
    var = next(iter(groups))[0]
    what = AXIS.get(var, var).split(' [')[0].lower()
    labels = _sweep_labels(groups)
    doc.h1(f"Sweep: {what} fixed, every other design variable optimized")
    doc.para(f"Each point is one optimizer run with {var} held at that value and every other design variable "
             f"searched. Electricity-price cases minimize the lifetime cost (lifetime capex + the energy lost over "
             f"the life at that price; best design at the optimizer's screening settings). Maximum-RTE cases maximize "
             f"net RTE with a very weak capex weight (checked at detailed settings). Standing loss: the heat lost "
             f"through the insulation per day, averaged over the cycle, as a % of the heat stored over the full block "
             f"swing. Footprint: the tank's plan area (pi D^2 / 4).")
    fig_no += 1
    fig = _sweep_figure(groups)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=170, bbox_inches='tight')
    plt.close(fig)
    doc.figure(buf.getvalue(), f"Net RTE, lifetime capex, standing loss and footprint of each run's optimum vs the "
               f"{what}, one line per objective.", f'Figure {fig_no}')
    doc.table([AXIS.get(var, var), 'net RTE %', 'lifetime capex $M', 'initial capex $M', 'standing loss %/day',
               'footprint m2', 'tank dia x height m', 'sticks + heaters'], _sweep_table_rows(groups),
              widths=[1.0, 0.6, 0.75, 0.7, 0.75, 0.7, 0.9, doc.width - 5.4], size=7.5)
    doc.para("Lifetime capex: initial capex plus cell replacements and bare-area cleanings over the life, with soft "
             "costs. Net RTE: life average (clean and worn cells), incl. floor fans, heat rejection and heater leads.",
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


def _design_rows(c):
    """(label, text) rows of one optimum for the side-by-side table; None label = group heading."""
    b, opt = c['b'], c['opt']
    d = b['design']
    P = float(opt.get('P_rated') or 0.0)
    dur = float(opt.get('duration_hr') or 0.0)
    hs = b.get('heater') or {}
    rows = [
        (None, 'Results'),
        ('Net RTE, life average [%]', _f(b['RTE'] * 100, '.2f')),
        ('Result', c['outcome']),
    ] + ([('Highest RTE found [%] (its lifetime capex)',
           f"{_f(b['max_rte_found'] * 100, '.2f')} ({_f(b.get('max_rte_capex', np.nan) / 1e6, ',.1f')} $M)")]
         if b.get('max_rte_found') is not None else []) + [
        ('Lifetime capex [$M]', _f(b['capex_total'] / 1e6, ',.1f')),
        ('Lifetime capex per kW rated [$/kW]', _f(b['capex_total'] / (P / 1e3), ',.0f') if P else '-'),
        ('Lifetime capex per kWh stored [$/kWh]', _f(b['capex_total'] / (P * dur / 1e3), ',.0f') if P and dur else '-'),
        ('Cell replacements / bare cleanings', f"{b.get('n_rep', '-')} / {b.get('n_clean', '-')}"),
        ('Energy lost over the life [GWh]', _f(b.get('E_lost_life_MWh', np.nan) / 1e3, ',.0f')),
        (None, 'Plant'),
        ('Layout', str(b.get('layout') or d.get('layout') or '-')),
        ('Powersticks / heaters', f"{b.get('N_ps', '-')} / {b.get('N_h', '-')}"),
        ('Powerstick [mm square x m long]', f"{_f(d['ps_side'] * 1e3, '.0f')} x {_f(d['L'], '.2f')}"),
        ('Stick cavity (liner) [mm square]', _f(d['liner_side'] * 1e3, '.0f')),
        ('Cell flux target [W/cm2]', _f(d['avg_flux'], '.2f')),
        ('Liner inner T at the target flux [C]', _f(c.get('liner_T_C'), '.0f')),
        ('Block height [m]', _f(d['H_block'], '.2f')),
        ('Block T_max / T_min [C]', f"{_f(d['T_max_C'], '.0f')} / {_f(b.get('T_min_C'), '.0f')}"),
        ('Block swing [C]', _f(b.get('swing'), '.0f')),
        ('Insulation side / top [m]', f"{_f(d['t_side'], '.2f')} / {_f(d['t_top'], '.2f')}"),
        ('Bottom stack L_bot [m]', _f(d.get('L_bot'), '.2f')),
        ('Shade thickness [in]', _f(d['shade_thickness'] / INCH, '.2f')),
        ('Heater power [kW each]', _f(hs.get('P_heater', np.nan) / 1e3, ',.0f')),
        ('Grid interconnect [MW]', _f(b.get('interconnect_kW', np.nan) / 1e3, ',.1f')),
        ('Tank [m dia x m tall]', f"{_f(b.get('D_tank'), '.1f')} x {_f(b.get('H_tank'), '.1f')}"),
    ]
    if 'lead_w' in d or b.get('E_lead_lost_MWh') is not None:
        rows += [(None, 'Heater leads'),
                 ('Lead loss weight lead_w [$/MWh]', _f(d.get('lead_w'), '.0f')),
                 ('Lead losses [MWh per cycle]', _f(b.get('E_lead_lost_MWh'), ',.1f'))]
    return rows


def _capex_rows(c):
    b, opt = c['b'], c['opt']
    soft = 1 + float(opt['economics'].get('soft_cost_frac', 0.0))
    out = [(SHORT.get(k, k.split(' (')[0]), v * soft) for k, v in (b.get('capex_lines') or {}).items()]
    out += [('cell replacements', b.get('n_rep', 0) * b.get('rep_cost', 0.0)),
            ('bare cleanings', b.get('n_clean', 0) * b.get('clean_cost', 0.0))]
    return out


def _mode(c):
    """A case's setup without its fixed design variables (one operating mode: one table / figure)."""
    from . import batch as B
    return c['setup'].replace(B.fix_text(_fixed(c)), '').strip()


def _col_head(c, multi):
    """Column heading of a case: its target (+ the fixed value), with the setup when the table mixes setups."""
    from . import batch as B
    t = c['target'] + (f",{B.fix_text(_fixed(c))}" if _fixed(c) else '')
    return f"{_mode(c)}: {t}" if multi else t


def _side_by_side(doc, cases, rows_of, label_w=2.1, max_cols=6, size=7.5):
    """Tables with one column per case (chunks of max_cols): rows_of(case) -> [(label, text)], None label = group
    heading. Rows are matched by label: every row any case has, in order, '-' where a case lacks it."""
    multi = len({_mode(c) for c in cases}) > 1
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
        doc.table([''] + [_col_head(c, multi) for c in part], rows, widths=[label_w] + [w] * len(part), size=size)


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
        try:
            rot, _ = LY.webs(pat, S, S_h, p)
        except Exception:                                      # noqa: BLE001
            rot = 0.0
        return dict(pattern=pat, N_ps=lay['N'], N_h=lay['N_h'], sticks=np.array(lay['sticks']) * p,
                    heaters=np.array(lay['heaters']) * p, outline=LY.graphite_outline(lay) * p,
                    cav=LY._square(S, rot), hcav=LY._square(S_h, rot), S=S, S_h=S_h, pitch=p,
                    stick=LY._square(float(d.get('ps_side') or 0.75 * S), rot),
                    D_hot=float(b['D_hot']), D_tank=float(b['D_tank']), H_tank=float(b['H_tank']),
                    H=float(d['H_block']), L=float(d['L']), t_side=float(d['t_side']), t_top=float(d['t_top']),
                    L_bot=float(d['L_bot']))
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
        z_b, z_t = g['L_bot'], g['L_bot'] + g['H']
        ae.add_patch(Rectangle((-r_t, 0), 2 * r_t, g['H_tank'], fc='white', ec=col['shell'], lw=1.0))
        ae.add_patch(Rectangle((-r_o, 0), 2 * r_o, z_t + g['t_top'], fc=col['ins'], ec='k', lw=.4))
        ae.add_patch(Rectangle((-r_i, 0), 2 * r_i, z_b, fc=col['bottom'], ec='k', lw=.4))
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
                      f"{g['L_bot']:.2f} m\n{g['N_ps']} sticks + {g['N_h']} heaters ({g['pattern']})\nnet RTE "
                      f"{b['RTE'] * 100:.2f}%, lifetime capex ${b['capex_total'] / 1e6:,.1f}M", fontsize=7)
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
    leg = [Patch(fc=col['graphite'], ec='k', label='graphite block'),
           Patch(fc=col['ins'], ec='k', label='insulation (side, top; hot zone outside the graphite)'),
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


PLANT_CAPTION = ("Top: plan (tank shell, side insulation, hot-zone circle, graphite outline, stick cavities blue, "
                 "heater cavities red); the dashed line is the elevation cut, through the row of cavities nearest the "
                 "center. Bottom: elevation along that cut (bottom stack, block with the cavities the row cuts, "
                 "powersticks of length L hanging from the block top, top insulation, headspace up to the tank "
                 "height). All panels at one scale.")


def _overview(cases, meta, log):
    from . import optimize as O
    done = [c for c in cases if c['b'] is not None]
    nf = [c for c in cases if c['b'] is None and c['run'] and not c['skipped']]
    sk = [c for c in cases if c['skipped']]
    out = [f"{len(cases)} cases: {len(done)} with an optimum, {len(nf)} with no feasible design, {len(sk)} skipped"
           + (f"; batch run time {meta['hours']:.1f} h." if meta.get('hours') is not None else '.')]
    out += _sweep_overview(sweep_groups(cases))
    for s in dict.fromkeys(c['setup'] for c in cases):
        pts = sorted([c for c in done if c['setup'] == s and _in_rte_plot(c, cases)], key=lambda c: c['b']['RTE'])
        if not pts:
            continue
        a, z = pts[0]['b'], pts[-1]['b']
        txt = (f"{s}: net RTE {a['RTE'] * 100:.1f}% to {z['RTE'] * 100:.1f}% for lifetime capex "
               f"${a['capex_total'] / 1e6:,.1f}M to ${z['capex_total'] / 1e6:,.1f}M")
        steps = []
        for p, q in zip(pts[:-1], pts[1:]):
            dr = (q['b']['RTE'] - p['b']['RTE']) * 100
            if dr > 0.05:
                steps.append(f"{p['b']['RTE'] * 100:.1f} to {q['b']['RTE'] * 100:.1f}%: "
                             f"{_signed_M((q['b']['capex_total'] - p['b']['capex_total']) / dr)} per point")
        if steps:
            txt += ' (' + '; '.join(steps) + ')'
        top = [c for c in pts if c['b'].get('trim_status', '').startswith('max RTE')]
        miss = [c for c in nf if c['setup'] == s]
        if top:
            txt += f". Highest RTE of the setup: {top[0]['b']['RTE'] * 100:.2f}% (maximum-RTE case)"
        elif miss:
            hi = max((c['max_reached'] or 0.0) for c in miss)
            if hi:
                txt += f". Highest RTE seen in the unreachable cases: {hi * 100:.2f}%"
        out.append(txt + '.')
    return out


def _cell_model(cl):
    """The cell model of a run's cells inputs, as text."""
    if cl.get('efficiency') is not None:
        return f"flat {float(cl['efficiency']) * 100:.0f}%"
    if cl.get('case') in (None, 'fit'):
        return 'quadratic fit in the emitter temperature'
    dT = cl.get('design_T_C')
    return f"{cl['case']} (designed for " + (f"{float(dT):.0f} C)" if dT is not None else "the emitter T at the target flux)")


def _setup_rows(opt):
    from . import optimize as O
    eco = opt.get('economics') or {}
    cyc = eco.get('cycles_per_year')
    rows = [('Cost scenario', str(O.scenario_name(opt) or 'none').upper()),
            ('Plant rating x discharge', f"{float(opt.get('P_rated', 0)) / 1e6:g} MW x {float(opt.get('duration_hr', 0)):g} h"),
            ('Design charge time', f"{float(opt.get('charge_hr', 0)):g} h"),
            ('Cycle', f"{8760.0 / float(cyc):.0f} h ({float(cyc):.1f} cycles per year)" if cyc else '-'),
            ('Life, soft costs', f"{float(eco.get('lifetime_yr', 0)):g} yr, +{float(eco.get('soft_cost_frac', 0)) * 100:.0f}%"),
            ('Cell model', _cell_model(opt.get('cells') or {})),
            ('Layouts searched', str((opt.get('layout') or {}).get('pattern', '-'))),
            ('Case overrides', str(opt.get('overrides') or 'none'))]
    return rows


def write_batch_report(log, out_path=None):
    """Write the batch summary report (module docstring). -> path of the .docx"""
    import matplotlib.pyplot as plt
    from . import optimize as O
    from . import rte_curve as RC
    from .report import _Doc, _git, DIM, WARN
    cases, meta = collect(log)
    out_path = out_path or re.sub(r'\.log$', '', log) + '_summary.docx'
    stamp = re.search(r'batch_(\d{8})_(\d{6})', os.path.basename(log))
    when = (_dt.datetime.strptime(''.join(stamp.groups()), '%Y%m%d%H%M%S').strftime('%Y-%m-%d %H:%M')
            if stamp else meta.get('start') or '-')
    doc = _Doc()
    doc.title(f"Optimizer batch summary: {os.path.basename(log)[:-4] if log.endswith('.log') else log}",
              f"Batch started {when}; report generated {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')}; "
              f"code {_git()}. Log {log}.")
    doc.h1('Overview')
    doc.bullets(_overview(cases, meta, log))
    done = [c for c in cases if c['b'] is not None]

    # capex vs RTE
    names = {c['run']: c['name'] for c in cases if c['run']}     # reused runs: this batch's case names
    curve = [c for c in done if _in_rte_plot(c, cases)]          # single fixed-variable points: sweep figure
    curve_setups = {c['setup'] for c in curve}
    tab = RC.collect([c['run'] for c in curve], names=names)
    fig_no = 0
    if tab:
        fig_no += 1
        doc.h1('Lifetime capex vs round-trip efficiency')
        fig = RC.plot(tab, y='capex_total', fronts=RC.fronts([c['run'] for c in cases if c['run'] and os.path.isdir(c['run'])
                                                              and c['setup'] in curve_setups], names=names))
        ax = fig.axes[0]
        setups = list(dict.fromkeys(r['setup'] for r in tab))
        for k, s in enumerate(setups):        # unreachable targets without a maximum-RTE case: highest RTE seen
            if any(r['setup'] == s and r['status'].startswith('max RTE') for r in tab):
                continue
            hi = [c['max_reached'] for c in cases if c['setup'] == s and c['max_reached'] is not None]
            if hi:
                ax.axvline(max(hi) * 100, color=RC.COLORS[k], ls='--', lw=1.2, zorder=1)
                ax.annotate(f"highest RTE seen\n{max(hi) * 100:.2f}% (no optimum)", (max(hi) * 100, 0.5),
                            xycoords=('data', 'axes fraction'), xytext=(-6, 0), textcoords='offset points',
                            ha='right', va='center', fontsize=8, color=RC.TEXT2)
                ax.set_xlim(right=max(ax.get_xlim()[1], max(hi) * 100 + 0.3))
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=170, bbox_inches='tight')
        plt.close(fig)
        doc.figure(buf.getvalue(), "Minimum lifetime capex (initial + cell replacements + cleanings, incl. soft costs) "
                   "at each net RTE target, one line per setup. Filled circles: the target limits the design (trimmed "
                   "into the target band at detailed settings); hollow: the cheapest design already beats the target; "
                   "diamond: the setup's maximum-RTE case (highest RTE, with a very weak capex weight); x: screening "
                   "settings only. Thin step line: the minimum-capex edge of every design the setup's "
                   "runs logged (lowest lifetime capex for at least that RTE, screening settings), where the curve's bend "
                   "shows between and beyond the targets. Dashed line: the highest RTE any design reached in a setup's "
                   "unreachable cases, when it has no maximum-RTE case. "
                   "Targets no design reached have no point (see the case table).", f'Figure {fig_no}')

    # sweeps over a fixed design variable (batch case key fix)
    groups = sweep_groups(cases)
    if groups:
        fig_no = _sweep_section(doc, groups, fig_no)

    # case outcomes
    doc.h1('Cases')
    rows = []
    for c in cases:
        b = c['b']
        col = None if b is not None else (DIM if c['skipped'] else WARN)
        cell = (lambda t: (t, {'color': col}) if col else t)
        rows.append([cell(c['name']), cell(c['target']), cell(c['outcome']),
                     _f(b['RTE'] * 100, '.2f') if b else '-',
                     _f(b['capex_total'] / 1e6, ',.1f') if b else '-',
                     _f(b.get('capex0', np.nan) / 1e6, ',.1f') if b else '-',
                     os.path.basename(os.path.normpath(c['run'])) if c['run'] else '-'])
    doc.table(['case', 'target', 'outcome', 'net RTE %', 'lifetime capex $M', 'initial capex $M', 'run folder'],
              rows, widths=[1.55, 0.6, 1.55, 0.55, 0.65, 0.6, 1.6], size=7.5)
    doc.para("Net RTE: life average (clean and worn cells), incl. floor fans, heat rejection and heater leads. RTE-target "
             "and maximum-RTE optima are at detailed settings; the others at the optimizer's screening settings. Each "
             "case's run folder holds its full report.", size=8.5, color=DIM)

    if done:
        for c in done:                               # liner inner-face T at the target flux (~0.1 s each)
            c['liner_T_C'] = _liner_T_C(c)
        modes = {}
        for c in done:
            modes.setdefault(_mode(c), []).append(c)
        doc.h1('Optimal designs')
        for s, cs in modes.items():
            doc.h2(s)
            _side_by_side(doc, cs, _design_rows)
            if all(_fixed(c) for c in cs):           # a sweep: its plant figures are in the sweep section
                continue
            picks = _section_picks(cs)
            if len(picks) >= 2:
                fig_no = _plant_section_figure(doc, picks, fig_no, f"{s}: the lowest-RTE, elbow and highest-RTE "
                                               "designs (elbow: the design farthest below the straight line from the "
                                               "lowest- to the highest-RTE point of the capex vs RTE curve, both axes "
                                               "scaled to that line). " + PLANT_CAPTION)
        doc.para("Liner inner T at the target flux: the liner inner-face temperature at which the design's clean cells "
                 "absorb the cell flux target (for bandgap-optimized cells designed for the target flux, the design "
                 "emitter temperature).", size=8.5, color=DIM)
        doc.h1('Lifetime capex breakdown')
        items = list(dict.fromkeys(k for c in done for k, _ in _capex_rows(c)))

        def capex_rows(c):
            v = dict(_capex_rows(c))
            return ([(k, _f(v.get(k, 0.0) / 1e6, ',.1f')) for k in items]
                    + [('lifetime capex', _f(c['b']['capex_total'] / 1e6, ',.1f'))])
        for s, cs in modes.items():
            doc.h2(s)
            _side_by_side(doc, cs, capex_rows, label_w=1.9)
        doc.para("$M incl. soft costs. Cell replacements and bare cleanings: every one over the life, undiscounted.",
                 size=8.5, color=DIM)

    # setup and bounds
    from . import batch as B
    setups = {}
    for c in cases:                                  # a sweep's fixed values: one setup (its bounds show the first)
        s = c['setup'].replace(B.fix_text(_fixed(c)), '').strip()
        if c['opt'] and s not in setups:
            setups[s] = c['opt']
    if setups:
        doc.h1('Setup and search bounds')
        for s, opt in setups.items():
            doc.h2(s)
            doc.kv(_setup_rows(opt), w0=2.4)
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
