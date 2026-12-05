"""
Batch summary report (Word): one document per batch of optimizer cases (thermal/batch.py).

    path = write_batch_report('opt_runs/batch_<time>.log')     # -> opt_runs/batch_<time>_summary.docx

Reads the batch log (the cases in order, their run folders, skipped and unreachable cases) and every run
folder's optimum (thermal/rte_curve.load_optimum: optimum.json at detailed settings for RTE-target and
maximum-RTE cases, else the best logged design). Sections:
  - overview: outcomes, the capex range and the cost of each step in RTE, the highest RTE reached
  - capex vs RTE plot (thermal/rte_curve.plot; RTE-target and maximum-RTE cases, one line per setup)
  - case outcomes table
  - the optimal designs' key parameters side by side (results, plant, design variables at a bound)
  - lifetime capex breakdown side by side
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
    cpy = float((opt.get('economics') or {}).get('cycles_per_year') or 0.0)
    cyc = 8760.0 / cpy if cpy else 0.0
    hs = b.get('heater') or {}
    rows = [
        (None, 'Results'),
        ('Net RTE, life average [%]', _f(b['RTE'] * 100, '.2f')),
        ('Result', c['outcome']),
    ] + ([('Highest RTE found [%] (its lifetime capex)',
           f"{_f(b['max_rte_found'] * 100, '.2f')} ({_f(b.get('max_rte_capex', np.nan) / 1e6, ',.1f')} $M)")]
         if b.get('max_rte_found') is not None else []) + [
        ('Lifetime capex [$M]', _f(b['capex_total'] / 1e6, ',.1f')),
        ('Initial capex [$M]', _f(b.get('capex0', np.nan) / 1e6, ',.1f')),
        ('Lifetime capex per kW rated [$/kW]', _f(b['capex_total'] / (P / 1e3), ',.0f') if P else '-'),
        ('Lifetime capex per kWh stored [$/kWh]', _f(b['capex_total'] / (P * dur / 1e3), ',.0f') if P and dur else '-'),
        ('Cell replacements / bare cleanings', f"{b.get('n_rep', '-')} / {b.get('n_clean', '-')}"),
        ('Energy lost over the life [GWh]', _f(b.get('E_lost_life_MWh', np.nan) / 1e3, ',.0f')),
        (None, 'Operation'),
        ('Cycle [h] (cycles per year)', f"{_f(cyc, 'g')} ({_f(8760.0 / cyc if cyc else np.nan, '.1f')})"),
        ('Charge / hold / discharge, set [h]',
         f"{_f(opt.get('charge_hr'), 'g')} / {_f(max(cyc - float(opt.get('charge_hr') or 0) - dur, 0.0), 'g')} / {_f(dur, 'g')}"),
        ('Charge / hold / discharge to cutoff, optimum [h]',
         f"{_f(b.get('t_charge_hr'), '.1f')} / {_f(b.get('t_hold_hr'), '.1f')} / {_f(b.get('t_discharge_hr'), '.1f')}"),
        (None, 'Plant'),
        ('Layout', str(b.get('layout') or d.get('layout') or '-')),
        ('Powersticks / heaters', f"{b.get('N_ps', '-')} / {b.get('N_h', '-')}"),
        ('Powerstick [mm square x m long]', f"{_f(d['ps_side'] * 1e3, '.0f')} x {_f(d['L'], '.2f')}"),
        ('Stick cavity (liner) [mm square]', _f(d['liner_side'] * 1e3, '.0f')),
        ('Cell flux target [W/cm2]', _f(d['avg_flux'], '.2f')),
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
    rows += [(None, 'Search'),
             ('Design variables at a bound', _at_bounds(b, opt)),
             ('Settings of these numbers', 'detailed' if b.get('fidelity') == 'detailed' else 'screening')]
    return rows


def _capex_rows(c):
    b, opt = c['b'], c['opt']
    soft = 1 + float(opt['economics'].get('soft_cost_frac', 0.0))
    out = [(SHORT.get(k, k.split(' (')[0]), v * soft) for k, v in (b.get('capex_lines') or {}).items()]
    out += [('cell replacements', b.get('n_rep', 0) * b.get('rep_cost', 0.0)),
            ('bare cleanings', b.get('n_clean', 0) * b.get('clean_cost', 0.0))]
    return out


def _side_by_side(doc, cases, rows_of, label_w=2.1, max_cols=6, size=7.5):
    """Tables with one column per case (chunks of max_cols): rows_of(case) -> [(label, text)]."""
    multi = len({c['setup'] for c in cases}) > 1
    for k in range(0, len(cases), max_cols):
        part = cases[k:k + max_cols]
        cols = [rows_of(c) for c in part]
        head = ['']
        for c in part:
            head.append(f"{c['setup']}: {c['target']}" if multi else c['target'])
        rows = []
        for i, (lab, _) in enumerate(cols[0]):
            if lab is None:
                rows.append([(cols[0][i][1], {'bold': True})] + [''] * len(part))
            else:
                rows.append([lab] + [col[i][1] for col in cols])
        w = (doc.width - label_w) / len(part)
        doc.table(head, rows, widths=[label_w] + [w] * len(part), size=size)


def _overview(cases, meta, log):
    from . import optimize as O
    done = [c for c in cases if c['b'] is not None]
    nf = [c for c in cases if c['b'] is None and c['run'] and not c['skipped']]
    sk = [c for c in cases if c['skipped']]
    out = [f"{len(cases)} cases: {len(done)} with an optimum, {len(nf)} with no feasible design, {len(sk)} skipped"
           + (f"; batch run time {meta['hours']:.1f} h." if meta.get('hours') is not None else '.')]
    for s in dict.fromkeys(c['setup'] for c in cases):
        pts = sorted([c for c in done if c['setup'] == s and O.capex_modes(c['opt'])], key=lambda c: c['b']['RTE'])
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
    tab = RC.collect([c['run'] for c in done], names=names)
    if tab:
        doc.h1('Lifetime capex vs round-trip efficiency')
        fig = RC.plot(tab, y='capex_total', fronts=RC.fronts([c['run'] for c in cases
                                                              if c['run'] and os.path.isdir(c['run'])], names=names))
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
                   "Targets no design reached have no point (see the case table).", 'Figure 1')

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
        doc.h1('Optimal designs')
        _side_by_side(doc, done, _design_rows)
        doc.para("Design variables at a bound: the optimum sits within 3% of the variable's search range from that "
                 "bound, so a wider range might move it (ps_frac: the powerstick's share of the room inside the liner; "
                 "H_frac: the block height between L and the maximum).", size=8.5, color=DIM)
        doc.h1('Lifetime capex breakdown')
        items = list(dict.fromkeys(k for c in done for k, _ in _capex_rows(c)))

        def capex_rows(c):
            v = dict(_capex_rows(c))
            return ([(k, _f(v.get(k, 0.0) / 1e6, ',.1f')) for k in items]
                    + [('lifetime capex', _f(c['b']['capex_total'] / 1e6, ',.1f'))])
        _side_by_side(doc, done, capex_rows, label_w=1.9)
        doc.para("$M incl. soft costs. Cell replacements and bare cleanings: every one over the life, undiscounted.",
                 size=8.5, color=DIM)

    # setup and bounds
    setups = {}
    for c in cases:
        if c['opt'] and c['setup'] not in setups:
            setups[c['setup']] = c['opt']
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
