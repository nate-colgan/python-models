"""
Heater lead design comparison for one system design, written as a .docx report.

Cases (all optimized in full with heater_leads.optimize_with_skips for the design's own heater
current, roof insulation thickness t_top, block T_min / T_max and the run's cost weights):
  cold-zone material   zone sets, default graphite / tungsten / copper and graphite / tungsten /
                       stainless (zones an optimum leaves at the 5 cm minimum are tried removed)
  cooling              last zone passive (water-cooled terminal clamp at the top face only) or
                       water-cooled along its length
  idle disconnect      always connected, or the joint after `break_after` (default tungsten: the W-Cu
                       louver-band plug-in, contact 20 micro-ohm cm^2, <= 150 C)
                       opened while the heater is off (hold + discharge) and closed for charging
plus the reference lead the system model used before the lead model (graphite at the element's
cross-section straight through the insulation, passive).

    from thermal import lead_compare as LC
    res = LC.run_comparison('opt_runs/<run>', lead_inputs=LEAD_INPUTS, lead_table=LEAD_TABLE)
    LC.write_report(res)                       # -> docs/lead_comparison_<run>.docx (results: <run>/.pkl)
    LC.write_report(LC.load_results('opt_runs/<run>'))   # rewrite from the saved results (.pkl)

The cases run in a process pool (one per case). The lead contexts hold material property
functions (not picklable), so workers return the results only and the contexts are rebuilt here.
"""
import copy
import io
import json
import math
import os
import time

import numpy as np

from . import heater_leads as HL

C2K = 273.15
ZONE_SETS = {
    'copper': ['graphite', 'tungsten', 'copper'],
    'stainless': ['graphite', 'tungsten', 'stainless'],
}
PHASES = ('charging', 'hold', 'discharging')


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------
def load_run(run_dir, rank=0):
    """(base_cfg, opt, design row) of an optimizer run folder: the YAML and optimizer inputs saved
    with its report (report_inputs.json; else inputs.json + the model YAML) and its rank-th best
    feasible design."""
    from . import optimize as O
    from .build import load_config
    rows = sorted((r for r in O.load_log(run_dir) if r.get('feasible')), key=lambda r: r['lifetime_cost'])
    if not rows:
        raise ValueError(f"no feasible design in {run_dir}")
    p = os.path.join(run_dir, 'report_inputs.json')
    if os.path.exists(p):
        with open(p) as fh:
            ri = json.load(fh)
        cfg, opt = ri['base_yaml'], ri['opt']
    else:
        with open(os.path.join(run_dir, 'inputs.json')) as fh:
            inp = json.load(fh)
        cfg, opt = load_config(inp.get('base_yaml') or 'tinless_model_input.yaml'), inp['opt']
    return cfg, opt, rows[rank]


def case_key(zset, cooled, brk):
    return (zset, bool(cooled), brk)


def case_label(zset, cooled, brk, zone_sets=None):
    zs = (zone_sets or ZONE_SETS).get(zset) or []
    nxt = zs[zs.index(brk) + 1] if brk in zs[:-1] else None
    joint = f"{brk}/{nxt}" if nxt else f"{brk}"
    return (f"{zset}, {'water-cooled' if cooled else 'passive'}, "
            + (f"{joint} joint open when idle" if brk else 'always connected'))


def _context(cfg, opt, row, lead_inputs, lead_table, brk):
    tab = dict(lead_table or {}, idle_break_after=brk)
    return HL.design_lead_context(cfg, opt, row, lead_inputs, tab)[0]


def _case(args):
    """Process-pool worker: one case -> (key, best result, {zones: result} tried, minutes)."""
    import warnings
    warnings.simplefilter('ignore')
    cfg, opt, row, lead_inputs, lead_table, zsets, (zset, cooled, brk) = args
    t0 = time.perf_counter()
    ctx = _context(cfg, opt, row, lead_inputs, lead_table, brk)
    best, tried = HL.optimize_with_skips(ctx, cooled, zones=zsets[zset], verbose=False)
    return case_key(zset, cooled, brk), best, tried, (time.perf_counter() - t0) / 60


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def run_comparison(run_dir=None, cfg=None, opt=None, row=None, lead_inputs=None, lead_table=None,
                   zone_sets=None, cooling=(False, True), break_after='tungsten', workers=None, rank=0,
                   verbose=True):
    """All cases for one design (run_dir's rank-th best, or cfg / opt / row given directly).
    lead_inputs / lead_table: the notebook's LEAD_INPUTS / LEAD_TABLE (materials, costs, temperatures,
    d_bounds scaling); the table's own zones / cooling / disconnect are replaced per case.
    -> dict(cfg, opt, row, run_dir, cases {key: dict(res, tried, minutes)}, baseline, ...)"""
    from concurrent.futures import ProcessPoolExecutor
    if run_dir is not None and (cfg is None or opt is None or row is None):
        c0, o0, r0 = load_run(run_dir, rank)
        cfg, opt, row = cfg or c0, opt or o0, row or r0
    zsets = dict(zone_sets or ZONE_SETS)
    brks = [None] + ([break_after] if break_after else [])
    keys = [case_key(z, c, b) for b in brks for z in zsets for c in cooling]
    t0 = time.perf_counter()
    jobs = [(cfg, opt, row, lead_inputs, lead_table, zsets, k) for k in keys]
    n = workers or min(len(jobs), os.cpu_count() or 1)
    env = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    for k in env:
        os.environ[k] = '1'
    cases = {}
    try:
        with ProcessPoolExecutor(n) as ex:
            for key, best, tried, mins in ex.map(_case, jobs):
                cases[key] = dict(res=best, tried=tried, minutes=mins)
                if verbose:
                    print(f"  {case_label(*key):<60s} " + (f"${best['total']:>9,.0f} per lead" if best.get('ok')
                          else 'no solution') + f"  ({mins:.1f} min)", flush=True)
    finally:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    ctx0 = _context(cfg, opt, row, lead_inputs, lead_table, None)
    base = HL.evaluate(ctx0, HL.baseline_lead(ctx0))
    if verbose:
        print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")
    R = dict(cfg=cfg, opt=opt, row=row, run_dir=run_dir, lead_inputs=lead_inputs, lead_table=lead_table,
             zone_sets=zsets, cooling=list(cooling), break_after=break_after, cases=cases, baseline=base,
             minutes=(time.perf_counter() - t0) / 60)
    if run_dir:
        save_results(R)
    return R


def _results_path(run_dir):
    return os.path.join(run_dir, 'lead_comparison.pkl')


def save_results(R, path=None):
    """Pickle a run_comparison result (default <run_dir>/lead_comparison.pkl), so the report can be
    rewritten later without optimizing the leads again (load_results + write_report)."""
    import pickle
    path = path or _results_path(R['run_dir'])
    with open(path, 'wb') as fh:
        pickle.dump(R, fh)
    return path


def load_results(run_dir):
    """The saved run_comparison result of a run folder."""
    import pickle
    with open(_results_path(run_dir), 'rb') as fh:
        return pickle.load(fh)


def contexts(R):
    """Lead context per disconnect variant (rebuilt: contexts are not picklable)."""
    brks = {k[2] for k in R['cases']}
    return {b: _context(R['cfg'], R['opt'], R['row'], R['lead_inputs'], R['lead_table'], b) for b in brks}


# --------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------
def summary_rows(R, ctxs=None):
    """One dict per case (+ baseline), cheapest first."""
    ctxs = ctxs or contexts(R)
    N_h = R['row'].get('N_h') or R['row'].get('N_ps')
    out = []

    def one(label, key, ctx, r):
        d = dict(label=label, key=key, ok=bool(r.get('ok')), feasible=bool(r.get('feasible')), res=r, ctx=ctx)
        if r.get('ok'):
            lo = HL.losses(ctx, r)
            n = ctx['li']['n_leads']
            d.update(mats=' / '.join(m for m, ln in zip(r['lead']['mats'], r['lead']['lens']) if ln > 0),
                     total=r['total'], capex=r['capex'], energy=r['energy_cost'], per_heater=r['total'] * n,
                     plant=r['total'] * n * N_h, plant_capex=r['capex'] * n * N_h, losses=lo,
                     E_kWh=lo['E_cycle_kWh'], E_pct=lo['E_cycle_pct'], mass=sum(r['mass_kg']),
                     drop_pct=100 * ctx['I'] * r['charge']['R_lead'] / ctx['V'])
        return d
    for key, c in R['cases'].items():
        out.append(one(case_label(*key), key, ctxs[key[2]], c['res']))
    out.sort(key=lambda d: (not d['ok'], not d['feasible'], d.get('total', 1e18)))
    out.append(one('reference: graphite element through the insulation (old model)', None, ctxs[None], R['baseline']))
    return out


def factor_effects(R, rows):
    """Change in lifetime $ per lead when one choice flips, the other two held: mean and range over
    the pairs. -> list of (factor, from, to, mean, min, max, n)"""
    by = {d['key']: d for d in rows if d['key'] is not None and d['ok']}
    keys = list(by)
    out = []

    def pairs(i, a, b):
        dv = []
        for k in keys:
            if k[i] == a:
                k2 = tuple(b if j == i else v for j, v in enumerate(k))
                if k2 in by:
                    dv.append(by[k2]['total'] - by[k]['total'])
        return dv
    zs = list(R['zone_sets'])
    if len(zs) >= 2:
        for z in zs[1:]:
            dv = pairs(0, zs[0], z)
            if dv:
                out.append((f'cold zone', zs[0], z, np.mean(dv), min(dv), max(dv), len(dv)))
    if len(R['cooling']) == 2:
        dv = pairs(1, False, True)
        if dv:
            out.append(('last zone', 'passive', 'water-cooled', np.mean(dv), min(dv), max(dv), len(dv)))
    if R['break_after']:
        dv = pairs(2, None, R['break_after'])
        if dv:
            out.append(('idle disconnect', 'always connected', f"{R['break_after']} joint open when idle",
                        np.mean(dv), min(dv), max(dv), len(dv)))
    return out


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
_INK, _MUTED = '#222222', '#666666'
_CAPEX_COL = {'material': '#1f4e9e', 'joints': '#5b8bd0', 'cooling': '#9ecae1', 'heat_rejection': '#2a9d8f',
              'supply': '#8e5ba8'}
_ENERGY_COL = {'joule_net': '#d0782a', 'rejection_parasitic': '#8c8c8c'}
_PART_LABEL = {'material': 'material (capex)', 'joints': 'joints / disconnect (capex)',
               'cooling': 'water cooling: machining, pumping, leak risk (capex)',
               'heat_rejection': 'heat rejection (capex)', 'supply': 'heater supply (capex)',
               'joule_net': 'net Joule heat + storage drain (energy)',
               'rejection_parasitic': 'heat-rejection fans (energy)'}


def cost_segments(res):
    """Lifetime $ per lead by chart segment, summing to res['total']: the capex parts, the net energy
    of Joule heat and storage drain (the Joule heat that flows down into the block offsets part of the
    Joule heat bought), and the heat-rejection fans."""
    e = res['energy_parts']
    return dict(res['capex_parts'], joule_net=e['joule'] + e['storage_heat'],
                rejection_parasitic=e['rejection_parasitic'])


def fig_costs(rows):
    """Stacked horizontal bars: lifetime $ per lead by component, per case (cheapest at the top)."""
    import matplotlib.pyplot as plt
    rs = [d for d in rows if d['ok']]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rs) + 1.8))
    y = np.arange(len(rs))
    parts = list(_CAPEX_COL) + list(_ENERGY_COL)
    cols = dict(_CAPEX_COL, **_ENERGY_COL)
    pos, neg = np.zeros(len(rs)), np.zeros(len(rs))
    for p in parts:
        v = np.array([cost_segments(d['res']).get(p, 0.0) / 1e3 for d in rs])
        if not v.any():
            continue
        left = np.where(v >= 0, pos, neg)
        ax.barh(y, v, left=left, height=0.62, color=cols[p], edgecolor='white', lw=1.0, label=_PART_LABEL[p])
        pos += np.where(v >= 0, v, 0)
        neg += np.where(v < 0, v, 0)
    for i, d in enumerate(rs):
        ax.text(pos[i] + 0.01 * max(pos), i, f"${d['total'] / 1e3:,.1f}k", va='center', fontsize=8, color=_INK)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{d['label']}\n({d['mats']})" for d in rs], fontsize=7.5, color=_INK)
    ax.invert_yaxis()
    ax.axvline(0, color='#444444', lw=0.8)
    ax.set_xlabel('lifetime cost per lead [k$]', fontsize=8.5)
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlim(min(neg.min() * 1.1, 0), pos.max() * 1.18)
    ax.legend(frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.45, -0.12 - 0.3 / len(rs)), ncol=4)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def fig_losses(rows):
    """Energy lost per lead and cycle [kWh], by phase, per case."""
    import matplotlib.pyplot as plt
    rs = [d for d in rows if d['ok']]
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(rs) + 1.6))
    y = np.arange(len(rs))
    cols = {'charging': '#d0782a', 'hold': '#1f4e9e', 'discharging': '#5b8bd0'}
    left = np.zeros(len(rs))
    for ph in PHASES:
        v = np.array([d['losses']['rows'][ph]['E_kWh'] for d in rs])
        ax.barh(y, v, left=left, height=0.62, color=cols[ph], edgecolor='white', lw=1.0, label=ph)
        left += v
    for i, d in enumerate(rs):
        ax.text(left[i] + 0.01 * left.max(), i, f"{d['E_kWh']:,.0f} kWh ({d['E_pct']:.2f} %)", va='center',
                fontsize=8, color=_INK)
    ax.set_yticks(y)
    ax.set_yticklabels([d['label'] for d in rs], fontsize=7.5, color=_INK)
    ax.invert_yaxis()
    ax.set_xlabel("energy lost per lead and cycle [kWh]  (% = of the heater's charge energy)", fontsize=8.5)
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlim(0, left.max() * 1.3)
    ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.16 - 0.3 / len(rs)), ncol=3)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def _png(fig, dpi=150):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def _m(v):
    return f"${v / 1e6:,.2f}M" if abs(v) >= 1e6 else f"${v:,.0f}"


def write_report(R, path=None):
    """Write the comparison report (.docx). path default: docs/lead_comparison_<run folder>.docx."""
    import matplotlib
    from . import report as RP
    from . import optimize as O
    if 'ipykernel' not in __import__('sys').modules:
        matplotlib.use('Agg', force=False)
    path = path or RP.study_path('lead_comparison', R['run_dir'])
    ctxs = contexts(R)
    rows = summary_rows(R, ctxs)
    ctx0 = ctxs[None]
    row, d = R['row'], R['row']['design']
    N_h, N_ps = row.get('N_h') or row.get('N_ps'), row.get('N_ps')
    n_l = ctx0['li']['n_leads']
    opt = O.apply_scenario(O.merge(O.OPT_DEFAULTS, R['opt']))
    eco = opt['economics']
    ok = [r for r in rows if r['ok'] and r['key'] is not None]
    best = ok[0] if ok else None
    tab_k = (tuple((R['lead_table'] or {}).get('zones') or HL.TABLE_DEFAULTS['zones']),
             bool((R['lead_table'] or {}).get('cooled', HL.TABLE_DEFAULTS['cooled'])),
             (R['lead_table'] or {}).get('idle_break_after', HL.TABLE_DEFAULTS['idle_break_after']))
    used = next((r for r in ok if tuple(R['zone_sets'][r['key'][0]]) == tab_k[0] and r['key'][1] == tab_k[1]
                 and r['key'][2] == tab_k[2]), None)

    doc = RP._Doc()
    case = (R['run_dir'] or '').replace('\\', '/').rstrip('/').split('/')[-1]
    doc.title('Heater lead design comparison',
              f"{case}: {RP.scenario_label(opt) if hasattr(RP, 'scenario_label') else eco.get('cost_scenario')} "
              f"cost scenario, ${eco['elec_price']:g}/MWh. Generated {time.strftime('%Y-%m-%d %H:%M')}.")

    # -- summary
    doc.h1('1. Summary')
    if best:
        txt = [f"Cheapest lead: {best['label']} ({best['mats']}), {_m(best['total'])} lifetime per lead "
               f"(capex {_m(best['capex'])} + energy {_m(best['energy'])}), {_m(best['plant'])} for the plant's "
               f"{N_h} heaters x {n_l} leads."]
        ep, cp = best['res']['energy_parts'], best['res']['capex_parts']
        txt.append(f"Energy is {best['energy'] / best['total']:.0%} of it: Joule heat while charging "
                   f"{_m(ep['joule'])}, less {_m(-ep['storage_heat'])} for the part of it that flows down into the "
                   f"block (heat the heaters need not supply), plus {_m(ep['rejection_parasitic'])} of heat-rejection "
                   f"fans. Lead material is {_m(cp['material'])}. A lead is sized mainly against its own Joule "
                   f"heat, so the result scales with the electricity price.")
        if used and used is not best:
            txt.append(f"The configuration the system optimizer assumes (lead table: {used['label']}) costs "
                       f"{_m(used['total'])} per lead, {_m(used['total'] - best['total'])} more than the cheapest "
                       f"({_m((used['total'] - best['total']) * n_l * N_h)} for the plant).")
        elif used is best:
            txt.append("This is the configuration the system optimizer assumes (lead table).")
        ref = rows[-1]
        rd = ref['res']['lead']['d'][0] * 1e3
        if ref['ok']:
            txt.append(f"For reference, the old model's lead (graphite at the element cross-section, {rd:.0f} mm, "
                       f"straight through the insulation) would cost {_m(ref['total'])} per lead.")
        else:
            txt.append(f"For reference, the old model's lead (graphite at the element cross-section, {rd:.0f} mm, "
                       f"straight through the insulation) has no steady solution at {ctx0['I'] / 1e3:.2f} kA: "
                       f"{ref['res'].get('reason')}. The leads need their own sizing.")
        doc.bullets(txt)
        fx = factor_effects(R, rows)
        if fx:
            doc.para("Effect of each choice on the lifetime cost per lead, the other two held fixed (mean over the "
                     "matching pairs of cases, range in brackets; negative = cheaper):")
            doc.table(['choice', 'from', 'to', 'change per lead', 'range', 'change for the plant'],
                      [[f, a, b, f"{m:+,.0f} $", f"{lo:+,.0f} to {hi:+,.0f}", f"{m * n_l * N_h / 1e6:+,.2f} $M"]
                       for f, a, b, m, lo, hi, n in fx],
                      widths=[1.0, 1.15, 1.75, 1.0, 1.2, 1.0], size=8)

    # -- design and settings
    doc.h1('2. Design and settings')
    doc.kv([
        ('System design', f"best design of {R['run_dir']}: {N_ps} sticks + {N_h} heaters ({row.get('layout')}), "
                          f"block {row['T_min_C']:.0f}-{d['T_max_C']:.0f} C, height {d['H_block']:.2f} m"),
        ('Heater', f"{ctx0['P'] / 1e3:,.1f} kW at {ctx0['V']:g} V DC -> {ctx0['I'] / 1e3:,.2f} kA; "
                   f"max surface temperature {ctx0['charge']['T_hot'] - C2K:.0f} C"),
        ('Lead length', f"{ctx0['L']:.2f} m (roof insulation t_top), {n_l} leads per heater"),
        ('Hot end', f"charge {ctx0['charge']['hours']:.0f} h/cycle at {ctx0['charge']['T_hot'] - C2K:.0f} C "
                    f"(heater max); idle {ctx0['idle']['hours']:.0f} h/cycle at {ctx0['idle']['T_hot'] - C2K:.0f} C "
                    f"(block mean), of which {ctx0['discharge_hr']:.0f} h discharging"),
        ('Insulation', f"Thermax {ctx0['charge']['T_ins_hot'] - C2K:.0f} C at the bottom face (block T_max) to "
                       f"{ctx0['li']['T_ins_cold'] - C2K:.0f} C at the top; bore gap {ctx0['li']['gap'] * 1e3:.0f} mm "
                       f"argon; undisturbed at r_far {ctx0['li']['r_far']} m"),
        ('Cold end', f"passive: terminal clamp water-cooled at {ctx0['li']['T_term'] - C2K:.0f} C at the top face; "
                     f"water-cooled: last zone held at {ctx0['li']['T_cool'] - C2K:.0f} C along its length, costed at "
                     f"${float(ctx0['li'].get('cooling_cost_per_heater') or 0):,.0f} per heater "
                     f"(${HL.cooling_cost(ctx0, dict(cooled=True, lens=[1.0])):,.0f} per lead, x soft costs) for "
                     f"machining, pumping and leak risk (placeholder)"),
        ('Idle disconnect', f"joint on the cold side of the {R['break_after']} zone opened while the heater is off "
                            f"({ctx0['li']['break_gap'] * 1e3:.0f} mm gap: radiation + argon conduction), closed "
                            f"for charging; mechanism ${ctx0['li']['break_cost']:,.0f} per lead (placeholder)"
         if R['break_after'] else 'not compared'),
        ('Joints', "the thinner bar inserted into the other over "
                   + ', '.join(f"{k}: {v.get('depth_D', 1.5):g} D, {v.get('r_fixed', 0):g} micro-ohm cm2 fixed / "
                               f"{v.get('r_actuated', 0):g} actuated" for k, v in (ctx0['li'].get('contacts') or {}).items())
                   + f"; actuated joint <= {float(ctx0['li'].get('break_T_max') or 0) - C2K:.0f} C (closed: at the joint; "
                     f"open: socket face); minimum diameters: "
                   + (', '.join(f"{m} {ctx0['mats'][m]['d_min'] * 1e3:.0f} mm" for m in ctx0['mats']
                                if ctx0['mats'][m].get('d_min')) or 'none')),
        ('Cost weights', f"${ctx0['elec_price']:g}/MWh, {ctx0['cycles_life']:,.0f} cycles over the life, "
                         f"eta_in {ctx0['eta_in']:g}, soft costs x{1 + ctx0['soft']:g}, heat rejection "
                         f"${ctx0['hr_per_kWth']:g}/kW_th + {ctx0['rej_kWe_per_kWth']:g} kW_e/kW_th, heater "
                         f"supply ${ctx0['elec_per_kW']:g}/kW"),
    ])
    mats = sorted({m for z in R['zone_sets'].values() for m in z}, key=list(HL.MATERIALS).index)
    doc.table(['material', '$/m3', '$/kg', 'T_max [C]', 'emissivity', 'coolable'],
              [[m, f"{ctx0['mats'][m]['cost_per_m3']:,.0f}", f"{ctx0['mats'][m]['cost_per_m3'] / ctx0['mats'][m]['density']:,.1f}",
                f"{ctx0['mats'][m]['T_max'] - C2K:.0f}", f"{ctx0['mats'][m]['emissivity']:g}",
                'yes' if ctx0['mats'][m].get('coolable') else 'no'] for m in mats],
              widths=[1.3, 1.1, 0.9, 1.0, 1.0, 0.9], size=8.5)

    # -- results table
    doc.h1('3. Results by case')
    doc.para("Each case is optimized in full (bar diameters and zone lengths by differential evolution, then a "
             "Nelder-Mead polish). Zones an optimum leaves at the 5 cm minimum are then tried removed, and the "
             "cheapest feasible zone set is kept: the 'materials' column is what survived. Lifetime cost = capex x "
             "(1 + soft costs) + the value of the energy lost over the life. Per cycle = energy lost by one lead "
             "(Joule heat + heat conducted out of the storage) as kWh and as % of the heater's charge energy.")
    body = []
    for r in rows:
        if not r['ok']:
            body.append([r['label'], ' / '.join(r['res']['lead']['mats']), 'no solution',
                         (str(r['res'].get('reason') or ''), {'italic': True}), '', '', '', '', ''])
            continue
        fmt = {'bold': True} if r is best else {}
        body.append([(r['label'], fmt), r['mats'], (f"{r['total']:,.0f}", fmt), f"{r['capex']:,.0f}",
                     f"{r['energy']:,.0f}", f"{r['plant'] / 1e6:,.2f}", f"{r['E_kWh']:,.0f} ({r['E_pct']:.2f} %)",
                     f"{r['mass']:,.0f}", f"{r['drop_pct']:.1f} %" + ('' if r['feasible'] else '  T limit!')])
    doc.table(['case', 'materials (hot -> cold)', 'lifetime $ / lead', 'capex $', 'energy $', 'plant $M',
               'lost / cycle, kWh', 'mass kg', 'V drop'], body,
              widths=[1.9, 1.25, 0.7, 0.6, 0.6, 0.55, 0.85, 0.5, 0.55], size=7.5)
    doc.figure(_png(fig_costs(rows)), 'Lifetime cost per lead by component, cheapest case at the top; each bar '
               'ends at the lifetime cost. Capex components include the soft-cost factor; energy is valued at the '
               'run\'s electricity price over the plant life. Net Joule heat = Joule heat bought while charging less '
               'the part of it that flows down into the block (the heaters need not supply it), plus the heat drawn '
               'from the storage while the heater is off.', 'Figure 1')
    doc.figure(_png(fig_losses(rows)), 'Energy lost per lead and cycle by phase. Charging = Joule heat + net heat '
               'conducted out of the storage (can be negative: Joule heat flowing into the block); hold and '
               'discharging = heat conducted out with no current (the disconnect cuts this).', 'Figure 2')

    # losses by phase table
    doc.h2('Losses by phase, % of heater power')
    lb = []
    for r in rows:
        if r['ok']:
            rr = r['losses']['rows']
            c = rr['charging']
            lb.append([r['label'], f"{c['joule_pct']:.2f}", f"{c['conduction_pct']:+.2f}", f"{c['lost_pct']:.2f}",
                       f"{rr['hold']['lost_pct']:.2f}", f"{rr['discharging']['lost_pct']:.2f}",
                       f"{r['res']['P_rej_peak'] / 1e3:.1f}"])
    doc.table(['case', 'charging: Joule', 'conduction', 'total', 'hold', 'discharging', 'peak rejected kW'], lb,
              widths=[2.6, 0.8, 0.8, 0.6, 0.6, 0.8, 0.9], size=7.5)

    # per heater: one / both leads disconnected
    if R['break_after'] and n_l == 2:
        doc.h2('Per heater: both leads connected, one or both disconnected when idle')
        doc.para("A heater's two leads are independent, so a heater with one lead disconnected is the sum of one "
                 "connected and one disconnected lead (e.g. only one side needs a mechanism).")
        ph = []
        for z in R['zone_sets']:
            for c in R['cooling']:
                kc, ko = case_key(z, c, None), case_key(z, c, R['break_after'])
                if kc not in R['cases'] or ko not in R['cases']:
                    continue
                rc, ro = R['cases'][kc]['res'], R['cases'][ko]['res']
                if not (rc.get('ok') and ro.get('ok')):
                    continue
                lc, lo_ = HL.losses(ctxs[None], rc), HL.losses(ctxs[R['break_after']], ro)
                for lab, pair in (('both connected', (rc, rc), ), ('one disconnected', (rc, ro)),
                                  ('both disconnected', (ro, ro))):
                    ls = [lc if p is rc else lo_ for p in pair]
                    ph.append([f"{z}, {'water-cooled' if c else 'passive'}", lab,
                               f"{sum(p['total'] for p in pair):,.0f}", f"{sum(p['capex'] for p in pair):,.0f}",
                               f"{sum(p['energy_cost'] for p in pair):,.0f}",
                               f"{sum(p['total'] for p in pair) * N_h / 1e6:,.2f}",
                               f"{sum(l['E_cycle_kWh'] for l in ls):,.0f}"])
        doc.table(['lead type', 'leads', 'lifetime $ / heater', 'capex $', 'energy $', 'plant $M', 'lost kWh/cycle'],
                  ph, widths=[1.7, 1.3, 1.0, 0.8, 0.8, 0.7, 0.9], size=8)

    # zone sets tried
    doc.h2('Zone sets tried')
    zt = []
    for key, c in R['cases'].items():
        for z, r in sorted(c['tried'].items(), key=lambda kv: kv[1].get('objective', 1e18)):
            zt.append([case_label(*key), ' / '.join(z),
                       f"{r['total']:,.0f}" if r.get('ok') else 'no solution',
                       ('best' if r is c['res'] else '') + ('' if r.get('feasible') else ' (T limit exceeded)'),
                       ', '.join(r.get('at_min') or [])])
    doc.table(['case', 'zones', 'lifetime $ / lead', '', 'zones at the 5 cm minimum'], zt,
              widths=[2.6, 1.7, 0.9, 0.9, 1.2], size=7.5)

    # -- per case detail
    doc.h1('4. Lead designs')
    for i, r in enumerate(rows, 1):
        if not r['ok']:
            continue
        doc.h2(f"4.{i} {r['label']}")
        for ln in HL.describe(r['ctx'], r['res'], r['mats']).splitlines():
            p = doc.d.add_paragraph()
            p.paragraph_format.space_after = doc.Pt(0)
            run = p.add_run(ln)
            run.font.name, run.font.size = 'Consolas', doc.Pt(6.3)
        doc.figure(_png(HL.plot_lead_section(r['ctx'], r['res'])),
                   'Left: one lead to scale in its bore through the roof insulation. Middle: temperature while '
                   'charging and idle, the undisturbed insulation and each zone\'s limit. Right: Joule heating and '
                   'heat exchanged with the insulation per metre.', f"Figure 4.{i}")

    # -- method
    doc.h1('5. Method and caveats')
    doc.bullets([
        "Model: thermal/heater_leads.py, the same 1-D steady lead model as the system optimizer's lead table: "
        "temperature-dependent k and electrical resistivity per zone, exchange with the insulation by argon "
        "conduction and radiation across the bore gap in series with radial conduction through the Thermax, "
        "two states per cycle (charging at rated current, idle with no current).",
        "Every zone at least 5 cm long, joints no hotter than the colder material's limit, each zone below its "
        "T_max (penalty $1000/K beyond 1 K over).",
        "Placeholders: material $/m3 and service limits (stainless 800 C in argon), joint cost "
        f"${ctx0['li']['joint_cost']:,.0f}, water cooling ${float(ctx0['li'].get('cooling_cost_per_heater') or 0):,.0f} "
        f"per heater, disconnect mechanism ${ctx0['li']['break_cost']:,.0f} per lead. The "
        "disconnect results are an upper bound on its value: the mechanism's cost and reliability are not "
        "modelled. While open, the withdrawn pin on the hot side heats up (its temperature is listed with each "
        "lead design) and meets the louver band hot when the joint closes again; that transient is not modelled.",
        "The heater current, lead length and temperatures are this design's; the system design itself is not "
        "re-optimized for a different lead type (the lead cost is a small part of the plant cost).",
        f"Run time {R['minutes']:.0f} min ({len(R['cases'])} cases in parallel).",
    ])
    doc.save(path)
    return path
