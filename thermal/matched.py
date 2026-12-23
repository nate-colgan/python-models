"""
Matched case: a plant built from another run's optimum instead of optimized for its own rating and costs.

Typical use: a Pilot-scale plant (Pilot rating, Pilot cost and performance assumptions) built as a slice of
the NOAK optimum, to see how much worse it is than the best Pilot plant (the Pilot optimization). Run it as
a batch case (thermal/batch.py, notebook cell [opt_matched]):
    dict(scenario='Pilot', price=250, P_rated_MW=1, match='opt_runs/<NOAK run>', free_vars=FREE_VARS,
         compare='opt_runs/<Pilot run>')

Pinned to the source optimum (its best feasible design, first re-evaluated with the current code and the
source run's own inputs, so the pinned values are consistent with today's model):
  - design variables: liner side, stick side, stick length, block height, flux target, shade thickness,
    block T_max (any named in free_vars are searched instead);
  - sizing outputs: T_min and the block volume factor, so the stick cell's outer radius, the graphite per
    stick, the heater cavity and so the stick-heater spacing are the source's;
  - heater: power and cavity size (so the stick-heater spacing); heater_voltage 'source' (default): also the
    source's supply voltage (NOAK 100 V), so the same element; 'case': the case's own supply voltage (its cost
    scenario's, Pilot 60 V) with the element re-sized for the same power;
  - layout pattern (and with it the cavity rotation);
  - duration and charge-time targets and the geometry rules (H_max, lower zone, gaps).
Set by the case: the plant rating (the stick count follows from it: the smallest feasible count of the
pattern), the cost scenario (costs, cell efficiency, inverter efficiency, parasitics), the electricity price
and the free_vars (default the insulation: side, top, bottom stack), which the optimizer searches.
The heater keeps its power, so the charge time is an output (perimeter heaters of a small plant hold less
graphite each and charge faster); the cycle-time constraint still applies.
"""
import json
import os

import numpy as np

FREE_VARS = ('t_side', 't_top', 'L_bot')      # searched in a matched case by default (insulation)
HEATER_VOLTAGE = 'source'                     # 'source': the source's supply voltage (same element) | 'case'
GEOMETRY_KEYS = ('H_max', 'min_lower_zone', 'ps_liner_gap', 'heater_min_gap', 'heater_arc_V_per_in', 'heater_gap_mech',
                 'T_cap_C')
LABEL = 'matched'


def load_run(run):
    """-> (opt of the run (inputs.json), its log rows, its best feasible row)"""
    from . import optimize as O
    path = os.path.join(run, 'inputs.json')
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: the source run must be finished (inputs.json written)")
    with open(path) as fh:
        opt = json.load(fh)['opt']
    rows = O.load_log(run)
    ok = [r for r in rows if r.get('feasible')]
    if not ok:
        raise ValueError(f"{run}: no feasible design")
    return opt, rows, min(ok, key=O.obj_rank)


def reference(run, base_cfg):
    """The source run's optimum re-evaluated with the current code: its own inputs (costs, rating, scenario,
    fidelity), its own layout pattern and lead table, today's physics YAML (base_cfg).
    -> dict(run, opt, row (as logged), ref (re-evaluated record))"""
    from . import optimize as O
    opt, _, row = load_run(run)
    pat = row.get('layout') or O.layout_patterns(opt)[0]
    over = {'layout': {'pattern': pat}}
    lt = (opt.get('leads') or {}).get('table')
    if lt and not os.path.exists(lt):
        over['leads'] = {'table': None}             # lead table missing: the sizing does not need it
    opt = O.merge(opt, over)
    d = dict(row['design'], T_min_guess_C=row['T_min_C'], volume_factor_guess=row.get('volume_factor', 1.0))
    d.pop('layout', None)
    ref = O.evaluate_design(d, base_cfg, opt)
    if ref.get('T_min_C') is None or not (ref.get('heater') or {}).get('P_heater'):
        raise ValueError(f"re-evaluation of {run}'s optimum gave no sizing / heater "
                         f"(violations {ref.get('violations')}, heater {(ref.get('heater') or {}).get('reason')})")
    ref['design'] = {k: v for k, v in ref['design'].items() if k not in ('T_min_guess_C', 'volume_factor_guess')}
    return dict(run=run, opt=opt, row=row, ref=ref)


def matched_inputs(inputs, ref, base_cfg, free_vars=FREE_VARS, heater_voltage=HEATER_VOLTAGE):
    """Optimizer inputs of a matched case: `inputs` (the case's: rating, cost scenario, price, the inputs
    cell) with the source optimum's design pinned (lower bound = upper bound) except free_vars, its sizing,
    heater power and cavity, layout pattern, targets and geometry rules. heater_voltage 'source': the source's
    supply voltage (heater.voltage_override), so the same element; 'case': the case's own (its cost
    scenario's), the element re-sized for the pinned power. -> inputs dict (for O.build_opt)"""
    from . import optimize as O
    src, r = ref['opt'], ref['ref']
    d = r['design']
    x_src = dict(zip([v[0] for v in O.design_vars(src)], O.encode(d, src)))
    free = set(free_vars or ())
    bad = free - set(O.VAR_NAMES) - {'heater_V'}
    if bad:
        raise ValueError(f"free_vars: unknown {sorted(bad)} (design variables: {O.VAR_NAMES})")
    V_src = float(d.get('heater_V') or O.supply_voltage(base_cfg, src))     # the source design's own voltage
    hv = str(heater_voltage or HEATER_VOLTAGE).lower()
    if hv not in ('source', 'case'):
        raise ValueError(f"heater_voltage must be 'source' or 'case', not {heater_voltage!r}")
    V = V_src if hv == 'source' else O.supply_voltage(base_cfg, O.build_opt(inputs))
    o_new = O.build_opt(inputs)
    x_new = dict(zip([v[0] for v in O.design_vars(o_new)], O.encode(d, o_new)))   # optional variables the source lacks
    dv = []
    for name, lo, hi, integer, desc in O.design_vars(o_new):
        if name in free:
            dv.append((name, lo, hi, integer, desc))
        elif name == 'heater_V':                 # pinned at the chosen supply voltage (heater_voltage)
            dv.append((name, float(V), float(V), integer, desc + f' [pinned: {hv} voltage]'))
        else:
            xv = x_src.get(name, x_new[name])
            v = float(np.round(xv)) if integer else float(xv)
            dv.append((name, v, v, integer, desc + ' [pinned: source optimum]'))
    over = {
        'heater': {'voltage_override': V_src if hv == 'source' and 'heater_V' not in free else None},
        'duration_hr': src['duration_hr'], 'charge_hr': src['charge_hr'],
        'layout': {'pattern': r.get('layout') or O.layout_patterns(src)[0]},
        'geometry': {k: src['geometry'][k] for k in GEOMETRY_KEYS if k in src['geometry']},
        'design_vars': dv,
        'pinned': {
            'label': LABEL, 'source_run': ref['run'],
            'source_scenario': O.scenario_name(src), 'source_P_rated': src['P_rated'],
            'sizing': {'T_min_C': float(r['T_min_C']), 'volume_factor': float(r['volume_factor'])},
            'heater': {'P_heater': float(r['heater']['P_heater']), 'r_cav': float(r['heater']['r_cav']),
                       'voltage': V, 'voltage_from': hv, 'source_voltage': V_src, 'source_area_ratio': float(r['heater_area_ratio'])},
            'free_vars': sorted(free),
        },
    }
    out = O.merge(inputs, over)
    # the pinned design decodes back to the source's
    opt = O.build_opt(out)
    dd = O.decode([v[1] for v in O.design_vars(opt)], opt)
    dep = {'liner_side': {'liner_side'}, 'ps_side': {'ps_frac', 'liner_side'}, 'L': {'L'}, 'H_block': {'H_frac', 'L'},
           'avg_flux': {'avg_flux'}, 'shade_thickness': {'shade_8th'}, 'T_max_C': {'T_max_C'}}
    for k, vs in dep.items():
        if not (vs & free) and abs(dd[k] - d[k]) > 1e-6 * max(1.0, abs(d[k])):
            raise ValueError(f"pinned design does not reproduce the source's {k}: {dd[k]} vs {d[k]}")
    return out


def compare_row(run):
    """Best feasible row of a comparison run (e.g. the Pilot optimization), with its rating, cost scenario and
    electricity price added (_P_rated, _scenario, _elec_price), or None."""
    from . import optimize as O
    if not run:
        return None
    try:
        opt, _, row = load_run(run)
    except (OSError, ValueError) as e:
        print(f"comparison run {run}: {e}")
        return None
    return dict(row, _P_rated=opt.get('P_rated'), _scenario=O.scenario_name(opt),
                _elec_price=(opt.get('economics') or {}).get('elec_price'))
