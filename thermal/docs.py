"""Model documentation generator: a Word document describing every part of the tinless
system model (inputs, geometry, component physics, material properties, transient
simulation, plant / cycle accounting and the optimizer), with live tables of the current
inputs and code constants, flowcharts, property plots and example charge / discharge runs.

    from thermal.docs import build_docs
    build_docs('docs/tinless_model_documentation.docx', base_cfg, opt, example_dir='opt_runs/<run>')

Prose lives in the section functions below (thermal/docs_sections.py holds the component
physics); numbers in tables are read from the code / input file when the document is built.
"""
import datetime as _dt
import os

import numpy as np

from .docs_base import Doc, flowchart, yaml_with_comments, _fmt, DIM
from .report import DESC as OPT_DESC, _flatten, _git, VAR_PHYS


def _ref_code(fname, pattern, nth=1):
    """'file.py:N' of the nth line of thermal/fname containing pattern (docs_secA.ref)."""
    from .docs_secA import ref
    return ref(fname, pattern, nth)

C2K = 273.15
INCH = 0.0254


# --------------------------------------------------------------------------
# Example design (best of an optimizer run, detailed settings)
# --------------------------------------------------------------------------
def run_example(base_cfg, opt, log_dir, verbose=False):
    """Best feasible design of the run in log_dir, re-run as a full cycle at the optimizer's
    DETAILED fidelity, sized the same way. -> (row, cycle result)"""
    from . import optimize as O
    from .cycle import run_cycle
    rows = O.load_log(log_dir)
    ok = [r for r in rows if r.get('feasible')]
    if not ok:
        raise ValueError(f"no feasible design in {log_dir}")
    top = min(ok, key=O.obj_rank)
    o = O.merge(opt, {'fidelity': O.DETAILED})
    d = dict(top['design'], T_min_guess_C=top['T_min_C'])
    cfg = O.design_cfg(base_cfg, d, o)
    sz = o['sizing']
    cy = run_cycle(cfg, opt=o, cycle_hr=8760.0 / o['economics']['cycles_per_year'], charge_hr=o['charge_hr'],
                   resize_block=True, size_heater_cavity=True, verbose=verbose,
                   resize_kw=dict(tol_T=sz['tol_T'], tol_t=sz['tol_t'], max_iter=sz['max_iter'],
                                  T_min_floor=o['geometry']['T_min_floor_C'] + C2K),
                   lead_w=d.get('lead_w'))
    return top, cy


def doc_config(base_cfg, opt, top=None, model_yaml='tinless_model_input.yaml'):
    """Full model config for the document's base case (sections 2-7) -> (cfg, description).
    A model input file with a design is used as it is. The optimizer input file is slim (only the physics the optimizer
    uses, no design), so then the model input file fills in the rest, with the optimizer input file's values winning, and
    the design is the example design (top) when there is one, else the model input file's. The base case always uses
    the fitted cell efficiency, whatever cell model the input file picks: section 4.5 covers every cell option."""
    import copy
    from . import optimize as O
    from .build import load_config
    if O.design_from_cfg(base_cfg) is not None:
        cfg = copy.deepcopy(base_cfg)
        pp = cfg['powerstick']
        pp['cell_case'] = pp['cell_efficiency'] = pp['cell_design_T'] = None
        return cfg, 'the design in the input file'
    if not os.path.exists(model_yaml):
        raise ValueError(f"the input file holds no design and {model_yaml} is missing: pass a model input file config")
    full = O.merge(load_config(model_yaml), base_cfg)
    if top is not None:
        d = dict(top['design'])
        if top.get('T_min_C') is not None:
            d['T_min_guess_C'] = top['T_min_C']
        cfg = O.design_cfg(full, d, O.merge(opt, {'fidelity': O.DETAILED}))
        src = ("the example design of section 8, with the optimizer input file's physics and the model input file "
               f"({model_yaml}) for the keys the optimizer input file doesn't have")
    else:
        cfg = full
        src = (f"the design in {model_yaml}, with the optimizer input file's physics where the two differ (the "
               "optimizer input file holds no design)")
    pp = cfg['powerstick']
    pp['cell_case'] = pp['cell_efficiency'] = pp['cell_design_T'] = None
    return cfg, src


def latest_run(root='opt_runs'):
    """Most recent run folder under root that has a feasible design."""
    from . import optimize as O
    if not os.path.isdir(root):
        return None
    for d in sorted(os.listdir(root), reverse=True):
        p = os.path.join(root, d)
        if os.path.isdir(p) and any(r.get('feasible') for r in O.load_log(p)):
            return p
    return None


# --------------------------------------------------------------------------
# Shared tables
# --------------------------------------------------------------------------
def yaml_table(doc, yaml_path, prefix=None, exclude=(), size=8):
    from .report import SET_BY_OPTIMIZER
    rows = []
    for k, v, c in yaml_with_comments(yaml_path):
        if prefix and not (k == prefix or k.startswith(prefix + '.')):
            continue
        if any(k == e or k.startswith(e + '.') for e in exclude):
            continue
        if v == '' and not c:
            continue
        note = 'replaced per design by the optimizer' if k in SET_BY_OPTIMIZER else ''
        rows.append([k, v, c, (note, {'color': DIM, 'italic': True}) if note else ''])
    doc.table(['input-file key', 'value', 'meaning (input-file comment)', ''], rows, widths=[1.9, 0.9, 3.3, 1.0], size=size)


def opt_inputs_table(doc, opt, groups=None, size=8):
    flat = _flatten({k: v for k, v in opt.items() if not k.startswith('_') and k != 'design_vars'})
    rows = []
    for k, v in flat.items():
        g = k.split('.')[0] if '.' in k else 'plant'
        if groups and g not in groups:
            continue
        unit, sc, desc = OPT_DESC.get(k, ('', 1, ''))
        vv = v * sc if isinstance(v, (int, float)) and not isinstance(v, bool) and sc != 1 else v
        est = 'placeholder' in desc.lower()
        rows.append([k, _fmt(vv), unit, (desc.replace(' (placeholder)', '') + (' [estimate]' if est else ''),
                                         {'color': 'B5520A'} if est else {})])
    doc.table(['input', 'value', 'unit', 'description'], rows, widths=[2.4, 0.8, 0.7, 3.2], size=size)


# --------------------------------------------------------------------------
# Optimizer
# --------------------------------------------------------------------------
def sec_optimizer(doc, opt):
    from . import optimize as O
    ob = opt.get('objective') or {}
    mode = str(ob.get('mode') or 'lifetime_cost')
    ec = opt['economics']
    g = opt['geometry']
    doc.h1('9. The optimizer')
    doc.p("The optimizer (thermal/optimize.py, run from tinless system optimizer.ipynb) searches over the design "
          "variables for the cheapest plant that meets the requirements. Each candidate design is built and run as "
          "a complete plant: the stick and heater cells are sized and simulated, multiplied up into a plant in a "
          "tank, costed and scored (section 9.3). Every design it evaluates is logged, one line per design, so a "
          "run can be reloaded, re-ranked and reported later.")

    # ---------------------------------------------------------------- 9.1
    doc.h2('9.1 What it minimizes')
    doc.p("Cost and efficiency terms (since 2026-12-09):")
    doc.bl([
        [("Capex: ", {'bold': True}), ("the installed cost of the plant, with soft costs (section 9.5). Nothing that "
                                        "happens after the plant is built.", {})],
        [("Opex: ", {'bold': True}),
         ("the costs over the plant's life. O&M opex: the cell replacements and bare-area cleanings (section 9.4), "
          "with soft costs. Electricity opex: the electricity bought to cover the energy lost, (AC bought - net AC "
          "sold) per cycle x cycles over the life, standing losses of the design cycle included, at one price for "
          "buying and selling (the plant's net electricity bill). Opex is a present value at the start of operation, at the real discount rate "
          "economics.discount_rate: each replacement and cleaning at the year it happens, the electricity as an "
          "equal cost at the end of every year. A dollar spent in year 20 counts for less than one spent on "
          "building the plant.", {})],
        [("Net RTE: ", {'bold': True}),
         ("conversion only: net AC sold / the AC that buys the heat the powersticks take. It covers the heater "
          "supply, the inverters, the cells, the heat the stick absorbs off its cells (bare and inactive area) and "
          "the parasitic loads (floor fans while charging and discharging, heat rejection of the sticks). No "
          "insulation or heater-lead loss is in it, so it doesn't depend on how long the block waits hot.", {})],
        [("Standing loss: ", {'bold': True}),
         ("every insulation loss (charge, hold and discharge) and every heater-lead loss (Joule heat, heat drawn "
          "from the storage, the fans that reject the leads' heat), with the heater supply's loss on them and the "
          "floor fans during the hold. Reported per day over the design cycle: as % of the heat stored over the "
          "full swing, and as MWh of grid electricity. The RTE with every loss of the design cycle is also "
          "reported (RTE_hold, the definition used before 2026-12-09).", {})],
    ])
    doc.p("There are three objective modes (objective.mode). Since 2026-12-03 the first one is the main one:")
    doc.bl([
        [("min_capex: ", {'bold': True}),
         ("the lowest capex + O&M opex at a required net RTE. A design whose net RTE falls short of the target is "
          "infeasible. Nothing in this mode uses an electricity price. That's on purpose: the price isn't known, "
          "and customers compare plants on cost against RTE. The O&M opex stays in the objective so the optimizer "
          "doesn't pick designs that wear out their cells quickly. Running it at several targets traces a cost vs "
          "RTE curve (section 9.8).", {})],
        [("max_rte: ", {'bold': True}),
         ("the highest net RTE, keeping every other constraint. Capex only breaks near-ties, with a very weak "
          f"weight ({O.MAX_RTE_CAPEX_W:g} points of RTE per $, i.e. $1000M per point). Without it, the top design "
          "could be one that costs far more than a design a hair below it. This gives the right-hand end of a "
          "capex vs RTE curve: the highest RTE the setup can reach.", {})],
        [("lifetime_cost: ", {'bold': True}),
         ("the original mode, still the code default: capex + opex, the opex including the electricity opex at "
          "one price for buying and selling. It trades efficiency against capex in dollars, so the best design "
          "depends on the price.", {})],
    ])
    tgt = ob.get('rte_target')
    doc.p(("This build: ", {'bold': True}),
          f"objective.mode = '{mode}'" + (f", RTE target {tgt * 100:.1f} % (tolerance {ob.get('rte_tol', 0.001) * 100:.1f} "
                                          "point)" if mode == 'min_capex' and tgt else '') + '.')
    doc.eq(r'\mathrm{Capex} = (1+f_{soft})\,C_0,\qquad \mathrm{Opex_{O&M}} = (1+f_{soft})\,\left(C_{cells}'
           r'\sum_{k=1}^{n_{rep}} (1+r)^{-k\,\Delta t_{rep}} + C_{clean}\sum_{k} (1+r)^{-k\,\Delta t_{clean}}\right)',
           where='C_0: the capex lines (section 9.5); n_rep: cell replacements over the life, every Delta t_rep years; '
                 'the cleaning sum runs over the cleanings that are not at a replacement, every Delta t_clean years '
                 '(counted from the last replacement; section 9.4); f_soft: soft costs (tax, freight, etc.); r: the real discount rate.')
    doc.eq(r'\mathrm{Opex_{el}} = p_e\,(E_{AC,in} - E_{AC,net})\,N_{cyc/yr}\;\frac{1 - (1+r)^{-Y}}{r}',
           where='E_AC,in, E_AC,net: section 9.4. The last factor is the present value of $1 a year for Y years '
                 '(Y when r = 0).')
    doc.eq(r'\mathrm{min\_capex:}\;\; \mathrm{minimize}\;\; \mathrm{Capex} + \mathrm{Opex_{O&M}}\quad '
           r'\mathrm{subject\ to}\quad \mathrm{RTE_{net}} \geq \mathrm{RTE_{target}}')
    doc.eq(r'\mathrm{lifetime\_cost:}\;\; \mathrm{minimize}\;\; \mathrm{Capex} + \mathrm{Opex_{O&M}} + '
           r'\mathrm{Opex_{el}}')
    _r = float(ec.get('discount_rate', 0) or 0)
    doc.p(f"with f_soft = {ec['soft_cost_frac']}, N_cyc/yr = {ec['cycles_per_year']:.2f} cycles per year, "
          f"Y = {ec['lifetime_yr']:.0f} years and r = {_r:g} ({_r * 100:g}% real; with it $1 a year for "
          f"{ec['lifetime_yr']:.0f} years is worth ${((1 - (1 + _r) ** -ec['lifetime_yr']) / _r if _r else ec['lifetime_yr']):.1f} "
          "today). In lifetime_cost mode p_e = ${ec['elec_price']:.0f}/MWh is the "
          "electricity price, and E_AC,in - E_AC,net is every loss of the design cycle, standing losses included "
          "(E_AC,all - E_AC,net,all in section 9.4), with the cells at their life-average wear. The other modes "
          "don't price electricity; there an optional cap objective.standing_max "
          f"({ob.get('standing_max')}) on the standing loss [%/day] keeps the insulation and the heater leads in "
          "check, since the RTE doesn't see them. In the code, capex_total = capex + O&M "
          "opex (the min_capex objective) and lifetime_cost = capex + opex. lifetime_cost mode can also take an "
          f"RTE floor, objective.rte_min ({ob.get('rte_min', 0)}; 0 = none).")
    doc.p("The search method (section 9.7) needs one number per design, f. Feasible designs score their objective; "
          "infeasible ones score a large constant plus their total constraint violation, so they rank only among "
          "themselves; a design whose model run fails scores an even larger constant:")
    doc.eq(r'f = C/10^6\;\;\mathrm{(feasible)},\qquad f = ' + f"{O.INFEASIBLE:g}" +
           r' + 10^3\sum_i v_i\;\;\mathrm{(infeasible)},\qquad f = ' + f"{O.FAILED:g}" + r'\;\;\mathrm{(model\ error)}',
           where="C: the mode's objective in $ (max_rte: f = 100 (1 - RTE) + its capex weight x capex); v_i: the "
                 "constraint violations, scaled to be about 1 when a limit is missed by its own size (table in 9.3).")
    doc.review("Infeasible designs carry no information about cost: a design that just misses a limit is never "
               "compared with feasible ones. The search recovers by replacing them, but near a limit it can't tell "
               "a cheap near-miss from an expensive one.")

    # ---------------------------------------------------------------- 9.2
    doc.h2('9.2 Optimized variables and bounds')
    doc.p("The variables are defined so that every point inside the bounds is a geometry that can be built. For "
          "example, the powerstick side is a fraction of the room left inside the liner, and the block height a "
          "fraction of the range between the stick length and H_max. The shade thickness is a whole number of "
          "1/8 in. A variable whose lower and upper bounds are equal is pinned: it is left out of the search.")
    rows = []
    for name, lo, hi, integer, desc in O.design_vars(opt):
        rows.append([name, f"{lo:g}", f"{hi:g}", 'yes' if integer else 'no',
                     desc.replace('[W/cm2]', '[W_t/cm2 absorbed heat]')])     # older inputs' wording
    doc.table(['variable', 'lower', 'upper', 'integer', 'meaning'], rows, widths=[0.9, 0.6, 0.6, 0.6, 4.4])
    doc.p("How the fractions turn into dimensions (optimize.decode):")
    doc.eq(r's_{ps} = 0.10 + \phi_{ps}\,\left(\min(0.40,\; s_{liner} - 2g_{ps}) - 0.10\right),\qquad '
           r'H = L + \Delta_0 + \phi_H\,(H_{max} - L - \Delta_0)')
    doc.p(f"with g_ps = {g['ps_liner_gap']} m (the smallest gap between stick and liner), H_max = {g['H_max']} m and "
          f"Delta_0 = min_lower_zone = {g.get('min_lower_zone', 0.25)} m. The block is always at least Delta_0 taller "
          "than the stick, so there is always a floor below the stick for the liner bottom, the felt pad and the "
          f"lower zone. T_max is capped at {g['T_cap_C']:.0f} C. T_min and the temperature swing are not variables: "
          "they come out of the sizing (section 6.7).")
    if O.capex_modes(opt):
        from .heater_leads import LEAD_W_GRID
        doc.p(("Heater lead choice, lead_w. ", {'bold': True}),
              "In min_capex and max_rte mode there is one more variable. The heater current leads (section 4.8) "
              "trade capex against losses: a thicker lead costs more but leaks less heat and loses less power. With "
              "an electricity price there's one best lead per design; without one there isn't. So the lead table "
              f"holds a range of leads for each point, one per loss weight w in {list(LEAD_W_GRID)} "
              "$/MWh, from the cheapest lossy lead (w = 0) to low-loss ones. lead_w picks each design's point in that "
              "range, so the optimizer finds the cheapest leads that meet the RTE target together with the rest of "
              "the plant. Above w = 400 the leads barely improve.")

    # ---------------------------------------------------------------- 9.3
    doc.h2('9.3 Evaluation of one design')
    doc.p("optimize.evaluate_design runs these steps. If any step fails, the design is returned as infeasible with "
          "the violation that stopped it.")
    fig = flowchart({
        'd': (3.6, 9.4, 'Design vector x  ->  decode  ->  model config\n(input file + design + fidelity settings)', 'io'),
        's': (3.6, 8.2, '1. Shade-open sizing (discharge runs, clean cells)\nT_min, block volume -> shades fully open '
                        'at duration', 'loop'),
        'c1': (3.6, 7.0, 'T_min >= floor?  swing within limits?\nflux target reachable?', 'dec'),
        'h': (3.6, 5.9, '2. Heater search (charge runs)\nsmallest power at min cavity; grow cavity if capped', 'loop'),
        'w': (3.6, 4.85, 'block walls >= min_wall?', 'dec'),
        't': (3.6, 3.85, '3. Tank: pass 1 (side/edge share) -> pass 2 sized on AC stick\nN sticks, tank, losses, '
                         'floor, columns, costs', 'proc'),
        'g': (3.6, 2.75, '4. Discharge at 2x life-mean wear (no deposition)', 'proc'),
        'e': (3.6, 1.75, '5. Energy per cycle (+ heater leads), RTE, capex,\nmaintenance, constraints', 'proc'),
        'f': (3.6, 0.6, 'f  (logged with all metrics)', 'out'),
        'x': (6.4, 5.4, 'infeasible:\nf = 1e4 + 1e3 sum(v)', 'out'),
    }, [('d', 's'), ('s', 'c1'), ('c1', 'h', 'ok'), ('h', 'w', 'ok'), ('w', 't', 'ok'), ('t', 'g'), ('g', 'e'),
        ('e', 'f'), ('c1', 'x', 'no'), ('h', 'x', 'not met'), ('w', 'x', 'no')], size=(7.2, 10.0))
    doc.fig(fig, 'Steps of one design evaluation (optimize.evaluate_design).', width=5.6, name='Figure 9.1')
    doc.p(("The charge window. ", {'bold': True}),
          "The heaters are sized to recharge the block in the charge window: charge_hr, or the cycle minus the "
          "discharge if that is shorter (optimize.charge_window). The discharge runs a little past the rated "
          "duration, to the point where the block is used up, e.g. 12.5 h for a 12 h rating. On a 24 h cycle with "
          "no hold that leaves 11.5 h to charge, not 12. Weekly and monthly cycles have plenty of hold, so there "
          "the window is just charge_hr.")
    doc.h3('Constraints')
    lim = opt['limits']
    doc.table(['constraint', 'value', 'scaled violation'], [
        ['target cell flux reachable with the shades fully open', '-', '1 (FluxUnreachable)'],
        ['T_min >= T_min_floor', f"{g['T_min_floor_C']:.0f} C", '(floor - T) / 100'],
        ['swing_min <= swing <= swing_max', f"{g['swing_min']:.0f} - {g['swing_max']:.0f} C", 'excess / 100'],
        ['charge within the charge window at the heater power cap', f"{opt['charge_hr']:g} h or less", 't_charge / target - 1'],
        ['block wall between any two cavities', f"{g['min_wall']} m", '(min_wall - wall) / min_wall'],
        ['plant energy >= P_rated x duration (clean)', f"within {opt['sizing']['tol_t']:.0%}", '-mismatch'],
        ['tank diameter / height', f"{lim['D_tank_max']:g} / {lim['H_tank_max']:g} m", 'value / limit - 1'],
        ['floor max / column hot spot <= floor design limit', 'tank.floor.T_limit_design (else Annex M)', 'T / limit - 1'],
        ['foundation pressure', 'tank.soil_allowable', 'p / allowable - 1'],
        ['charge + discharge fit in the cycle', f"{8760 / ec['cycles_per_year']:.0f} h", 'excess'],
        ['net RTE >= target (min_capex) or rte_min (lifetime_cost)',
         (f"{tgt * 100:.1f} %" if mode == 'min_capex' and tgt else f"{ob.get('rte_min', 0)}"), '1 - RTE / target'],
    ], widths=[3.4, 1.4, 2.2])

    # ---------------------------------------------------------------- 9.4
    doc.h2('9.4 Energy accounting per cycle')
    doc.p("All terms are per cycle, for a plant of N sticks and N_h heaters. E_rel is the heat the block releases "
          "during a discharge (into the stick, plus roof and floor losses while the stick is in), averaged over "
          "clean and worn cells. E_sink,ch is the roof and floor loss of one cell during its charge. Q_side and "
          "Q_edge are the plant's side and edge losses at the mid temperature. The charge and the discharge are "
          "counted as if one followed the other straight away, then the hold t_hold = t_cycle - t_ch - t_dis. "
          "The AC bought over the whole design cycle is")
    doc.eq(r'E_{AC,all} = \frac{N\,(E_{rel} + E_{sink,ch}) + (Q_{side}+Q_{edge})\,t_{ch} + E_{drain} + E_J + '
           r'(Q_{loss}(T_{max}) + P_{drain,idle})\,t_{hold}}{\eta_{in}}',
           where='E_J, E_drain: Joule heat in the heater leads while charging, and the net heat the leads draw from '
                 'the storage while charging and during the discharge (section 4.8; zero when no lead table is used); '
                 'Q_loss(T_max), P_drain,idle: every insulation loss path at T_max and the idle leads\' drain during '
                 'the hold.')
    doc.p("The RTE counts only the conversion: the heat the sticks take, Q_stick (their life-average absorbed "
          "heat, less the side and edge share pi_se, as the output), bought through the heater supply, against "
          "the net AC out:")
    doc.eq(r'E_{AC,in} = \frac{Q_{stick}}{\eta_{in}},\qquad Q_{stick} = N\,(1-\pi_{se})\,'
           r'\frac{E_{rad,clean} + E_{rad,worn}}{2}')
    doc.eq(r'E_{AC,out} = N\,\eta_{out}\,(1-\pi_{se})\,\frac{E_{e,clean} + E_{e,worn}}{2},\qquad '
           r'E_{AC,net} = E_{AC,out} - P_{floor\,fan}\,(t_{ch} + t_{dis}) - c_{rej}\,N\,\overline{E_{rej}} - '
           r'N\,P_{blower}\,t_{dis}',
           where='P_blower: the gas-director blower of one stick (section 4.5), zero with the option off.')
    doc.eq(r'\mathrm{RTE_{net}} = E_{AC,net}/E_{AC,in}')
    doc.p("Everything else is the standing loss: the heat lost through the insulation and the heater leads, "
          "bought through the heater supply, plus the fans that reject the leads' heat and the floor fans during "
          "the hold. Per design cycle, in grid electricity, and as a share of the heat stored over the full swing "
          "E_th:")
    doc.eq(r'E_{stand} = E_{AC,all} - E_{AC,in} + c_{rej}\,(E_{rej,lead} + P_{rej,idle}\,t_{hold}) + '
           r'P_{floor\,fan}\,t_{hold}')
    doc.eq(r'\mathrm{standing\ loss} = \frac{E_{stand}}{t_{cycle}/24\,h}\;[\mathrm{MWh/day}],\qquad '
           r'\frac{(\eta_{in}E_{AC,all} - Q_{stick})\,/\,(t_{cycle}/24\,h)}{E_{th}}\;[\%/\mathrm{day}]',
           where='a design-cycle average. It splits into insulation, heater leads, heater supply and fans in the '
                 'reports.')
    doc.p("The losses close: E_AC,all - E_AC,net,all = (E_AC,in - E_AC,net) + E_stand, with E_AC,net,all = "
          "E_AC,net - the standing fans. The round trip with every loss of the design cycle, and the grid power "
          "per hour of hold (sticks out, leads idle, block at T_max), are also reported:")
    doc.eq(r'\mathrm{RTE_{hold}} = E_{AC,net,all}/E_{AC,all},\qquad P_{standby} = \frac{Q_{loss}(T_{max}) + '
           r'P_{drain,idle}}{\eta_{in}} + P_{floor\,fan} + c_{rej}\,P_{rej,idle}')
    doc.p(f"eta_in = {ec['eta_in']} and eta_out = {ec['eta_out']} are the heater supply and inverter efficiencies "
          "(the cost scenario sets them). pi_se is the fraction of the stick's energy lost to side and edge losses "
          f"(tank.stick_correction). c_rej = {opt['parasitics']['heat_rejection_kWe_per_kWth']:.3g} kWe per kWth (cost scenarios: 1/30 Pilot, 1/50 FOAK and NOAK) is the "
          "power the dry coolers use per unit of heat rejected. The floor fans run the whole cycle: their charge "
          "and discharge share is a parasitic load in the RTE, their hold share in the standing loss. The "
          "charge buys back the heat the discharge released (a steady cycle), not a uniform T_min -> T_max swing, "
          "because the stick comes out when the block's average temperature reaches T_min while the temperature "
          "field is still uneven.")
    doc.h3('Degradation over the life')
    _dp = dict(O.OPT_DEFAULTS['deposition'], **(opt.get('deposition') or {}))
    doc.p("Carbon deposits on the cells and the bare areas every cycle (d, in nm of a 2.0 g/cm3 film, from the clean "
          "discharge; section 4.7). Cells are replaced when their deposit reaches d_rep = "
          f"{_dp['cell_replace_nm']:g} nm (deposition.cell_replace_nm), and the bare areas (gold; the gas directors "
          f"with the curtain on) cleaned at d_clean = {_dp['bare_clean_nm']:g} nm (bare_clean_nm), and also when "
          "cells are replaced. The deposit grows linearly with the number of cycles, so the cell and bare deposits go "
          "up and down in a saw-tooth over the life. Performance is taken as linear in the deposit, so the life "
          "average is the clean run averaged with one run at twice the life-mean deposits (with the linear model "
          "before 2026-12-30, D = deposit / d_dead in place of the deposit, and the thresholds cell_replace_D and "
          "bare_clean_D):")
    surf = O.deposition_surfaces(opt)
    doc.p(("Deposition switch. ", {'bold': True}),
          "deposition.surfaces says where the deposit lands: 'all' (cells and bare area), 'bare' (none on the "
          "cells: no cell wear and no replacements; the bare area still darkens and is cleaned) or 'none' "
          "(none on the stick: no wear, replacements or cleanings). The batch case key deposition sets it per "
          f"case. This build: '{surf}'. The same key's 'gas_director:<factor>' setting keeps 'all' and multiplies "
          "the cell deposit by the factor (sections 4.5 and 4.7).")
    doc.eq(r'\bar{X} = \frac{X(0,0) + X(2\bar{d}_c,\,2\bar{d}_b)}{2},\qquad '
           r'\bar{d} = \frac{1}{d_{life}}\int_0^{d_{life}} d(x)\,dx')
    doc.p("The numbers of replacements and cleanings over the life are counted from the same saw-tooth. A "
          "replacement costs the cells of every stick; a cleaning costs bare_clean_per_stick per stick.")
    doc.p(("Maintenance schedule with the gas director. ", {'bold': True}),
          "With a cell-deposit factor f the cells reach their replacement deposit d_rep after the bare area has "
          "collected d_rep / f, so, counted in bare-area deposit, a replacement comes every d_rep,b = d_rep / f "
          "instead of every d_rep. Without the gas director (f = 1) and with the current inputs (cell_replace_nm / "
          "bare_clean_nm a whole number) every replacement falls on a cleaning, and the count is as before. With "
          "f < 1 that generally isn't so: the bare area is then cleaned every d_clean counted from the last "
          "replacement (the replacement cleans it too), which is how the life-mean bare deposit was already computed. Each "
          f"cleaning is discounted at the year it happens ({_ref_code('optimize.py', 'def deposition_schedule')}). "
          "The life-mean cell deposit is f times the mean of the saw-tooth with period d_rep,b.")
    doc.eq(r'd_{rep,b} = \frac{d_{rep}}{f},\qquad n_{rep} = \left\lceil \frac{d_{life}}{d_{rep,b}} \right\rceil - 1,'
           r'\qquad \bar{d}_c = f\,\overline{\mathrm{mod}(x, d_{rep,b})}',
           where='d_life: the bare-area deposit over the life with no resets (cycles per year x years x deposit per '
                 'cycle); x: bare-area deposit, which grows linearly with the cycles.')
    doc.review("Performance is assumed linear in the deposit for the averaging. The thin-film fits bend over "
               "slowly (the efficiency loss at 2 nm is about 1.8x the loss at 1 nm, not 2x), so averaging the clean "
               "run with the run at the end of each interval slightly understates the life-average loss: by about "
               "6 % of the loss for cells replaced at 1 nm, more for later replacement. The changed absorptances "
               "also change the heat balance and the discharge length, which the end-point run includes.")

    # ---------------------------------------------------------------- 9.5
    doc.h2('9.5 Capital cost model')
    doc.p("Capex lines, the installed cost (each x (1 + soft costs)):")
    doc.bl([
        'tank: containment, insulation, supports, floor and foundation (section 5.8, central values of the input file cost '
        'triples, replaced by the optimizer inputs tank_costs and costs.iso_graphite_per_kg where given);',
        'storage carbon block: block mass x storage_graphite_per_kg;',
        'powersticks: cells (cell_per_cm2 x 4 s L (1 - f_bare)) + stick_per_m x L + stick_fixed, per stick;',
        'liners: walls 4 s L x liner_wall_per_m2 + floor liner_floor_area_factor s^2 x liner_floor_per_m2;',
        'shades: 8 RGF vanes (l x t x H) x shade_rgf_per_m3 + 8 axles (t_top + axle_extra) x shade_axle_per_m + '
        'drive (one motor + linkage per stick, or one motor per vane);',
        'heaters, per heater: heater_fixed + element graphite A_cross x H_block (x (H_block + t_top) when no lead '
        'table is used) x heater.density x heater_graphite_per_kg (default the iso-molded graphite price) + '
        'charge_electrics_per_kW x (heater power + lead Joule power);',
        'heater leads (with a lead table): leads per heater x N x (lead material + joints) from the lead table '
        '(section 4.8);',
        'inverters: inverter_per_kW x max(P_rated, peak plant AC output);',
        "grid interconnect: interconnect_per_kW x max(all heaters + their leads' Joule power at full power / "
        "eta_in, peak AC output);",
        'heat rejection: heat_rejection_per_kWth x N x peak heat rejection per stick slot (stick discharge peak + '
        'idle leads, or the leads while charging, whichever is larger).',
    ])
    doc.h3('Cost and economic inputs of this build')
    opt_inputs_table(doc, opt, groups=('costs', 'economics', 'tank_costs'))

    # ---------------------------------------------------------------- 9.6
    _sec_scenarios(doc, opt)

    # ---------------------------------------------------------------- 9.7
    doc.h2('9.7 Search method: differential evolution')
    nv = len(O.design_vars(opt))
    doc.p("The search uses differential evolution (DE; scipy.optimize.differential_evolution). DE keeps a "
          f"population of designs, popsize x {nv} variables of them. Each generation it makes one trial design per "
          "member: it takes the best design so far, adds a scaled difference between two other members "
          "(strategy 'best1bin'), and swaps in some of the member's own variables (crossover). The trial replaces "
          "the member if it scores better. DE needs no gradients and copes with an objective that is noisy and "
          "changes in steps, like this one (the stick count changes in whole sticks), which is why it is used.")
    doc.p("Settings: mutation factor varied randomly in [0.5, 1.0) each generation, crossover probability 0.7, "
          "first population spread evenly over the bounds (a Sobol sample), the whole generation evaluated in "
          "parallel before the population is updated, the shade thickness kept an integer, and no gradient polish "
          "at the end. The input file's design is one member of the first population. A run stops after maxiter "
          "generations, when the population has converged (the spread of f under 0.1 % of its mean), or at the "
          "stagnation stop (optimize.StallStop): after min_gen generations, when the best design improved by "
          "less than stall_tol over the last stall_gens generations. An RTE-target run also stops after "
          "nofeas_gens generations with no design that reaches the target (section 9.8).")
    doc.p("Typical settings: 20 workers, popsize 10, maxiter 40, stall_gens 12, stall_tol 0.25 %, min_gen 20, seed 0. "
          "The convergence test is rarely reached: 0.1 % is finer than the model's numerical noise (about 0.5 %), "
          "so the stagnation stop or maxiter ends a run. The stall window is long because runs often sit flat for "
          "several generations and then improve again when the stick count steps.")
    doc.p("Each generation also logs the population diversity: the average over the variables of the population's "
          "standard deviation, in variables scaled to their bounds. It is 0.29 for a random population and falls "
          "toward 0 as the population collapses onto one design.")
    doc.h3('Screening and detailed settings')
    doc.p("The search runs the model at coarser 'screening' settings to save time, and the best designs are "
          f"re-checked at 'detailed' settings. Screening: ring height {opt['fidelity']['dz']:g} m, "
          f"{opt['fidelity']['vane_rays']} rays for the vane view factors, radiation solver tolerance "
          f"{opt['fidelity'].get('newton_tol', 1e-9):g} x the largest sigma T_w^4. A sensitivity study (8 designs, one "
          "setting at a time) put screening within 0.6 % mean / 1.4 % max of detailed on cost and within 0.1 point "
          f"on RTE, at 0.44x the time. Detailed settings: {O.DETAILED}.")
    doc.p("Other speed-ups (2026-11-25; one screening evaluation went from 54 s to about 20-30 s):")
    doc.bl([
        "View factors: the three vane positions' view factors are traced once per design and reused by every "
        "sizing run.",
        "Vane positions: each time step solves the 10 deg vane position plus the one end position (closed or "
        "open) on the same side of the setpoint: two radiation solves instead of three, with the same result.",
        "Layouts: with layout.pattern = 'all' the sizing, deposition and worn-cell runs are shared, and only the "
        "heater search, plant, energy and capex run for each layout pattern. A design is scored by its best pattern, "
        "and every pattern's result is logged.",
        "Warm start: the sizing starts from the swing and volume of the nearest design already sized "
        f"(within {opt['sizing'].get('warm_dist', 0.25):g} in scaled design variables); usually one sizing run fewer.",
        "Seeding: up to 30 % of the first population can be the best feasible designs of earlier runs.",
    ])
    doc.review("Screening settings give numerical noise of about 0.5 % in cost, about the same as the spread among "
               "the best designs. Small plants are sensitive near a stick-count boundary: a ~1.5 % change in stick "
               "power can move the required stick count across it and jump the plant by a whole layout step (7 -> 10 "
               "sticks for honeycomb, +44 % in the study). Cell replacements jump the objective by whole "
               "replacements in the same way. That's why the top designs are re-checked at detailed settings.")
    doc.h3('Fixed (not optimized) inputs of this build')
    opt_inputs_table(doc, opt, groups=('plant', 'objective', 'cells', 'parasitics', 'deposition', 'flux_band_tol', 'sizing',
                                       'geometry', 'limits', 'fidelity'))

    # ---------------------------------------------------------------- 9.8
    _sec_batches(doc, opt)


def _sec_scenarios(doc, opt):
    from .cost_scenarios import SCENARIOS, NOTES
    doc.h2('9.6 Cost scenarios: Pilot, FOAK and NOAK')
    doc.p("A cost scenario sets the unit costs and efficiencies for one stage of the product: Pilot (2027), FOAK "
          "(first of a kind, 2028 Phase 1) and NOAK (Nth of a kind, 2034 Phase 3). The numbers come from the "
          "company system cost model (docs/cost_scenarios_pilot_foak_noak.md). The scenario also picks the cell "
          "model (section 4.5) and the heater supply voltage. Everything else, including the plant rating, "
          "duration and cycle, comes from the case or the optimizer inputs. The scenario is applied last: "
          "OPT_DEFAULTS, then the notebook inputs, then the scenario (thermal/cost_scenarios.py). A batch case's "
          "overrides go on top of the scenario.")
    names = list(SCENARIOS)
    flat = {n: _flatten(SCENARIOS[n]) for n in names}
    keys = []
    for n in names:
        for k in flat[n]:
            if k not in keys:
                keys.append(k)
    rows = []
    for k in keys:
        unit, sc, desc = OPT_DESC.get(k, ('', 1, ''))
        vals = []
        for n in names:
            v = flat[n].get(k, '-')
            if isinstance(v, (int, float)) and not isinstance(v, bool) and sc != 1:
                v = v * sc
            vals.append('fit' if (k == 'cells.case' and v is None) else _fmt(v))
        rows.append([k, unit] + vals)
    doc.table(['input', 'unit'] + [n.upper() if n != 'pilot' else 'Pilot' for n in names], rows,
              widths=[2.4, 0.8] + [1.3] * len(names), size=7.5)
    doc.p("Notes on the scenarios:")
    doc.bl([f"{(n.upper() if n != 'pilot' else 'Pilot')}: {NOTES[n].split(': ', 1)[-1]}" for n in names if n in NOTES])
    sc = (opt.get('economics') or {}).get('cost_scenario')
    doc.p(("This build: ", {'bold': True}), f"cost_scenario = {sc!r}" + (" (the inputs as written)." if not sc else "."))


def _sec_batches(doc, opt):
    from . import batch as B
    from . import optimize as O
    st = B.SETTINGS_DEFAULTS
    doc.h2('9.8 Batch runs')
    doc.p("A batch (thermal/batch.py, notebook cell [opt_batch]) runs a list of cases one after another, each through "
          "the whole pipeline of the optimizer notebook. It runs as a separate background process with a log file "
          "(opt_runs/batch_<time>.log), so it keeps going when the notebook is closed. Each step is guarded: if one "
          "fails, it is logged and the batch moves on.")
    doc.h3('Cases')
    doc.p("A case is a cost scenario plus either an RTE target (min_capex mode) or an electricity price "
          "(lifetime_cost mode), for example dict(scenario='NOAK', P_rated_MW=25, rte_target=0.44). A case can also "
          "set the operating mode:")
    doc.bl([
        "cycle_hr: the cycle length (sets the cycles per year and the full-cycle check);",
        "duration_hr: the rated discharge duration;",
        "charge_hr, or charge_ratio = charge time / discharge time;",
        "overrides: any optimizer inputs, applied after the cost scenario so they win over it (e.g. a different cell "
        "cost, or the cell model: overrides cells.case '2J_SS_bear' for the contractor's v4 cells, section 4.5);",
        "deposition: where the carbon deposit lands, 'all' (default), 'bare' or 'none' (section 4.7), or "
        "'gas_director:<factor>' (batch.gas_director(0.1)): the gas director on the stick (section 4.5) with the "
        "cell deposit x factor. Run folders get the tag _gd<factor>;",
        "standing_max: the cap on the standing loss per day;",
        "tag: a name for the setup.",
    ])
    doc.p("Case names say only what varies across the batch (for example the cell model, or the deposition "
          "setting). The settings every case shares are stated once, at the top of the batch summary.")
    doc.p("The notebook builds the cases from its operating modes x RTE targets. The first set was daily (24 h = 12 h "
          "charge + 0 h hold + 12 h discharge), weekly (168 h = 50 + 68 + 50) and monthly (720 h = 50 + 620 + 50). A "
          "batch refuses to start if any case's charge + discharge is longer than its cycle. Cases with the same "
          "setup (everything except the RTE target or price) form one curve and seed each other, so the targets "
          "are run in increasing order.")
    doc.h3('Batch queue')
    doc.p("batch.launch_queue runs several batches back to back in one separate process, each with its own log, "
          "summary report and run folders, as if launched one by one (notebook [opt_batch]: QUEUE). Every case of "
          "every batch is checked before anything starts; a batch that crashes is logged and the queue goes on with "
          "the next. queue_status, watch_queue and stop follow or end it. batch.finish_runs redoes everything after "
          "the optimizer (detailed check, RTE trim or maximum-RTE pick, full cycle, 2-D check, leads, report) for "
          "finished runs from their logged designs, for example to rewrite a report with newer report code; a run "
          "can also be resumed from its folder (setting resume_dir).")
    doc.h3('Steps for each case')
    doc.nl([
        "Optimizer inputs: the notebook inputs, the cost scenario, the case's settings and overrides.",
        "Heater lead table for the case's costs (section 4.8), with the loss-weight axis for RTE-target cases. "
        "Tables are cached by an input hash and reused.",
        "Differential evolution (section 9.7), seeded from earlier runs and from the batch's earlier cases of the "
        "same setup.",
        "Results figures: best designs, cost figure, variable scatter, cell-flux band of the optimum.",
        f"Re-check of the top {st.get('n_verify', 3)} designs at detailed settings; for an RTE-target case, the RTE "
        "trim (below).",
        "A full charge-hold-discharge cycle of the optimum at detailed settings, the 2-D plan-view check (below) and "
        "the optimum's full lead design.",
        "The run report (Word) of the case.",
    ])
    doc.h3('RTE trim')
    doc.p("The search runs at screening settings, which differ from detailed ones by about 0.1 point of RTE, and it "
          "stops when the cost stalls. So its best design can sit a few tenths of a point above or below the target. "
          "The trim (thermal/rte_target.py) re-runs the best design at detailed settings and, if the RTE target is "
          "what limits the design, moves it into the band [target, target + rte_tol]. It searches along a line "
          "toward the nearest logged design on the other side of the band (2 rounds of "
          f"{st.get('trim_n_line', 10)} detailed runs in parallel) and keeps the cheapest design that meets the "
          "target. The result is saved as optimum.json in the run folder, with a status:")
    doc.bl([
        "'in band': RTE within [target, target + tol];",
        "'not limiting': the cheapest design already beats the target, so the target doesn't affect the design "
        "(the flat part of a capex vs RTE curve);",
        "'cheaper above band': a design above the band was cheaper than every design in it;",
        "'not reached': no design in the band was found (RTE changes in steps with the stick count, for example);",
        "'failed'.",
    ])
    doc.h3('Targets out of reach and the maximum-RTE end point')
    doc.p(f"An RTE-target run stops after {st.get('nofeas_gens', 6)} generations with no design that reaches the target. "
          "The setup's later cases at that target or higher are then skipped, and a maximum-RTE case of the setup "
          "runs instead (objective.mode 'max_rte', once per setup). It finds the highest RTE the setup can reach, "
          "the right-hand end of its capex vs RTE curve. After the search it re-runs at detailed settings the "
          f"{st.get('max_rte_n_cand', 6)} cheapest logged designs within {st.get('max_rte_window', 0.002) * 100:g} point "
          "of the highest screening RTE, plus the checked top designs, and keeps the best by the same objective.")
    doc.h3('Reusing earlier runs')
    doc.p("Before an RTE-target or maximum-RTE case runs, the batch looks for a finished earlier run with the same "
          "inputs (batch.find_reusable) and uses it instead of running again. 'Same inputs' means the same effective "
          "optimizer inputs (scenario and overrides applied, numbers to 10 digits), the same input file and lead inputs, "
          "and the same model revision. The model revision (optimize.MODEL_REV, now "
          f"'{O.MODEL_REV}') is a label changed whenever a code "
          "change moves the results for the same inputs; a run from an older revision is never reused. Other code "
          "changes aren't detected, so the label has to be changed by hand.")
    doc.h3('Outputs')
    doc.bl([
        "Each case: its run folder opt_runs/<time>_rte<target>_<scenario>... with the evaluation log, optimum.json, "
        "figures and the run report.",
        "Batch summary report (thermal/batch_report.py, opt_runs/batch_<time>_summary.docx, written at the end of "
        "the batch or by cell [opt_batch_report]): the case outcomes, the capex vs RTE plot, the cost of each step "
        "in RTE, the optimal designs with their capex, opex and standby loss side by side, the capex and opex "
        "breakdown, and the setup and bounds. For each operating mode it also gives an elbow table (the design "
        "farthest below the straight line from the mode's lowest- to its highest-RTE design, with both axes scaled "
        "to that line: net RTE, standing loss, all-in RTE, capex total, per kWh and per kW, O&M opex, and the capex "
        "breakdown) and breakeven electricity prices.",
        "Breakeven electricity price: along a mode's front (designs no other design beats on both RTE and cost, "
        "sorted by RTE), the price at which a design's extra capex + O&M opex over a lower-RTE design equals the "
        "electricity it saves over the life, discounted like the optimizer's electricity opex, (cost_B - cost_A) / "
        "(E_A - E_B) with E the energy lost per design cycle (AC in - net AC out, standing losses included) over "
        "the life. Given against the next lower-RTE design and against the cheapest; 'dominated' off the front, "
        "'no energy saved' when the higher-RTE design loses as much (net RTE is conversion only, so a larger "
        "standing loss can outweigh it).",
        "Cost vs RTE curves (thermal/rte_curve.py, cell [opt_rte_curve]): one line per setup, capex + O&M opex (or "
        "capex alone, $/kW, $/kWh) against net RTE. Filled markers: the target limits the design; hollow: it doesn't; "
        "a diamond: the maximum-RTE end point. A thin step line shows the cheapest logged design at each RTE "
        "(screening settings).",
    ])
    doc.h3('Checks run on an optimum')
    doc.bl([
        [("2-D plan-view check ", {'bold': True}),
         ("(thermal/plan2d.py): a 2-D conduction model of one repeating cell of the stick and heater layout, run "
          "through the optimum's full cycle. The 1-D model treats each stick and heater as a ring of graphite around "
          "a round cavity; this check resolves the square cavities and the real spacing, and shows how evenly the "
          "graphite between them charges and discharges.", {})],
        [("Whole-plant 2-D model ", {'bold': True}),
         ("(thermal/plant2d.py): the same kind of model for every stick and heater of a small plant (the Pilot), "
          "with the insulation and tank shell. It shows the edge effects the repeating cell can't: how the outer "
          "sticks and heaters run against the center ones. Too large for a 25 MW plant.", {})],
        [("Matched case ", {'bold': True}),
         ("(thermal/matched.py): a plant built from another run's optimum instead of optimized for its own rating "
          "and costs, e.g. a Pilot-sized slice of the NOAK optimum. Comparing it with the Pilot optimum shows how "
          "much a Pilot built to the NOAK design gives up.", {})],
    ])


# --------------------------------------------------------------------------
# Cycle / plant accounting
# --------------------------------------------------------------------------
def sec_cycle(doc, cy, top, opt):
    from .cycle import plot_layout, plot_timeseries, plot_losses, J_MWh
    doc.h1('8. Plant cycle and example design')
    doc.p("Sections 2-7 describe the pieces. This section puts them together for one design and follows it "
          "through a full cycle: charge the block with the heaters, hold it hot, then discharge it through the "
          "sticks (thermal/cycle.py). The electricity bought during the cycle is then split up by where it ends "
          "up: losses through the insulation, heat the stick absorbs but doesn't convert, power-electronics "
          "losses, fans and pumps, and the net electricity sold back. We call this split the ledger. The "
          "optimizer uses the same accounting to score every design (section 9.4).")
    doc.p("The design shown is the example design: the best design of the optimizer run (rank 1 by its "
          "objective), run again at the detailed settings (finer mesh and time steps than the optimizer's search "
          "uses) with clean cells, i.e. no wear from carbon deposition.")
    d = top['design']
    doc.kv([
        ('Liner / powerstick', f"{d['liner_side'] * 1e3:.0f} mm / {d['ps_side'] * 1e3:.0f} mm square, stick "
                               f"length {d['L']:.2f} m"),
        ('Block', f"height {cy.m.H_block:.2f} m, r {cy.m.r_in:.3f} - {cy.m.r_out:.3f} m, "
                  f"{cy.T_min_C:.0f} - {cy.T_max_C:.0f} C"),
        ('Shade', f"{d['shade_thickness'] / INCH:.3f} in"),
        ('Flux target', f"{d['avg_flux']:.2f} W_t/cm2"),
        ('Heater', f"{cy.hm.heater.max_power / 1e3:,.0f} kW, cavity {np.pi * cy.hm.r_in / 2 * 1e3:.0f} mm square"),
        ('Plant', f"{cy.N} sticks + {getattr(cy, 'N_h', cy.N)} heaters ({getattr(cy, 'layout', 'checkerboard')}), tank {cy.tank.geo.D_tank:.1f} x {cy.tank.geo.H_tank:.1f} m"),
        ('Cycle', f"charge {cy.t_charge_hr:.1f} h, hold {cy.t_hold_hr:.1f} h, discharge {cy.t_discharge_hr:.1f} h"),
        ('Net round trip (clean cells, conversion only)', f"{cy.RTE * 100:.1f}%"),
        ('Standing loss (insulation + heater leads)', f"{cy.standing_pct_day:.2f} %/day of the stored heat, "
                                                      f"{cy.standing_day * J_MWh:,.1f} MWh/day of grid electricity "
                                                      f"(cycle average; {cy.P_standby * 86400 * J_MWh:,.1f} MWh/day "
                                                      f"during the hold); with every loss of this cycle "
                                                      f"({cy.t_hold_hr:.0f} h hold) the round trip is "
                                                      f"{cy.RTE_hold * 100:.1f}%"),
    ])
    fig, _ = plot_layout(cy)
    doc.fig(fig, 'Example design to scale. Plan view (left): sticks (blue) in square cavities, each inside its liner '
                 'and ring of eight shade vanes (RGF, rigid graphite felt; solid = closed, dashed = open), and '
                 'heaters (red) in square cavities, arranged in the run\'s layout pattern '
                 f"({getattr(cy, 'layout', 'checkerboard')}) in one carbon block. The dashed circles are the "
                 'round cells the model actually solves: each stick or heater with its share of graphite around it '
                 '(section 3). Profile (right): a vertical cut through a stick and its nearest heater.',
            name='Figure 8.1')
    fig, _ = plot_timeseries(cy)
    doc.fig(fig, 'One cycle of the example design: temperatures, power per stick and per heater, and, during the '
                 'discharge, the cell flux and the shade position.', name='Figure 8.2')
    fig, _ = plot_losses(cy)
    doc.fig(fig, 'Where the electricity bought in one cycle goes, as a percentage of the AC (grid) electricity '
                 'bought, over the whole cycle. Rows marked * are the standing loss (insulation, heater leads), '
                 'outside the net RTE.',
            name='Figure 8.3')
    from .cycle import is_standing
    rows, last = [], None
    for g, lab, v in cy.ledger:
        rows.append([g if g != last else '', ('* ' if is_standing(g, lab) else '') + lab, f"{v * J_MWh:,.1f}",
                     f"{v / cy.AC_in * 100:.1f}%"])
        last = g
    doc.table(['group', 'item', 'MWh / cycle', '% of AC in'], rows, widths=[1.6, 3.2, 1.1, 1.1])
    doc.h2('8.1 Ledger definitions')
    doc.p("What each line of the table above contains, and how it's estimated. 'AC in' is the grid electricity "
          "bought to charge; eta_in and eta_out are the efficiencies of the heater power supply and of the "
          "inverter that turns the cells' DC output into AC.")
    doc.bl([
        'Power electronics: the heater supply loses (1 - eta_in) of everything bought, and the inverter loses '
        '(1 - eta_out) of the DC the cells make.',
        'Insulation, charge: the roof and floor losses of each heater cell during its charge run (taken from the '
        'per-cell loss sink, section 5.7), plus the side and edge losses of the whole plant. The side and edge '
        'losses are estimated with the block at its mid temperature, halfway between T_min and T_max, for the '
        'whole charge time, because the block warms roughly steadily from one to the other.',
        'Insulation, hold: every loss path with the block at T_max for the whole hold. The heaters make this up, '
        'so the block stays at T_max. During the hold the sticks are pulled out and the door is closed. We don\'t '
        'model the loss through the door. Every insulation and heater-lead row (charge, hold and discharge), '
        'the heater supply loss on them, the fans on the leads\' heat and the floor fans during the hold are the '
        'standing loss (marked *): in the ledger but not in the net RTE (section 9.4).',
        'Insulation, discharge: the roof and floor losses (the loss sink in the discharge run) plus the side and '
        'edge losses. The side and edge heat is taken out of the heat the sticks would otherwise absorb, since it '
        'leaves the same block.',
        'Stick: heat the stick absorbs on its bare and inactive areas (no cells there), plus the heat the cells '
        'absorb but don\'t convert to electricity. All of it goes into the stick\'s cooling water.',
        'Heater leads (only when a lead table is set, section 4.8): the Joule (resistive) heat in the leads '
        'while charging, and the net heat the leads conduct out of the hot block over the cycle, which the '
        'heaters have to put back.',
        'Parasitics: the floor-cooling fans run for the whole cycle. The dry-cooler fans and pumps draw power in '
        'proportion to the heat the sticks (and water-cooled leads) reject to the cooling water.',
        'Check: the lines add up to the AC bought. The code stops with an error if they differ by more than '
        'one part per million.',
    ])


# --------------------------------------------------------------------------
# Overview, numerics summary, review list, code map
# --------------------------------------------------------------------------
def sec_overview(doc, ctx):
    doc.h1('1. Overview')
    doc.p("This document describes the tinless thermal-battery system model in enough detail to check it: what "
          "goes in, how each part is modeled, which numbers are fixed in the code, how the time-stepping runs, how "
          "a plant is assembled and costed, and how the optimizer searches for designs. Notes marked Review flag "
          "approximations, placeholders or possible errors; section 11 lists them all. Numbers in the tables are "
          "read from the code and the input file when the document is generated, so they match the code version on the "
          "title page.")
    doc.h2('1.1 The system')
    doc.p("Electricity heats a large carbon block through resistive heaters (charge). The block is held hot "
          "(hold) and discharged through thermophotovoltaic (TPV) powersticks: water-cooled square sticks covered "
          "in PV cells, lowered into square cavities in the block only while discharging. Each stick hangs inside "
          "a thin graphite liner (which keeps graphite vapor off the cells) and is surrounded by eight rotating "
          "vanes (the shades) that throttle radiation from the hot cavity wall so the cells see a constant flux as "
          "the block cools. The vanes are rigid graphite felt (RGF). Heaters (graphite tube elements) sit in their own "
          "square cavities. Sticks and heaters form a regular layout (checkerboard, hex6, honeycomb or hex3, section "
          "5.1) with heaters all round the perimeter, in one continuous carbon block (the hot zone), inside a "
          "gas-tight, insulated steel tank standing on graphite / oxide columns over an air-cooled floor.")
    doc.h2('1.2 How the model is organized')
    doc.p("The plant is built up from one repeating cell. One stick and one heater are each analyzed as an annulus "
          "of graphite with an adiabatic outer radius (the layout's symmetry lines replaced by a circle). The stick "
          "cell holds one stick's share of the matrix; the heater cell holds N_ps / N_h of that (the layout's sticks "
          "per heater), since the heaters charge the stick cells' graphite. The stick cell gives the discharge; the heater cell "
          "the charge. The tank model multiplies the cells into a plant and adds the plant-scale losses, structure "
          "and costs; the cycle accounting turns it into a round-trip efficiency; the optimizer wraps it all.")
    fig = flowchart({
        'y': (1.6, 8.6, 'Input file\n(tinless_model_input.yaml)', 'io'),
        'o': (5.4, 8.6, 'Optimizer inputs + design\nvariables (optimize.py)', 'io'),
        'b': (3.5, 7.3, 'Geometry and mesh (build.py)\nstick cell + heater cell', 'proc'),
        'r': (5.2, 5.9, 'Discharge transient (tinless.py)\nradiation enclosure, vanes,\nliner, stick, block '
                        'conduction', 'loop'),
        'z': (5.2, 4.3, 'Shade-open sizing (sizing.py)\nT_min and block volume', 'loop'),
        'h': (1.6, 5.9, 'Charge transient (heater cell)\nheater power / cavity search', 'loop'),
        'd': (5.2, 2.9, 'Deposition per cycle\n-> degradation, maintenance', 'proc'),
        't': (1.8, 2.9, 'Tank and plant (tank.py)\nN sticks, layout, losses,\ncolumns, floor cooling, costs', 'proc'),
        'c': (3.5, 1.6, 'Cycle accounting (cycle.py / optimize.py)\nRTE, standby, capex, opex', 'proc'),
        'f': (3.5, 0.5, 'Objective  ->  differential evolution', 'out'),
    }, [('y', 'b'), ('o', 'b'), ('b', 'r'), ('r', 'z'), ('z', 'r', 'resize', -0.5), ('b', 'h'),
        ('z', 'h', 'T_min, block'), ('z', 'd'), ('z', 't', 'stick energy, power'), ('h', 't', 'heater cavity'),
        ('d', 'c'), ('t', 'c'), ('c', 'f')], size=(7.0, 9.2))
    doc.fig(fig, 'Model hierarchy: what feeds what.', width=5.4, name='Figure 1.1')
    doc.h2('1.3 What changed in this version')
    doc.p("The main changes since the previous version of this document (2026-12-16):")
    doc.bl([
        [("Thin-film deposit optics (4.5, 4.7, 9.4; 2026-12-30). ", {'bold': True}),
         ("The linear rule (cells dead at 10 nm of carbon, bare areas rising linearly to 0.7 emissivity) is "
          "replaced by fits from a thin-film optical model of the carbon deposit. On the cells the deposit adds "
          "below-gap absorption (heat taken by the cells without making power) and cuts the above-gap power. On "
          "the gold inactive and bare areas (and the gas directors) it raises the emissivity slightly. The "
          "replacement and cleaning thresholds are now in nm of deposit: cells at 1 nm, bare area at 0.1 nm by "
          "default. The gas directors get the full deposit; only the cells get the gas-director factor. The old "
          "rule stays selectable (deposition.model 'linear'). On the recent NOAK weekly optima (liner about "
          "1600 C, 0.2-0.3 nm over the life) the deposit costs about 2.5% of the energy over the life, mostly "
          "through the below-gap absorption. The deposit roughly triples per 50 C of liner temperature, which "
          "keeps the optimum from a hotter liner. Batches with cell replacement thresholds from 0.25 to 10 nm "
          "(2026-12-30/31) all found about the same design and never replace the cells: a replacement (about "
          "$17M on 25 MW) costs far more than the energy the deposit takes.", {})],
        [("Oxide post matches the column base (5.4; 2026-12-31). ", {'bold': True}),
         ("The oxide post's section is now the larger of its stress area (F / sigma_ox) and the graphite section "
          "at the joint temperature T1. Before, a buckling-sized graphite neck (about 0.013 m2 on the recent NOAK "
          "optima) stood on a post sized only by the oxide stress (about 0.0067 m2), so the column base overhung "
          "the post. The post now matches the neck, about twice the previous section; the oxide segment is longer "
          "and its heat resistance about 10% lower.", {})],
        [("Base RGF sheet (5.3, 5.4; 2026-12-26). ", {'bold': True}),
         ("A rigid graphite felt sheet (2 in by default, tank.base_rgf) lies under the whole storage zone, between "
          "the block and the column tops and bottom Thermax. It is in series with both heat paths, makes the tank "
          "taller and is costed. Its bearing stress under the column heads is reported against a placeholder "
          "allowable.", {})],
        [("Hairpin heater option (4.8; 2026-12-24). ", {'bold': True}),
         ("Optimizer input heater.type 'hairpin': a CFC element running down one leg, across the bar and up the "
          "other, with both leads at the top. Off by default (heater.type 'tube'); tube results are unchanged.", {})],
        [("Column foot and oxide posts (5.4; 2026-12-22). ", {'bold': True}),
         ("The graphite column now flares at 45 deg from its neck out to the oxide post's width, so it bears on "
          "the whole post (before, it stepped straight onto a post three times its section). The posts are dense "
          "sintered alumina (k(T) from Munro 1997) at 10 MPa (an estimate), instead of a high-alumina refractory "
          "at 3 MPa. The post is then about the neck's size, so the flare is almost nil. Dense alumina conducts "
          "better, so the bottom loss rises a little, more when the block is cooler (Dec 11 NOAK design: 376 "
          "against 371 kW at T_max, 259 against 238 kW at T_min).", {})],
        [("Heater voltage, gap and element wall (4.8; 2026-12-22). ", {'bold': True}),
         ("The heater supply voltage is now a design variable, heater_V (60-1000 V), instead of the cost "
          "scenario's 60 / 80 / 100 V. The arcing limit is effectively off (1000 V/in, was 7.5), so the minimum "
          "heater gap is a 25 mm mechanical clearance (it was 203 mm at 60 V and 339 mm at 100 V). Heater tubes "
          "over 50 mm OD have a fixed 5 mm wall instead of a 0.1 wall ratio. The lead table's current axis runs "
          "from 0.2 to 12 kA (was 4 and 10 kA). An optional design variable, heater_gap, lets the optimizer "
          "widen the gap the heater search starts from, trading cavity size against heater power.", {})],
        [("NOAK baseline: bear cells and 40 C coolant (4.5, 9.6; 2026-12-24). ", {'bold': True}),
         ("The NOAK cost scenario now uses the contractor's v4 (bear) cell model, 2J_SS_bear, instead of the Dec 7 "
          "(bull) model, and sets the powerstick coolant to 40 C through a new optimizer input, "
          "powerstick.cooling_temp_C. FOAK keeps bull and Pilot the fit; both keep the input file's coolant "
          "temperature. The coolant temperature does not enter the cell efficiency.", {})],
        [("Support columns per storage brick (5.4; 2026-12-23). ", {'bold': True}),
         ("The storage block is built of discrete bricks, each resting on two columns, so one column carries at "
          "most half a brick (columns.block_length x block_width / 2; the size is a placeholder) or the w_max "
          "capacity area, whichever is smaller. Each column is then just large enough for its load, round where "
          "it would be narrower than the 230 mm thickness, and its neck is sized by an Euler buckling check "
          "instead of the fixed 135 mm minimum width. Bearing plates are at most the area per column. Smaller "
          "bricks mean more, thinner columns and more column heat loss, since buckling needs a section that "
          "grows only as the square root of the load.", {})],
    ])
    doc.p("Changes in the 2026-12-16 version (2026-12-11 to 2026-12-16):")
    doc.bl([
        [("Gas director option (4.5, 4.7, 9.4, 9.8; 2026-12-15). ", {'bold': True}),
         ("Argon blown across the cell faces to keep carbon off the cells. The stick gets a larger bare area (15%) "
          "and a black 1% curtain gap, a blower per stick runs while it discharges, and the deposit on the cells is "
          "multiplied by an assumed factor. Off by default; the batch deposition setting 'gas_director:<factor>' "
          "turns it on, and the deposition batch now also runs factors 0.1 and 0.01. On the Dec 11 NOAK weekly "
          "design it costs about 4.5 points of RTE and saves nothing, because that design never replaces cells.", {})],
        [("Contractor cells, bull and bear (4.5; 2026-12-11). ", {'bold': True}),
         ("2J_SS_bull (= 2J_SS, the FOAK / NOAK default) is the contractor's Dec 7 model (v3); 2J_SS_bear is her "
          "Dec 9 model (v4): a gray 0.88 emitter, 10% of the above-gap light reflected, a 0.3 V voltage offset and "
          "a fill factor of 0.85. Both are computed from her parameters through the same detailed-balance code. "
          "On the Dec 11 NOAK weekly comparison bear is about 7 points of RTE below bull.", {})],
        [("Maintenance schedule (9.4). ", {'bold': True}),
         ("When cell replacements don't fall on bare-area cleanings (with a gas-director factor), the cleanings "
          "restart at each replacement. Unchanged without the gas director.", {})],
        [("Batch queue, breakeven price and elbow table (9.8; 2026-12-11). ", {'bold': True}),
         ("Several batches can run back to back in one process; finished runs can be re-finished from their logs. "
          "The batch summary gives each mode's elbow design and the breakeven electricity price along its front, "
          "and names cases only by what varies.", {})],
        [("Carbon block (5, 7.1). ", {'bold': True}),
         ("The baseline storage medium is now called the carbon block (input key carbon_block; the old key "
          "graphite is still read). Real graphite parts (liner, heaters, columns) are unchanged.", {})],
        [("Heater surface limit 2700 C (4.6). ", {'bold': True}),
         ("heater.max_temperature raised from 2600 C to 2700 C in the input file (Nate, 2026-12-11, for the 2600 C "
          "block case).", {})],
    ])
    doc.p("Earlier changes (2026-11-25 to 2026-12-10):")
    doc.bl([
        [("Capex, opex and RTE (8, 9.1, 9.4; 2026-12-09). ", {'bold': True}),
         ("Capex is now the installed cost only. Opex is reported on its own: cell replacements and cleanings "
          "(O&M) plus, at an electricity price, the electricity bought to cover the energy lost. The RTE-target "
          "mode minimizes capex + O&M opex. Opex is discounted to a present value (economics.discount_rate, 7% "
          "real by default).", {})],
        [("RTE = conversion only, standing loss apart (8, 9.1, 9.4; 2026-12-10). ", {'bold': True}),
         ("Net RTE counts the heater supply, inverters, cells, the stick's non-cell area and the parasitic loads. "
          "Every insulation and heater-lead loss is the standing loss, reported per day (% of the stored heat, MWh "
          "of grid electricity) and capped by objective.standing_max (batch case key standing_max). On the "
          "2026-12-08 NOAK $25 design: 42.4% vs 40.7% (charge + discharge, 2026-12-09) and 39.1% with every loss "
          "of the weekly cycle (the old definition).", {})],
        [("Deposition switch (4.7, 9.4). ", {'bold': True}),
         ("deposition.surfaces (batch case key deposition) turns the carbon deposit off on the cells only, or on "
          "the whole stick.", {})],
        [("Contractor cell model for FOAK and NOAK (4.5). ", {'bold': True}),
         ("FOAK and NOAK now use the contractor's 2-junction tandem model (2J_SS), tabulated from their "
          "detailed-balance model. It is about 2-3 points below 2J_opt. Fluxes that need cells designed outside "
          "1300-2200 C are infeasible.", {})],
        [("Cell models by cost scenario (4.5). ", {'bold': True}),
         ("FOAK and NOAK now use 2- and 3-junction cells with bandgaps optimized for each design's emitter "
          "temperature (2J_opt, 3J_opt). Their efficiency applies only to light absorbed above the bandgap. Pilot "
          "keeps the fitted efficiency. NOAK was a flat 55 % before.", {})],
        [("Measured graphite emissivity (7.2). ", {'bold': True}),
         ("IG210 isotropic graphite: the measured spectrum on the liner inner face (the emitter the cells see), and "
          "its Planck mean as a gray value on every other graphite surface, heater included. The old linear model "
          "is still selectable.", {})],
        [("RTE-target optimization (9.1, 9.8). ", {'bold': True}),
         ("The main mode is now the lowest capex + O&M opex at a required RTE, with no electricity price. A "
          "heater-lead variable (lead_w), an RTE trim at detailed settings, a maximum-RTE mode for the end of each "
          "curve, capex vs RTE curves and a batch summary report go with it.", {})],
        [("Operating modes and run reuse (9.3, 9.8). ", {'bold': True}),
         ("Batch cases set the cycle, duration and charge time (daily, weekly, monthly); the heaters are sized for "
          "the time actually left to charge; finished runs with the same inputs and model revision are reused.", {})],
        [("Cost scenarios (9.6). ", {'bold': True}),
         ("Pilot, FOAK and NOAK set costs, efficiencies, the cell model and the heater supply voltage.", {})],
        [("Plant and heaters (4.8, 5.1, 9.8). ", {'bold': True}),
         ("Square heater cavities, the heater-lead joint model with passive copper leads, a 2-D plan-view check, "
          "a whole-plant 2-D model for small plants and matched cases.", {})],
    ])
    doc.p("Results from before these changes (NOAK and FOAK in particular) aren't comparable with newer ones.")
    doc.h2('1.4 Conventions')
    doc.bl([
        'Temperatures are in K inside the cell model and in C in the tank model and optimizer outputs; tables say '
        'which.',
        'Cell flux and target flux are thermal: the radiant heat absorbed by the active cells, in W_t/cm2 of active '
        'cell area (W_t = watts thermal). They are not electric power densities: the cells make roughly flux x cell '
        'efficiency in W_e/cm2 (about 5 W_e/cm2 at a 10 W_t/cm2 target and 50% efficiency).',
        "'Screening' and 'detailed' settings refer to the optimizer's fidelity levels (section 9.7).",
        'file.py:line references point at the code version on the title page.',
        f"Sections 2-7 use one base case for their numbers ('the example case'): {ctx.get('case_src', 'the design in the input file')}, "
        "with the fitted cell efficiency (option 1 of section 4.5) whatever cell model the input file picks, so the "
        "numbers in sections 2-7 don't change when the cell model does.",
    ])
    doc.h2('1.5 Terms used in this document')
    doc.table(['term', 'meaning'], [
        ['RTE (net)', "round-trip efficiency, conversion only: electricity sold per cycle after the plant's own "
                      "fans, divided by the electricity that buys the heat the sticks take (no insulation or "
                      "heater-lead loss)"],
        ['standing loss', 'every insulation and heater-lead loss (with the heater supply and fan power they cost), '
                          'per day: % of the stored heat and MWh of grid electricity, design-cycle average'],
        ['RTE_hold', "the net RTE with every loss of the design cycle, standing losses included"],
        ['standby loss', 'grid electricity per day of hold: heat lost at T_max made up by the heaters, floor fans, '
                         'idle heater leads'],
        ['TPV, powerstick', 'thermophotovoltaic: PV cells that convert the infrared light from a hot surface. A '
                            'powerstick is the water-cooled square tube carrying them'],
        ['liner (shield)', 'the thin graphite box around the stick. Its inner face is the emitter the cells see'],
        ['shades, vanes', 'the eight rotating graphite-felt vanes between the block wall and the liner. They throttle '
                          'the radiation to hold the cell flux at the target'],
        ['target flux (cell flux)', 'the radiant heat absorbed per cm2 of active cell (W_t/cm2, thermal, not '
                                    'electric) that the shades hold during a discharge'],
        ['bandgap', "the photon energy a PV cell needs to make electricity. Light at wavelengths longer than the "
                    "bandgap wavelength lambda_g can't be converted"],
        ['emissivity, absorptance', 'how much a surface emits or absorbs compared with a perfect (black) surface; '
                                    'for these opaque surfaces the two are equal'],
        ['spectral, gray', 'spectral: emissivity that changes with wavelength. Gray: one value for all wavelengths '
                           '(it can still change with temperature)'],
        ['Planck mean', 'the spectral emissivity averaged over the blackbody spectrum at a temperature: the gray '
                        'value that emits the same total heat'],
        ['view factor', 'the fraction of the radiation leaving one surface that lands directly on another'],
        ['stick cell, heater cell', 'the 1-D models of one stick and one heater, each with its share of the graphite '
                                    '(section 1.2)'],
        ['T_min, T_max, swing', 'the block temperature at the end of a discharge and at full charge; swing = '
                                'T_max - T_min'],
        ['capex', 'the installed cost of the plant, with soft costs'],
        ['opex', 'costs over the life: O&M (cell replacements and cleanings, with soft costs) plus electricity '
                 '(the energy lost, at the electricity price)'],
        ['lifetime cost', 'capex + opex'],
        ['Pilot, FOAK, NOAK', 'cost scenarios for the 2027 Pilot, the first-of-a-kind plant (2028) and the Nth-of-a-'
                              'kind plant (2034)'],
        ['screening, detailed', 'the coarse model settings used during the search, and the fine ones used to '
                                're-check the best designs'],
        ['RGF, Thermax', "rigid graphite felt (vanes, pad); the tank's board insulation"],
    ], widths=[1.6, 5.5], size=8.5)
    doc.h2('1.6 Document map')
    doc.p('2 Inputs; 3 Geometry and discretization; 4 Component physics (block, radiation, shades, liner, stick and '
          'cells, heater, deposition, heater sizing and current leads); 5 Tank and plant; 6 Transient simulation; '
          '7 Material properties; 8 Plant cycle and example design; 9 Optimizer (objective modes, cost scenarios, '
          'batch runs); 10 Numerical settings; 11 Items to review; Appendix A alternative model options; '
          'Appendix B code map.')


def sec_numerics(doc, rows):
    doc.h1('10. Numerical settings summary')
    doc.p("The numerical settings the model uses, gathered in one place from the sections above: how finely "
          "space and time are divided (mesh and time steps), how many iterations the solvers take and when they "
          "stop (tolerances), the starting guesses, and the limits (clamps) put on values to keep the solvers "
          "stable. Only the settings on the path the model actually uses are listed. The 'where' column points "
          "to the code.")
    doc.table(['area', 'setting', 'value', 'where'], [list(r) for r in rows], widths=[1.2, 2.6, 1.6, 1.7], size=8)


def sec_review(doc):
    doc.h1('11. Items to review')
    doc.p("Every Review note in the document, in order, with the section it's in. A review note marks something "
          "we're unsure of: an assumption we haven't checked, a number with no recorded source, or code that may "
          "not do what its description says. Where we know roughly how much it matters, the note says so. These "
          "are things to look at, not known errors.")
    rows = [[i + 1, sec, txt] for i, (sec, txt) in enumerate(doc.reviews)]
    doc.table(['#', 'section', 'item'], rows, widths=[0.35, 1.6, 5.15], size=8)


CODE_MAP = [
    ('thermal/build.py', 'Builds the stick-cell and heater-cell models from the input file: geometry, mesh, components, '
                         'radiation model wiring, degradation, heater power cap.'),
    ('thermal/components.py', 'Powerstick, storage block (conduction), heater and related component classes.'),
    ('thermal/tinless.py', 'TinlessSimulation: discharge (run_simulation) and charge (run_heating_simulation) '
                           'transients, time stepping, legacy local radiation model.'),
    ('thermal/axial.py', 'Full-height radiation enclosure: AxialRadiation (Newton radiosity solve), '
                         'VaneHybridRadiation (vane positions), LinerTable, LinerBottom.'),
    ('thermal/viewfactors.py', 'Analytic and Monte Carlo view factors, axial mesh, enclosure assembly.'),
    ('thermal/correlations.py', 'Vane geometry and ray tracing (square cavity), vane studies.'),
    ('thermal/properties.py', 'Material properties (graphite incl. the IG210 emissivity models, storage, insulation, '
                              'emissivities, the fitted cell efficiency).'),
    ('thermal/cells.py', 'Cell efficiency models: the fit / flat path, the bandgap-optimized 2J_opt / 3J_opt cells and the '
                         'contractor 2J_SS cells (thermal/ss_tandem.py; bull data/ss_tandem_2J.npz, bear data/ss_tandem_2J_bear.npz) '
                         '(design temperature, two-band table, stick optics, electric power).'),
    ('thermal/deposition.py', 'Carbon deposition on the cells (vapor transport across the liner gap).'),
    ('thermal/gas_curtain.py', 'Gas director (gas curtain) option: stick area fractions, curtain gap, blower power, '
                               'cell-deposit factor (curtain_state).'),
    ('thermal/sizing.py', 'run_discharge, shade-open sizing of T_min and block volume.'),
    ('thermal/layout.py', 'Stick / heater layout patterns (checkerboard, hex6, honeycomb, hex3): feasible (Tier A) '
                          'stick counts below 20 (layout_tier_a.json), round clusters above, heater counts, spacing, '
                          'block walls, hot-zone footprint.'),
    ('thermal/tank.py', 'Plant: hot-zone layout, tank, insulation losses, columns, floor cooling, foundation, costs, '
                        'per-cell roof / floor loss sink.'),
    ('thermal/heater.py', 'Heater element sizing (graphite tube from power, voltage and resistivity), element mass.'),
    ('thermal/heater_leads.py', 'Heater current leads: material library, 1-D lead model, lifetime cost, lead '
                                'optimizer, lead table (build + interpolation), full lead optimization of a design.'),
    ('thermal/lead_compare.py', 'Lead comparison report (copper / stainless, passive / water-cooled, connected / '
                                'disconnected) for one design.'),
    ('thermal/cycle.py', 'Full charge-hold-discharge cycle, energy ledger, layout and cycle plots.'),
    ('thermal/optimize.py', 'Design variables, evaluation pipeline, objective modes, differential evolution, run log, '
                            'MODEL_REV.'),
    ('thermal/cost_scenarios.py', 'Pilot / FOAK / NOAK cost, efficiency, cell-model and heater-voltage overrides.'),
    ('thermal/batch.py', 'Batch runs: cases, operating modes, lead tables, seeding, verify, run reuse, the per-case '
                         'pipeline.'),
    ('thermal/rte_target.py', 'RTE trim of a min_capex optimum at detailed settings.'),
    ('thermal/rte_curve.py', 'Capex vs RTE curves from RTE-target runs.'),
    ('thermal/batch_report.py', 'Batch summary report (Word).'),
    ('thermal/matched.py', "Matched case: a plant built from another run's optimum."),
    ('thermal/plan2d.py', '2-D plan-view conduction of one repeating layout cell over a full cycle.'),
    ('thermal/plant2d.py', '2-D plan-view model of a whole small plant (edge effects).'),
    ('thermal/report.py', 'Run report (Word) of an optimizer run.'),
    ('thermal/docs*.py', 'This document (docs_params.py: the parameter table of Appendix C).'),
]


def build_docs(path, base_cfg, opt, yaml_path=None, example_dir=None, cy=None, top=None,
               verbose=True, run_example_design=True, lead_detail=None):
    """Write the model documentation to `path` (.docx). example_dir: optimizer run whose best
    design is re-run as the example (default: the latest run in opt_runs/); pass cy / top to
    reuse an example already run; run_example_design=False skips it (quick check). base_cfg: the model or
    optimizer input file config (see doc_config); yaml_path: its file (None: guessed from it). lead_detail:
    heater_leads.lead_for_design result for the example lead figure (else a lead-table point). -> path"""
    import importlib
    from . import docs_secA, docs_secB, docs_secC, docs_secD, docs_secE, docs_secF
    for mod in (docs_secA, docs_secF, docs_secB, docs_secC, docs_secD, docs_secE):
        importlib.reload(mod)
    say = print if verbose else (lambda *a, **k: None)
    if cy is None and run_example_design:
        example_dir = example_dir or latest_run()
        if example_dir:
            say(f"example: best design of {example_dir}, detailed settings ...", flush=True)
            top, cy = run_example(base_cfg, opt, example_dir)
    doc_cfg, case_src = doc_config(base_cfg, opt, top)
    if yaml_path is None:
        from . import optimize as O
        yaml_path = ('tinless_model_input.yaml' if O.design_from_cfg(base_cfg) is not None
                     else 'tinless_optim_input.yaml')
    ctx = dict(base_cfg=doc_cfg, opt=opt, yaml_path=yaml_path, cy=cy, top=top, example_dir=example_dir, case_src=case_src,
               lead_detail=lead_detail)
    doc = Doc()
    now = _dt.datetime.now().strftime('%Y-%m-%d')
    doc.title('Tinless thermal battery: system model documentation',
              f"Generated {now} from the code ({_git()}) and {yaml_path}. For review: please comment directly in "
              f"the document.")
    doc.toc()
    doc.page_break()
    numerics = []
    sec_overview(doc, ctx)
    say('sections 2-4 ...', flush=True)
    numerics += docs_secA.sec_inputs_geometry(doc, ctx) or []          # 2, 3, 4.1
    numerics += docs_secB.sec_radiation(doc, ctx) or []                # 4.2 - 4.4
    numerics += docs_secA.sec_stick(doc, ctx) or []                    # 4.5
    numerics += docs_secC.sec_heater_deposition(doc, ctx) or []        # 4.6, 4.7
    numerics += docs_secE.sec_heater_leads(doc, ctx) or []             # 4.8
    say('section 5 ...', flush=True)
    numerics += docs_secD.sec_tank(doc, ctx) or []                     # 5
    say('section 6 ...', flush=True)
    numerics += docs_secC.sec_transient(doc, ctx) or []                # 6
    say('section 7 ...', flush=True)
    numerics += docs_secA.sec_properties(doc, ctx) or []               # 7
    if cy is not None:
        sec_cycle(doc, cy, top, opt)                                   # 8
    else:
        doc.h1('8. Plant cycle and example design')
        doc.p('No example design was run for this build.')
    sec_optimizer(doc, opt)                                            # 9
    sec_numerics(doc, numerics)                                        # 10
    sec_review(doc)                                                    # 11
    doc.h1('Appendix A. Alternative model options')
    doc.p('The code keeps some older or alternative models that the current input-file settings switch off. They are '
          'listed here, with the setting that selects them, so a reader knows they exist and that the results '
          "above don't use them.")
    for mod in (docs_secA, docs_secB, docs_secC, docs_secD):
        f = getattr(mod, 'alternatives', None)
        if f:
            f(doc, ctx)
    doc.h1('Appendix B. Code map')
    doc.table(['file', 'contents'], [list(r) for r in CODE_MAP], widths=[1.8, 5.3])
    from . import docs_params
    importlib.reload(docs_params)
    docs_params.sec_parameters(doc, ctx)                               # Appendix C
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    doc.save(path)
    say(f"written {path} ({len(doc.reviews)} review items)")
    return path
