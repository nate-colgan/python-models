"""Model documentation: section 4.8 -- heater sizing, the heater element, the heater current
leads (1-D model, lifetime cost, optimizer), the lead table and how leads enter the plant model.

Numbers are read from the code (thermal/heater.py, thermal/heater_leads.py, thermal/optimize.py),
the input file (ctx['base_cfg']), the optimizer settings (ctx['opt']) and, when the run uses one, the
lead table, when the document is built. file:line references follow the code.
"""
import math
import os

import numpy as np

from .docs_base import flowchart, DIM

C2K = 273.15
_SRC = {}
_FIG = {'n': 0}


def _ref(fname, pat, nth=1):
    """'fname:line' of the nth line of thermal/fname containing pat (live from the source)."""
    if fname not in _SRC:
        try:
            _SRC[fname] = open(os.path.join(os.path.dirname(__file__), fname), encoding='utf-8').read().splitlines()
        except OSError:
            _SRC[fname] = []
    k = 0
    for i, line in enumerate(_SRC[fname]):
        if pat in line:
            k += 1
            if k == nth:
                return f"{fname}:{i + 1}"
    return fname


def _figname():
    _FIG['n'] += 1
    return f"Figure 4.8.{_FIG['n']}"


def _example_lead(ctx):
    """(lead ctx, evaluated lead, label) for the figure: ctx['lead_detail'] (full optimization of
    the run's top design) if given, else the lead-table point nearest the example design (or the
    middle of the grid), re-evaluated from its stored geometry. None if neither is available."""
    from . import heater_leads as HL
    from . import optimize as O
    det = ctx.get('lead_detail')
    if det and det.get('res', {}).get('ok'):
        return det['ctx'], det['res'], (f"full lead optimization of design #{det.get('rank', 0) + 1} of the run "
                                        f"(lead-detail cell)")
    lt = O.lead_table(ctx['opt'])
    if lt is None:
        return None
    try:
        g, tab = lt.data['grid'], O.merge(HL.TABLE_DEFAULTS, lt.data.get('table') or {})
        top = ctx.get('top')
        t_top = top['design']['t_top'] if top else float(np.median(g['t_top']))
        T_max = top['design']['T_max_C'] if top else float(np.median(g['T_max_C']))
        pick = lambda vals, v: min(vals, key=lambda a: abs(a - v))
        I_kA, t, T = g['I_kA'][-1], pick(g['t_top'], t_top), pick(g['T_max_C'], T_max)
        row = next(r for r in lt.data['rows'] if (r['I_kA'], r['t_top'], r['T_max_C']) == (I_kA, t, T))
        if not row.get('ok'):
            return None
        cfg, opt = ctx['base_cfg'], ctx['opt']
        V = float(O.supply_voltage(cfg, O.apply_scenario(O.merge(O.OPT_DEFAULTS, opt))) or 60.0)
        swing = tab['swing'] or O.merge(O.OPT_DEFAULTS, opt)['sizing']['swing_guess']
        li = dict(design=None, P_heater=I_kA * 1e3 * V, voltage=V, L=t, T_ins_hot=T + C2K,
                  T_idle=T + C2K - swing / 2, idle_break_after=tab['idle_break_after'])
        lc = HL.lead_context(cfg, opt, li)
        d = row['d']
        lead = dict(mats=row['zones'], lens=row['lens'], d=d, d_joint=[min(d[j], d[j + 1]) for j in range(len(d) - 1)],
                    cooled=tab['cooled'], taper_deg=lc['li']['taper_deg'])
        res = HL.evaluate(lc, lead)
        if not res.get('ok'):
            return None
        return lc, res, f"lead-table point I = {I_kA:g} kA, t_top = {t:g} m, block T_max = {T:.0f} C"
    except Exception as e:                            # the figure is optional
        print(f"[docs] example lead not available ({type(e).__name__}: {e})")
        return None


def sec_heater_leads(doc, ctx):
    from . import heater as H
    from . import heater_leads as HL
    from . import optimize as O
    cfg, opt = ctx['base_cfg'], ctx['opt']
    h = cfg['heater']
    st = cfg['storage']
    Hb = float(st.get('block_height') or st['L'])
    T_min = float(st['T_min'])
    el = H.element(h, Hb, T_min)
    li = HL.LEAD_DEFAULTS
    lt = O.lead_table(opt)
    g = opt['geometry']
    fid = opt['fidelity']
    _FIG['n'] = 0
    rows = []

    doc.h2('4.8 Heater sizing, element and current leads')
    doc.p("Section 4.6 describes how a heater of a given power heats the block. This section covers how we size "
          "that power, the heating element, and the current leads that carry power to the element, and how their "
          "cost and losses enter the plant model. For every design the optimizer evaluates, the steps are:")
    doc.nl([
        'Heater search (optimizer): find the smallest heater power that charges the block within the target '
        'charge time, charge_hr, with the heater cavity (the hole in the block the heater sits in) at its minimum '
        'size. The cavity is made bigger only if the maximum allowed power isn\'t enough.',
        'Element: a graphite tube, sized so the supply voltage V (a design variable) drives that power P through it '
        '(thermal/heater.py). This sets the heater current I = P / V.',
        'Current leads: each heater has two (supply and return). They carry I from the top of the element up through '
        'the roof insulation (Thermax board, thickness t_top) to the deck. Each lead is graphite, then tungsten, then '
        'copper, joined end to end. The copper is passive (not water-cooled along its length): a water-cooled '
        'terminal clamp at the top face of the insulation holds its end cool (thermal/heater_leads.py). A copper '
        'section water-cooled along its length is an option, costed at cooling_cost_per_heater. We optimize each '
        'lead\'s shape for the lowest lifetime cost (purchase cost plus the cost of its energy losses).',
        'Plant: we don\'t optimize leads for each design, because that is too slow. Instead, a lead table of optimal '
        'leads is built once per optimizer session, with that session\'s costs. Each design reads its leads\' cost, '
        'Joule heat (resistive I^2 R heating), heat drawn from the storage and heat rejected to cooling from the '
        'table, interpolated at its current, t_top and block T_max. These go into the capex, the energy ledger, '
        'the RTE (round-trip efficiency) and the optimizer objective.',
    ])
    fig = flowchart({
        'a': (3.6, 5.4, 'Design: block, T_min / T_max, t_top\n(after shade-open sizing)', 'io'),
        'b': (3.6, 4.2, 'Heater search: power P (+ cavity) for charge_hr\n(charge runs, element resized per P)', 'loop'),
        'c': (3.6, 3.0, 'Element: tube D, wall, R = V^2 / P;  I = P / V', 'proc'),
        'd': (3.6, 1.8, 'Lead table: per-lead cost + loss powers\nat (I, t_top, T_max)', 'proc'),
        'e': (3.6, 0.6, 'Plant: capex lines, energy ledger, RTE, objective', 'out'),
        't': (7.0, 1.8, 'Lead table, built before the run:\noptimal leads on t_top x T_max x I\n'
                        '(1-D lead model + DE per point)', 'loop'),
    }, [('a', 'b'), ('b', 'c'), ('c', 'd'), ('d', 'e'), ('t', 'd')], size=(8.6, 6.0))
    doc.fig(fig, 'Heater and lead sizing for one design, and the lead table built before the run.', width=5.4,
            name=_figname())

    # ------------------------------------------------------------------ heater search
    doc.h3('Heater power and cavity (optimizer heater search)')
    doc.p("The heater search sizes the heater for a block that is already sized (by the shade-open sizing). It "
          "tries a heater power and cavity, simulates a charge with the heater cell model (section 6.6), and "
          "adjusts. Each charge run stops at 1.5 x the target charge time charge_hr = "
          f"{opt['charge_hr']:g} h (", ("optimize.heater_search", {'mono': True}),
          f", {_ref('optimize.py', 'def heater_search')}). A rejected design gets a violation, a number that says how "
          "far it is from feasible, so the optimizer can steer away from it. The steps:")
    doc.nl([
        f"Reject the design if the heater's temperature limit, max_temperature ({h['max_temperature'] - C2K:.0f} C), "
        "isn't above the block T_max + 1 K. The heater has to be hotter than the block to heat it. "
        "Violation = (T_max + 1 - T_h,max) / 100.",
        "Power cap: P_cap = max_power_per_m x H_block, where H_block is the block height (or heater.max_power if "
        "set). The fastest possible charge at P_cap takes E_block / P_cap, where E_block = rho cp V (T_max - T_min) "
        "is the heat the block stores (density and specific heat taken at T_max). If even that takes longer than "
        "charge_hr, reject. Violation = t / charge_hr - 1.",
        f"Charge at P_cap with the smallest cavity: a square of side 2 (element radius + minimum heater gap), so "
        f"the gap is measured at the middle of each face. The 1-D heater cell is round, so it uses a circle with the "
        f"same perimeter, radius 4 (r_h + gap) / pi. The gap is "
        + (f"fixed by geometry.heater_min_gap at {g['heater_min_gap']} m" if g.get('heater_min_gap') is not None else
           f"the larger of a mechanical clearance, heater_gap_mech = {(g.get('heater_gap_mech') or 0.0) * 1e3:.0f} mm "
           "(thermal expansion, bowing of the long tube, installation), and the arcing clearance for the heater "
           f"supply voltage, V / {g.get('heater_arc_V_per_in', 7.5):g} V/in"
           + (" (1000 V/in: arcing effectively off, so the mechanical clearance sets the gap up to about 1000 V; "
              "Nate 2026-12-22, to find the best voltage without the arcing limit; it was 7.5 V/in, 60 V -> 203 mm)"
              if g.get('heater_arc_V_per_in', 7.5) >= 1000 else '')
           + f": {O.heater_gap(opt, O.case_cfg(cfg, opt)) * 1e3:.0f} mm at {O.supply_voltage(cfg, opt):g} V. "
           "The supply voltage is a design variable, heater_V (below)")
        + f". If this charge meets charge_hr, we cut the power to the smallest that still meets it. That is a "
        f"bisection between E_block / charge_hr and P_cap, splitting each interval at the geometric mean, until "
        f"the two ends are within a ratio of 1 + heater_ar_tol ({fid['heater_ar_tol']} in screening, "
        f"{O.DETAILED['heater_ar_tol']} in detailed runs). The element and the smallest cavity are re-sized for "
        "every power tried, so each charge run uses the element that power needs.",
        "If not, keep P_cap and grow the cavity. The cavity size is set by area_ratio (in the code this is the "
        "cavity's equivalent radius over the element radius). Multiply it by 1.6 per try, up to 8 tries, until "
        "the charge meets charge_hr, then bisect it to the same tolerance. A bigger cavity spreads the power over "
        "more block wall, which lowers the temperature difference between the wall and the block interior, so "
        "the heater stays below its limit longer.",
        "If no cavity size meets charge_hr, reject. Violation = t_charge / charge_hr - 1.",
    ])
    doc.p("The design keeps the heater power and cavity found. The heater power supply, the grid interconnect and "
          "the element are costed on that power.")

    # ------------------------------------------------------------------ element
    doc.h3('Heater element')
    t_mx = h.get('wall_max')
    doc.p(f"The element is a graphite tube with outer diameter D and wall thickness t "
          f"({_ref('heater.py', 'def element')}). We pick its cross-section so that the DC supply voltage V drives "
          "the heater power P through it. Graphite's electrical resistivity changes with temperature, so we size "
          "the tube at the highest resistivity over its operating range. That way the supply can always deliver P; "
          "where the graphite conducts better, the supply turns the voltage down. "
          + (f"Small tubes keep a fixed wall-to-diameter ratio w; tubes larger than wall_max / w = "
             f"{t_mx / h['wall_ratio'] * 1e3:.0f} mm get a fixed {t_mx * 1e3:g} mm wall (Nate 2026-12-22), so a "
             "large element is a thin-walled tube with the most radiating surface for its cross-section. The two "
             "rules meet at that diameter."
             if t_mx else "The wall is a fixed fraction w of the diameter."))
    doc.eq(r'R = \frac{V^2}{P},\qquad R = \frac{\rho_e\,n_{leg}^2\,H}{A},\qquad A = \pi t\,(D - t),\qquad '
           r't = \min(w D,\ t_{max})\quad\Rightarrow\quad D = \sqrt{\frac{A}{\pi\,w(1-w)}}\ \ (t = wD)'
           r'\quad\mathrm{or}\quad D = \frac{A}{\pi t_{max}} + t_{max},\qquad I = \frac{P}{V}',
           where='R: element resistance [ohm]; H: heated length [m] = block height; A: tube cross-section [m2]; '
                 'w: wall thickness / outer diameter (heater.wall_ratio); t_max: fixed wall of large tubes '
                 '(heater.wall_max; none = w at every size); n_leg: number of strips in series (the '
                 'tube is slit lengthwise; 1 = current goes down the tube and back through a separate return, '
                 '2 = U-element with both terminals on top; each strip has A / n_leg, so R goes as n_leg^2); '
                 'rho_e: electrical resistivity [ohm m], the maximum of properties.heater_graphite_resistivity over '
                 '[T_min, max_temperature] (Mersen 2020 data up to 2002 C, extrapolated above); I: heater current [A].')
    if el['type'] == 'tube':
        doc.table(['quantity', 'example-case heater at its power cap', 'note'], [
            ['power', f"{el['P'] / 1e3:,.0f} kW", f"max_power_per_m {h['max_power_per_m'] / 1e3:.0f} kW/m x H {Hb:g} m"],
            ['voltage / current', f"{el['V']:g} V / {el['I'] / 1e3:,.2f} kA", 'heater.voltage; I = P / V'],
            ['resistivity used', f"{el['rho_e'] * 1e6:.2f} uOhm m", 'highest over the operating range'],
            ['element', H.describe(el), f"wall_ratio {h.get('wall_ratio')}"
             + (f", wall_max {h['wall_max'] * 1e3:g} mm" if h.get('wall_max') else '') + f", legs {el.get('legs', 1)}"],
            ['cross-section', f"{el['A_cross'] * 1e4:.1f} cm2", f"density {el['density']:g} kg/m3"],
        ], widths=[1.4, 2.6, 3.1])
    doc.p("Cost: element graphite mass = A x length x density, at heater_graphite_per_kg (by default the price of "
          "iso-molded graphite), plus heater_fixed per heater. When the heater leads are modeled (optimizer input "
          "leads.table set), the element length is the block height only, because the leads carry the current "
          "through the roof insulation. Without them, the element is assumed to continue up through the roof "
          "insulation (length H_block + t_top). That is the older assumption, and it doesn't count the element's "
          "heat conduction and Joule losses in the insulation.")
    doc.p("Why the heater current matters: lead cost and losses go roughly with the current I. So for a given "
          "power, a higher supply voltage means a lower current and proportionally cheaper, lower-loss leads (and a "
          "thinner, higher-resistance element). This is why the lead table is stored per ampere (below).")
    doc.p("Supply voltage as a design variable (Nate 2026-12-22). The optimizer picks the voltage, heater_V "
          "(60-1000 V), with the rest of the design; the cost-scenario voltages (Pilot 60, FOAK 80, NOAK 100 V) only "
          "fill in designs logged without it. A higher voltage lowers the current, so the leads get cheaper and lose "
          "less, and the element cross-section falls as 1 / V^2. With the fixed wall of large tubes, the outer "
          "diameter falls with the cross-section, so the element has less radiating surface and runs hotter for the "
          "same power. Once it reaches max_temperature it can't deliver its power, and the heater search grows the "
          "cavity (or the design fails the charge time). A smaller element also shrinks the minimum cavity, which "
          "saves graphite, hot-zone area and tank. So the best voltage is near where the element starts to limit "
          "the charge. Example, a 584 kW, 10 m element with the 5 mm wall: 100 V -> about 630 mm OD, 150 V -> "
          "280 mm, 200 V -> 160 mm, 300 V -> 74 mm.")
    doc.p("Heater gap as a design variable (optional, heater_gap, 25-600 mm). The heater search above starts "
          "from the smallest cavity and only then cuts the power. With the arcing gap gone that cavity is tight: "
          "the cavity wall runs hot, the element reaches its limit, and the power stays high. A wider gap costs "
          "cavity area but lets the power come down, and the power is the larger cost (heater supply and grid "
          "connection). So the optimizer picks the gap the search starts from; the search still never goes below "
          "the minimum clearance. Example, the 2026-12-11 NOAK optimum re-evaluated at 200 V: 25 mm gap -> "
          "527 kW per heater and $90.1M capex; 100 mm -> 406 kW, $84.2M; 250 mm -> 386 kW, $83.9M.")
    doc.p("Before 2026-12-22 the voltage was set by the cost scenario and the minimum gap grew with it to avoid "
          "arcing (7.5 V/in: 60 V -> 0.20 m, 120 V -> 0.41 m, 180 V -> 0.61 m), with every tube at the 0.1 wall "
          "ratio. The notebook cell heater_voltage re-runs one design at several voltages (element re-sized, leads "
          "re-optimized, plant re-costed). For the pilot $87/MWh optimum (2026-11-25), 120 V beat 60 V by $174k in "
          "the objective (RTE 27.32 % vs. 27.04 %), and 180 V was $66k worse than 60 V: above about 120 V the "
          "arcing gap made the cavities cost more than the cheaper leads saved.")
    doc.review("The arcing limit is effectively off (1000 V/in) to find the best voltage without it. Before using "
               "a high-voltage result, check arcing for argon at the heater's temperature and pressure; graphite at "
               "2700 C emits electrons strongly, so an arc could be sustained at a few tens of volts. The 25 mm "
               "mechanical clearance is an estimate for a long hanging tube. The 5 mm wall of large tubes sets their "
               "diameter: check that a thin, large tube is strong and straight enough.")

    # ------------------------------------------------------------------ hairpin
    hp = H.HAIRPIN_DEFAULTS
    doc.h3('Hairpin element (option)')
    doc.p("Optimizer input heater.type 'hairpin' (Nate 2026-12-24; the default stays 'tube'). The element is two "
          "round graphite tubes, the legs, hanging straight down from the two current leads and running the block "
          "height. A CFC (carbon-fiber-reinforced carbon) bus bar joins them at the bottom. CFC expands very little "
          "in-plane as it heats, so the leg pitch, and the leads above the legs, stay aligned. The current goes down "
          f"one leg, across the bar and up the other ({_ref('heater.py', 'def _hairpin')}).")
    doc.eq(r'R = \frac{V^2}{P} = \frac{\rho_e\,2H}{a} + R_{bus},\qquad p = \max(D, D_{lead}) + s,\qquad '
           r'a_{cav} = p + D + 2g,\quad b_{cav} = D + 2g,\qquad b_{bus}^3 = \frac{\rho_{bus}\,a\,\pi D}{4\,\rho_e}',
           where='a: one leg\'s cross-section [m2], sized with the same wall rule as the tube; since the current '
                 'runs down and back up, each leg needs about twice the cross-section of a single tube at the same '
                 'voltage and power; R_bus: the bus bar\'s resistance (the legs are sized for R - R_bus, by fixed '
                 'point); p: leg pitch (center to center); D: leg outer diameter; D_lead: the hot-end diameter of the '
                 'heater lead at this current (from the run\'s lead table); s: clearance between the legs; g: gap '
                 'from a leg to the cavity wall; a_cav x b_cav: the rectangular cavity; b_bus: the bus bar\'s '
                 f'square side (at least {hp["bus_t_min"] * 1e3:g} mm), its length is p + D.')
    doc.bl([
        "Spacing. The supply is center-tapped to the grounded block (+V/2 and -V/2), so each leg is at most V / 2 "
        "from the cavity wall: g = max(mechanical gap, (V / 2) / E), E the arcing field "
        "(geometry.heater_arc_V_per_in). The two legs are the full V apart at the top: s = max(mechanical gap, "
        "V / E). The leads hang straight above the legs, so the wider of the leg and the lead sets the pitch.",
        "Bus bar. Sized so its surface power density is no more than the legs', so it runs no hotter than they "
        "do (the rule above, at the room-temperature in-plane resistivity). Its resistance is part of R.",
        f"CFC values: in-plane resistivity {hp['bus_rho_e'] * 1e6:g} uOhm m and density {hp['bus_density']:g} "
        "kg/m3 (supplier data sheets, Ceramaterials). Price costs.cfc_per_kg, $300/kg (US retail plate prices "
        "found online; the assumptions workbook has only a $1000/m2 liner-floor placeholder with no thickness). "
        "Chinese volume listings are $13-40/kg.",
        "Cost per heater: heater_fixed + graphite of both legs (2 a x length x density, at heater_graphite_per_kg) "
        "+ bus bar mass x cfc_per_kg (heater cost part cfc_bus).",
        "1-D heater cell. One cylinder of radius D (1 - F_ll) stands in for the two legs: their radiating area "
        "less the share they exchange with each other (F_ll, the view factor between two long parallel "
        "cylinders). The cavity is its perimeter-equivalent circle, a_cav + b_cav = pi r_hc.",
        "Run records add heater_cavity_a, heater_cavity_b, heater_cavity_gap, cavity_rot and heater_cavity_rot, "
        "and the element carries the pitch, the leg clearance, the lead diameter, F_ll and the bus bar size, "
        "resistance, power and mass.",
    ])
    doc.p("Example (the 2026-12-22 NOAK $25/MWh optimum, hex6, re-evaluated with a 100 mm heater gap and "
          "everything else as logged): 2 legs of 50 mm OD x 5 mm wall at 135 mm pitch (lead hot end about 110 mm "
          "+ 25 mm clearance), F_ll 0.06; bus bar 43 mm square x 185 mm, 0.5 kg, 2.3 kW; cavity 385 x 250 mm. "
          "The objective came out about the same as the tube's (within 0.1 %), with about a third less heater-"
          "cavity plan area.")
    doc.review("Hairpin caveats. (1) CFC temperature: Ceramaterials rates its CFC to 2200 C in inert gas, but the "
               "bus bar sits at about the heater temperature, up to heater.max_temperature (2700 C). It needs a grade "
               "graphitized above its service temperature; Nate is asking suppliers. (2) The bus bar resistivity is "
               "held at the room-temperature in-plane value; the bar is about 0.7 % of the heater resistance, so "
               "the effect is small. (3) The 1-D equivalent cylinder overstates the legs' surface resistance by "
               "1 / (1 - F_ll), about 6 %: conservative, the legs run slightly hotter in the model. (4) For a "
               "particulate bed (petcoke) the wall plate takes the rectangle as a square of its long side "
               "(conservative); the carbon block is not affected. (5) The tube has no return conductor in the "
               "model (its current returns through a separate path that isn't costed or sized), so tube-vs-hairpin "
               "comparisons flatter the tube.")

    # ------------------------------------------------------------------ lead geometry
    doc.h3('Current leads: geometry')
    doc.p(f"Each heater has n_leads = {li['n_leads']} leads (optimizer input leads.n_per_heater). A lead starts at "
          "the element, at the bottom face of the roof Thermax (x = 0), and runs up through the insulation to the "
          "terminal on the deck at its top face (x = L = t_top). A lead is made of up to four material zones joined "
          "end to end, hottest first. Each zone is a solid round bar. The system uses graphite / tungsten / copper ("
          + ' / '.join(HL.TABLE_DEFAULTS['zones']) + " in the lead table). The rules on its shape:")
    doc.bl([
        f"Each zone has a body diameter D_i (its largest diameter) between d_bounds {li['d_bounds']} m, and is at "
        f"least min_zone_len = {li['min_zone_len']} m long. In the lead table the diameter bounds are scaled by "
        f"sqrt(I / {HL.TABLE_DEFAULTS['I_ref_kA']:g} kA), because the optimal diameters go roughly as sqrt(I).",
        "No necks: the two bars at a joint meet at one contact diameter, the smaller of their two body diameters. "
        f"From the joint, the bigger bar widens to its body diameter with a cone of half-angle at most taper_deg = "
        f"{li['taper_deg']:g} deg from the axis (heater_leads.lead_profile). Without this rule the optimizer picked "
        "very different diameters on the two sides of a joint, which can't be built.",
        f"Each lead sits in a hole (bore) through the Thermax, with a {li['gap'] * 1e3:.0f} mm argon gap all round.",
        "Minimum bar diameter per material (d_min): tungsten "
        f"{HL.MATERIALS['tungsten'].get('d_min', 0) * 1e3:.0f} mm. A zone next to a minimum-diameter bar is at "
        "least that diameter too, because it holds the socket the bar fits into, and the joint keeps that diameter.",
        "Joints: the thinner bar fits into the other (threaded, clamped, or a louver-band plug-in, i.e. a socket "
        "lined with sprung contact strips) to a depth of depth_D x its diameter. The contact area is then "
        "A_c = pi D_j x depth_D D_j, where D_j is the joint diameter. Each material pair has a specific contact "
        "resistance r_c (contact resistance x area, set in contacts), so the joint resistance is R_c = r_c / A_c, "
        "and its Joule heat I^2 R_c is put in at the joint. " + '; '.join(
            f"{k}: {v.get('r_fixed', 0):g} micro-ohm cm2 fixed, {v.get('r_actuated', 0):g} actuated, depth "
            f"{v.get('depth_D', 1.5):g} D" for k, v in li['contacts'].items())
        + ". 'Fixed' is a permanent joint, 'actuated' is one that opens and closes (the idle disconnect below). "
        "Graphite and tungsten form a tungsten carbide (WC) bond, so r_c ~ 0. We neglect the thermal resistance of "
        "the joints. By the Wiedemann-Franz law (a metal's thermal conductance follows from its electrical "
        "conductance), these contacts conduct more than 10 W/K, against about 0.1 W/K for a meter of bar.",
        "Optional idle disconnect (idle_break_after = a material name): the joint on the cold side of that zone "
        "opens while the heater is off (hold and discharge), so the lead conducts less heat out of the storage, "
        "and closes for charging. The lead table uses the "
        f"{HL.TABLE_DEFAULTS['idle_break_after']} / copper joint: a louver-band plug-in with the actuated "
        f"contact resistance, kept below break_T_max = {li['break_T_max'] - C2K:.0f} C. That limit applies at "
        "the joint while it is closed, and on the cold socket face while it is open. The pulled-out pin heats up "
        "while the joint is open and is still hot when it plugs back in. We don't model that transient.",
    ])
    doc.review("Heater leads: with the W-Cu joint held at 150 C, the pulled-out tungsten pin gets well over "
               "1000 C while the joint is open (idle). It then plugs back into the 150 C louver band at the start "
               "of each charge. Check that the louver band survives this, or add a cool-down step or use a "
               "different disconnect.")

    # ------------------------------------------------------------------ lead thermal model
    doc.h3('Current leads: 1-D thermal model')
    doc.p("We model the lead as one-dimensional: temperature varies only along its length x. It is in steady "
          "state: heat conducted along the bar balances the Joule heat generated in it and the heat it exchanges "
          f"with the insulation around it (heater_leads.solve_state, {_ref('heater_leads.py', 'def solve_state')}):")
    doc.eq(r'\frac{d}{dx}\left(k(T)\,A(x)\,\frac{dT}{dx}\right) + \frac{I^2\,\rho_e(T)}{A(x)} - q_{ex}(x) = 0',
           where='k: thermal conductivity [W/m-K]; rho_e: electrical resistivity [ohm m], both per material (table '
                 'below); A(x) = pi D(x)^2 / 4: bar cross-section from the zone profile [m2]; I: lead current [A]; '
                 'q_ex: heat from the lead into the insulation per meter of lead [W/m].')
    doc.p("Heat exchange with the insulation has two steps in series. First, the heat crosses the argon gap to "
          "the bore wall (at temperature T_b), by gas conduction and by radiation between two concentric "
          "cylinders. Then it conducts radially out through the Thermax to a radius r_far = "
          f"{li['r_far']} m, where we assume the Thermax is at its undisturbed temperature T_w(x), i.e. what it "
          "would be with no lead in it:")
    doc.eq(r'q_{gap} = \frac{2\pi k_{Ar}}{\ln(r_b/r)}(T - T_b) + \frac{2\pi r\,\sigma\,(T^4 - T_b^4)}'
           r'{1/\varepsilon + (r/r_b)(1/\varepsilon_w - 1)},\qquad '
           r'q_{ins} = \frac{2\pi k_{tx}}{\ln(r_{far}/r_b)}(T_b - T_w),\qquad q_{ex} = q_{gap} = q_{ins}',
           where=f"T: lead surface temperature; r = D / 2: lead radius; r_b = r + gap: bore radius; k_Ar = 0.0177 "
                 f"(T / 300)^0.73 W/m-K: argon conductivity at the film temperature (the mean of the two surfaces); "
                 f"sigma: Stefan-Boltzmann constant; eps: emissivity of the lead material; eps_w = {li['eps_wall']}: "
                 "emissivity of the Thermax bore; k_tx: Thermax conductivity at the mean of T_b and T_w. The two "
                 "steps must carry the same heat, so T_b is found by repeated substitution (fixed-point iteration) "
                 "inside the solve.")
    doc.p("Undisturbed Thermax temperature. The Thermax conductivity rises with temperature as k = K0 exp(B T_C), "
          "with T_C in C (properties.thermax_tcx). Through a flat slab with both faces held at fixed temperatures, "
          "the heat flux is the same at every depth. Then phi = int k dT (the Kirchhoff transform, which turns "
          "conduction with a varying k into a linear problem) is linear in x. For this k, that means exp(B T_w) is "
          "linear in x:")
    doc.eq(r'T_w(x) = \frac{1}{B}\ln\left(e_h + (e_c - e_h)\,\frac{x}{L}\right),\qquad e = e^{B\,T_C}\ '
           r'\mathrm{at\ the\ hot\ (bottom)\ and\ cold\ (top)\ faces}',
           where=f"L = t_top: Thermax thickness; the bottom face is at the block T_max (T_ins_hot), the top face at "
                 f"T_ins_cold = {li['T_ins_cold'] - C2K:.0f} C. The profile is hotter than a straight line over most "
                 "of the thickness, because k rises steeply with T: the hot part conducts well, so most of the "
                 "temperature drop happens in the cold part.")
    doc.p("We solve the lead in two operating states per cycle and weight them by their hours:")
    doc.table(['state', 'current', 'hot end T(0)', 'Thermax faces', 'hours per cycle'], [
        ['charging', 'rated I = P / V', 'heater max_temperature', 'T_max (bottom) / T_ins_cold (top)', 'charge_hr'],
        ['heater off (hold + discharge)', '0', 'block mean (T_min + T_max) / 2', 'same', 'cycle - charge_hr'],
    ], widths=[1.6, 1.1, 1.6, 1.8, 1.0])
    doc.p("Cold end, passive (the system choice since 2026-11-30): the last zone isn't cooled along its length. "
          "The 1-D solve runs to the top face, where a water-cooled terminal clamp holds T_term = "
          f"{li['T_term'] - C2K:.0f} C. Cold end, cooled (option): the last zone is water-cooled along its length, so "
          f"the solve ends where that zone starts, held at T_cool = {li['T_cool'] - C2K:.0f} C. The cooled zone's own "
          "Joule heat and the heat it picks up from the insulation are added to the heat rejected. An open joint "
          "(idle disconnect) is a thermal conductance in series within its segment: argon conduction across "
          f"break_gap = {li['break_gap'] * 1e3:.0f} mm plus radiation between the two flat faces of the contact area.")
    doc.p(f"Numerics: the lead is split into {li['nodes']} finite-volume segments. Conduction, Joule heat and "
          f"exchange are integrated over {li['sub_pts']} sub-points per segment, because the diameter varies within "
          "a segment. Each iteration linearizes the Joule and exchange terms in T (Newton) and uses k(T) from the "
          "previous iteration (Picard), then solves the resulting tridiagonal system. Temperature changes are "
          "limited to 300 K per iteration. The solve has converged when the largest change is below 1e-3 K (at "
          "most 300 iterations). If the temperature rises more than 1500 K past the materials' limits, the lead is "
          "reported as thermal runaway and is infeasible. That means there is no steady solution: Joule heating "
          "grows faster with temperature than conduction and exchange can remove it.")
    rows += [
        ['leads', 'lead grid', f"{li['nodes']} segments x {li['sub_pts']} sub-points", _ref('heater_leads.py', "'nodes':")],
        ['leads', 'lead solve', 'Newton (sources) + Picard (k), tol 1e-3 K, max 300 it., step <= 300 K',
         _ref('heater_leads.py', 'def solve_state')],
        ['leads', 'lead optimizer', f"DE popsize {li['de']['popsize']}, maxiter {li['de']['maxiter']}, tol "
                                    f"{li['de']['tol']:g} + Nelder-Mead polish", _ref('heater_leads.py', 'def optimize_leads')],
    ]

    # ------------------------------------------------------------------ energy and cost
    doc.h3('Current leads: energy accounting and lifetime cost')
    doc.p("Where the lead's heat ends up matters: heat lost to the deck is gone, but heat sent down into the "
          "storage stays in the system. Heat the lead puts into the insulation at height x flows partly up to the "
          "deck and partly down to the storage, split by the thermal resistances of the Thermax above and below x. "
          "With k = K0 exp(B T), the fraction going up is exactly w(x) = (T_ins_hot - T_w(x)) / "
          "(T_ins_hot - T_ins_cold). Then, per lead:")
    doc.eq(r'Q_{drain} = Q_{hot} - \int q_{ex}\,(1 - w)\,dx,\qquad Q_{rej} = Q_{end} + Q_{J,cool} + Q_{abs,cool},\qquad '
           r'Q_J + Q_{drain} = Q_{rej} + \int q_{ex}\,w\,dx',
           where='All in W, per lead. Q_hot: heat into the lead from the element at x = 0; Q_drain: net heat drawn '
                 'from the storage (negative while charging if Joule heat flows down into the block; that heat then '
                 'counts as delivered to storage); Q_rej: heat rejected to the cooling water at the cold end (Q_end), '
                 'plus, for a cooled last zone, its Joule heat (Q_J,cool) and the heat it absorbs (Q_abs,cool); '
                 'Q_J: Joule heat in the lead. The last equation is the energy balance, checked in the tests.')
    doc.p("The lifetime cost of one lead adds its purchase cost to the cost of the energy it wastes over the "
          "plant life. Energy is priced without discounting (the system optimizer discounts its opex since "
          "2026-12-09, so in a price run the table slightly overvalues lead losses against lead capex), "
          "cycles_per_year x lifetime_yr cycles at elec_price:")
    doc.eq(r'C_{lead} = (1+f_{soft})\left[\sum_i V_i c_i + C_{joints} + C_{cool} + c_{rej}\,\max(Q_{rej}) + c_{sup}\,Q_{J,ch}\right]'
           r' + p_e N_{cyc}\left[E_J + \frac{E_{drain}}{\eta_{in}} + k_{rej}\,E_{rej}\right]',
           where='f_soft: soft-cost fraction on capex; V_i c_i: zone volume (integral of the profile area) x its '
                 '$/m3; C_joints: joint costs; C_cool: for a water-cooled last zone, the machining of its cooling '
                 'passages, pumping and leak risk, cooling_cost_per_heater / n_leads = '
                 f"${li.get('cooling_cost_per_heater', 0):,.0f} / {li['n_leads']} (0 when passive); c_rej: "
                 'heat_rejection_per_kWth, on the peak rejected heat; c_sup: charge_electrics_per_kW, on the lead\'s '
                 'Joule power while charging (the heater supply must deliver it); p_e: elec_price; N_cyc: cycles over '
                 'the life. Energies per cycle: E_J, Joule heat while charging; E_drain, heat drawn from storage, '
                 'which the heaters must put back at efficiency eta_in; E_rej, rejected heat, times k_rej = '
                 'heat_rejection_kWe_per_kWth (the electricity for fans and pumps).')
    doc.p("Temperature limits: each zone's peak temperature must stay below its material's T_max, and each joint "
          "below the lower T_max of its two materials (the material on the colder side). Every kelvin over adds penalty_per_K = "
          f"${li['penalty_per_K']:,.0f} to the objective. A lead within T_tol = {li['T_tol']} K of a limit still "
          "counts as feasible, because optimal leads sit right on their limits.")

    # ------------------------------------------------------------------ optimizer
    doc.h3('Current leads: optimizer')
    doc.p("For a given set of materials and cold-end type, we search for the lead shape with the lowest lifetime "
          "cost using differential evolution (DE), a population-based global search that needs no gradients "
          f"(heater_leads.optimize_leads, {_ref('heater_leads.py', 'def optimize_leads')}). The variables are "
          "x = [D_1..D_n, f_1..f_(n-1)]: the body diameter of each zone, within d_bounds, and n - 1 length fractions "
          "between 0 and 1. Every zone first gets min_zone_len. Then zone i takes the fraction f_i of the length "
          "still free, and the last zone takes what is left. This way every point in the search box is a valid "
          f"lead. Settings: Sobol (evenly spread) starting points, popsize {li['de']['popsize']}, maxiter "
          f"{li['de']['maxiter']}, tol {li['de']['tol']:g}, seed {li['de']['seed']}, no DE polish. After DE, a "
          "Nelder-Mead (simplex) search within the bounds refines the result, and we keep the better of the two.")
    doc.p("A zone the optimizer leaves at the minimum length probably shouldn't be there at all. So when the "
          f"optimum has zones at min_zone_len (within {li['at_min_tol'] * 1e3:.0f} mm), we re-run the "
          "optimization without each of them, and without all of them (e.g. graphite / copper, tungsten / copper, "
          "graphite only), and repeat on those results. A water-cooled run needs a last zone that can be cooled. "
          f"The cheapest feasible material set wins (heater_leads.optimize_with_skips, "
          f"{_ref('heater_leads.py', 'def optimize_with_skips')}).")

    # ------------------------------------------------------------------ materials
    doc.h3('Lead materials')
    mats = HL.lead_context(cfg, opt, {'design': None})['mats'] if h.get('voltage') else None
    mrows = []
    for name, m0 in HL.MATERIALS.items():
        m = (mats or {}).get(name, m0)
        kk = [float(m['k'](np.array([T]))[0]) for T in (300.0, 1000.0, 2000.0)]
        rr = [float(m['rho_e'](np.array([T]))[0]) * 1e8 for T in (300.0, 1000.0, 2000.0)]
        mrows.append([name, ' / '.join(f"{v:.0f}" for v in kk), ' / '.join(f"{v:.1f}" for v in rr),
                      f"{m['density']:,.0f}", f"{m['T_max'] - C2K:.0f}", f"{m['emissivity']:g}",
                      f"{m['cost_per_m3']:,.0f}" if m.get('cost_per_m3') else 'heater graphite $/kg x density',
                      'yes' if m.get('coolable') else ''])
    doc.table(['material', 'k [W/m-K] 300 / 1000 / 2000 K', 'rho_e [uOhm cm] 300 / 1000 / 2000 K', 'kg/m3',
               'T_max [C]', 'emis.', '$/m3', 'cool-able'], mrows, widths=[0.8, 1.2, 1.3, 0.6, 0.6, 0.5, 1.4, 0.5], size=8)
    doc.p("Sources: graphite resistivity from Mersen 2020 data (properties.heater_graphite_resistivity) and "
          "conductivity from properties.gr_tcx; conductivity of tungsten, molybdenum, copper and aluminum from "
          "Incropera Table A.1; resistivities from Desai et al. 1984 (W), Matula 1979 (Cu) and typical handbook "
          "values (Mo, Al, 304 stainless). Outside a table's temperature range, the value at the nearest end is "
          "used. The notebook's LEAD_INPUTS can override T_max (the temperature limit), cost and emissivity per "
          "material. 'cool-able' marks materials allowed as a water-cooled last zone.")

    # ------------------------------------------------------------------ table
    doc.h3('Lead table (how the system optimizer uses the leads)')
    doc.p("Optimizing the leads takes minutes, so doing it for every design would make the optimizer far slower. "
          "Within one optimizer session the prices, cost scenario, cycle and heater temperature limit are fixed. "
          "Then the optimal lead depends on three things only: the heater current I, the lead length t_top, and "
          "the block T_max (which sets the Thermax hot-face temperature). So we optimize leads once on a grid of "
          "these three and interpolate. A scan over 3 - 12 kA showed the optimal lifetime cost per ampere was flat "
          "within 3.5 %, and the loss terms per ampere within about 20 %. So the table stores per-ampere values at "
          "a few currents. Below a few kA the fixed parts of a lead (joints, the idle disconnect, the terminal "
          "clamp) weigh more per ampere, so with the voltage a design variable (60-1000 V, 2026-12-22) the current "
          "axis runs from 0.2 to 12 kA (it was 4 and 10 kA). Outside the axis the per-ampere value at the edge is "
          "used.")
    tab = O.merge(HL.TABLE_DEFAULTS, (lt.data.get('table') if lt else None) or {})
    doc.bl([
        f"Grid: t_top {tab['t_top']} m x block T_max {[round(v) for v in tab['T_max_C']]} C x I {tab['I_kA']} kA "
        f"({len(tab['t_top']) * len(tab['T_max_C']) * len(tab['I_kA'])} lead optimizations, run in parallel; "
        "about 4.5 min each on 20 workers; with the loss-weight axis 6 times as many).",
        f"Leads: {' / '.join(tab['zones'])}, last zone {'water-cooled' if tab['cooled'] else 'passive'}, "
        + (f"{tab['idle_break_after']} joint open when the heater is off" if tab['idle_break_after'] else 'always connected')
        + ". With the heater off, the lead's hot end is taken at T_max - swing_guess / 2, where swing_guess is an "
        "assumed block temperature swing, because each design's actual T_min isn't known before the run.",
        "When it's built: at the start of every optimizer session, from that session's cost inputs, scenario and "
        "lead inputs (opt_leads cell, REBUILD_LEAD_TABLE = True). It is saved in opt_runs/_lead_tables under a hash "
        "(a fingerprint) of all those inputs and copied into the run folder. Before the run, the run cell checks "
        "that the hash matches the current inputs, so a run can't use a table built for different costs.",
        "Interpolation (heater_leads.LeadTable): each stored quantity is divided by its current, interpolated "
        "linearly in (I, t_top, T_max), then multiplied by the design's current. Designs outside the grid take "
        "the value at its edge and are flagged.",
        "Stored per grid point: lifetime $ (total, capex, energy), material and joint $, Joule power while "
        "charging, heat drawn from storage while charging and while idle, heat rejected while charging and while "
        "idle, peak heat rejected, and energy lost per cycle.",
        f"RTE-target runs (no electricity price, section 9.1): each lead above is optimized using an electricity "
        f"price to value its losses. These runs have no price, so for them the table gets a fourth axis, the loss "
        f"weight w = {HL.LEAD_W_GRID} $/MWh, used in place of the price. w = 0 gives the cheapest lead regardless "
        "of its losses; a higher w gives thicker, lower-loss leads. The design variable lead_w picks each design's "
        "point along that axis (section 9.2). The table takes about 6x as long to build.",
    ])
    if lt is not None:
        doc.p(f"Lead table of this build: {os.path.basename(str(lt.path))}.")
        doc.code(lt.summary())

    # ------------------------------------------------------------------ plant integration
    doc.h3('Leads in the plant model')
    doc.p("Each design reads its per-lead values from the table at its current I = P_heater / V, its t_top and its "
          "T_max, and multiplies by the number of leads in the plant, n = n_per_heater x N, where N is the number "
          f"of heaters (optimize.lead_energies, {_ref('optimize.py', 'def lead_energies')}). The design evaluation "
          "(evaluate_design) and the full-cycle accounting (cycle.run_cycle) both use it. Energies per cycle:")
    doc.eq(r'E_{J} = n\,Q_{J,ch}\,t_{ch},\qquad E_{drain} = n\,(Q_{drain,ch}\,t_{ch} + Q_{drain,off}\,t_{off}),\qquad '
           r'E_{rej} = n\,(Q_{rej,ch}\,t_{ch} + Q_{rej,off}\,t_{off})',
           where='Q: per-lead powers from the table, while charging (ch) and with the heater off (off); t_ch: the '
                 'design\'s charge time; t_off = cycle time - t_ch. The Joule heat E_J is electricity we pay for; '
                 'the heat drained from storage, E_drain, has to be put back by the heaters; the rejected heat E_rej '
                 'is a load on the dry coolers.')
    doc.p("These enter the per-cycle energy accounting of section 9.4, which defines the other terms. Since "
          "2026-12-10 every lead loss is part of the standing loss, not of the RTE: E_drain and E_J add to the AC "
          "electricity bought over the design cycle, E_AC,all (both through the charging efficiency eta_in), and "
          "the fans on the leads' rejected heat, c_rej E_rej,lead, to the standing loss:")
    doc.eq(r'E_{AC,all} \ni \frac{E_{drain} + E_J + P_{drain,idle}\,t_{hold}}{\eta_{in}},\qquad '
           r'E_{stand} \ni c_{rej}\,(E_{rej,lead} + P_{rej,idle}\,t_{hold})')
    doc.p("Here E_drain and E_rej,lead cover the charge and the discharge (t_off = t_dis); the hold adds the idle "
          "terms. So in the RTE-target and maximum-RTE modes the leads count only through the standing-loss cap "
          "(objective.standing_max) and their capex; in the lifetime_cost mode their losses are in the electricity "
          "opex. The lead table itself is still built weighting the idle state by cycle - charge_hr hours.")
    doc.p("The other places the leads show up:")
    doc.bl([
        "Capex: a 'heater leads' line = n x (lead material + joints), times (1 + soft costs) like the other lines. "
        "The leads' Joule power at full current is added to each heater's power supply rating "
        "(charge_electrics_per_kW; 0 in the Pilot / FOAK / NOAK scenarios, where the power electronics are inside "
        "the interconnect) and to the plant's charging power, which sizes the grid interconnect.",
        "Heat rejection capacity per stick slot = the larger of (the stick's peak heat during discharge + the idle "
        "leads' rejected heat) and (the leads' rejected heat while charging). The two don't happen at the same "
        "time, so the cooling is sized for the worse one.",
        "Element graphite covers the block height only, because the leads replace the part through the roof.",
        "Outputs: leads (the per-lead table values), and E_lead_joule_MWh, E_lead_drain_MWh and E_lead_lost_MWh "
        "per cycle.",
        "Full-cycle ledger: a group 'heater leads' with the Joule heat and the net heat drawn from the storage. "
        "A separate heat-rejection fan line for the leads. All of them are marked as standing loss.",
    ])
    doc.p("Without a lead table (leads.table = None), none of this is applied and the element runs up through the "
          "roof insulation, as before the lead model existed.")

    # ------------------------------------------------------------------ top designs
    doc.h3('Full lead optimization of a top design and the table check')
    doc.p("To check the table, the optimizer notebook's lead-detail cell optimizes the leads of the best design "
          "in full, with the table's settings but at the design's own heater power, t_top, T_min and T_max. (The "
          "table used the swing guess for the heater-off temperature instead of the real T_min.) It then compares "
          "the table's interpolated values with this result "
          f"(heater_leads.lead_for_design, {_ref('heater_leads.py', 'def lead_for_design')}). The run report shows "
          "the lead, its temperatures and heat generation, and the table error.")
    ex = _example_lead(ctx)
    if ex is not None:
        lc, res, lab = ex
        doc.code(HL.describe(lc, res, f"Example lead ({lab})"))
        fig = HL.plot_lead_section(lc, res, title=f"Example heater lead: {' / '.join(res['lead']['mats'])}, "
                                                  f"${res['total']:,.0f} per lead (lifetime)")
        doc.fig(fig, f"Example lead ({lab}). Left: section through the roof insulation, to scale, with the material "
                     "zones, bar diameters, bore gap and Thermax. Middle: temperature along the lead while charging "
                     "and with the heater off, the undisturbed Thermax temperature and each zone's limit. Right: heat "
                     "per meter of lead: Joule heating while charging, and exchange with the insulation (negative: "
                     "the lead takes heat from it).",
                width=6.8, name=_figname())

    # ------------------------------------------------------------------ review
    doc.review("What the lead model leaves out: the thermal contact resistance of the joints (their electrical "
               "contact resistance is modeled), the part of the lead above the top face of the insulation, any "
               "change the lead makes to the Thermax temperature beyond r_far, and the "
               "tungsten-graphite reaction at the graphite / tungsten joint (W2C and WC form above about 1400 C), "
               "which runs near the tungsten limit while charging. We're confident these are left out (it's in the "
               "code). The effect on the joint design could be large; on cost it is probably small.")
    doc.review("The charging state uses the rated current for the whole charge_hr. In reality, once the heater "
               "reaches its temperature limit its power (and current) falls. So the Joule heat is overstated. The "
               "lead table also uses charge_hr, not each design's own charge time, for the lead's own cost.")
    doc.review("The lead table takes the heater-off hot end at T_max - swing_guess / 2, not each design's mean "
               "block temperature, and interpolates linearly between grid points. The lead-detail cell measures the "
               "resulting error for the best design. Rebuild the table if the error is more than a few percent.")
    doc.review("Lead material costs, joint costs and the disconnect-mechanism cost are placeholders. The idle "
               "disconnect is costed at break_cost (0 by default), with no penalty for its reliability.")
    return rows
