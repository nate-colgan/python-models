"""Model documentation, part F: the TPV cell efficiency models (section 4.5) and the graphite emissivity
(section 7.2). Called from docs_secA (sec_stick, sec_properties).

Numbers are computed live from the code and the example case (thermal/cells.py, thermal/properties.py).
"""
import copy

import numpy as np

from .docs_secA import ref, _plt

C2K = 273.15
BLUE, GREEN, ORANGE, GRAY = '#2F5F9E', '#2E7D32', '#B5520A', '#777777'
CASE_COLORS = {'2J_opt': BLUE, '3J_opt': GREEN}
FLUXES = (3.0, 5.0, 8.0, 10.0, 15.0)       # W_t/cm2: the optimizer's avg_flux range


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _base_table(cfg):
    """The input file cell emissivity table (not an _opt table a case may have put on the built model)."""
    return [(tuple(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in cfg['emissivity_tables'][0]['value']]


def _optics(cfg):
    """(f_bare, f_active, r_ratio, eps_in_fn) of the example case."""
    from .properties import graphite_emissivity, liner_eps_in
    p = cfg['powerstick']
    em = graphite_emissivity(cfg).emitter
    mat = cfg.get('liner_material', 'tac')
    return p['f_bare'], p['f_active'], p['side_len'] / p['liner_side_len'], (lambda wl, T: liner_eps_in(mat, wl, T, em))


def _design_point(cfg, case_name, flux):
    """One _opt case at one target flux: T_design [C], Eg, lam_g, efficiency per above-gap power and per all
    absorbed power at the design point, and the above-gap share of the absorbed power."""
    from . import cells as CL
    c = copy.deepcopy(cfg)
    c['storage']['avg_flux'] = float(flux)
    c['powerstick']['cell_case'] = case_name
    c['powerstick']['cell_efficiency'] = None
    c['powerstick']['cell_design_T'] = None
    base = _base_table(cfg)
    d = CL.design_from_cfg(c, base)
    case = CL.get_case(case_name)
    T_dC = d['T_design_K'] - C2K
    fb, fa, rr, eps_fn = _optics(cfg)
    q_tot, q_ab = CL.cell_flux(CL.opt_table(case, base, T_dC), d['T_design_K'], fb, fa, rr, eps_fn)
    share = float(q_ab[0] / q_tot[0])
    eta_in = float(case.eta_inband_pct(T_dC, T_dC)) / 100
    return dict(T_dC=T_dC, Eg=d['Eg_eV'], lam_g=d['lam_g_um'], eta_in=eta_in, share=share, eta_tot=eta_in * share)


def _fit_point(cfg, flux):
    """The quadratic fit at one target flux: liner inner-face T [C] at which the example-case cells absorb that flux,
    and the efficiency there (per all absorbed power)."""
    from scipy.optimize import brentq
    from . import cells as CL
    from .properties import cell_efficiency
    base = _base_table(cfg)
    fb, fa, rr, eps_fn = _optics(cfg)
    T = brentq(lambda T: CL.cell_flux(base, T, fb, fa, rr, eps_fn)[0][0] - flux, 600.0, 4000.0, xtol=1e-4)
    return dict(T_C=T - C2K, eta=float(cell_efficiency(base[0][0][1], T, flux=flux)))


# --------------------------------------------------------------------------
# 4.5 Cell efficiency
# --------------------------------------------------------------------------
def sec_cell_models(doc, ctx, m):
    """The cell-efficiency text of section 4.5 (replaces the old 'Cell power' subsection). -> numerics rows"""
    from . import cells as CL
    from .properties import panel_efficiency, _PANEL_EFF_COEFFS
    from .cost_scenarios import SCENARIOS
    from .docs_secA import _eta_root, _dfac
    cfg = ctx['base_cfg']
    tab = _base_table(cfg)
    bg = tab[0][0][1]
    qset = float(cfg['storage']['avg_flux'])

    doc.h3('How much of the absorbed light becomes electricity')
    doc.p("The liner model (section 4.4) gives, for each ring k of the stick, the heat the whole stick absorbs, "
          "Q_ps,k, and the part of it the active cells absorb, Q_cell,k:")
    doc.eq(r'Q_{cell,k} = A_{step}\sum_n a(\lambda_n)\,\frac{E_{b\lambda}(T_{Li,k},\lambda_n)\,w_n}{R_n},\qquad '
           r'R_n = \frac{r_{ps}}{r_l}\,\frac{1-\varepsilon_{Li}(\lambda_n)}{\varepsilon_{Li}(\lambda_n)} + 1 + '
           r'\frac{1-\bar{\varepsilon}_{ps}(\lambda_n)}{\bar{\varepsilon}_{ps}(\lambda_n)}',
           where="T_Li: temperature of the liner's inner face (the emitter the cells see); E_b,lambda: blackbody "
                 "spectrum; w_n: integration weights; R_n: the radiation resistance between the liner and the stick "
                 "at wavelength lambda_n (two long surfaces facing each other). The stick's own emission is "
                 f"neglected because it is water-cooled. {ref('cells.py', 'def stick_exchange')}.")
    doc.eq(r'q_{cell,k} = \frac{Q_{cell,k}}{10^4\,A_{step}\,f_{cell}}\;\;[\mathrm{W_t/cm^2\ of\ cell}]',
           where="the cell flux: absorbed heat (W_t, watts thermal) per cm2 of active cell, what the shades control "
                 "to the target (section 4.3). It is not the electric output: that is the cell flux x the cell "
                 "efficiency.")
    doc.p("The cell efficiency is the fraction of that absorbed power that comes out as DC electricity. The "
          "model has four ways to set it. The cost scenario picks one (section 9.6):")
    who = {}
    for sc, v in SCENARIOS.items():
        cl = v.get('cells', {}) or {}
        key = ('flat' if cl.get('efficiency') is not None else (cl.get('case') or 'fit'))
        who.setdefault(key, []).append(sc.upper() if sc != 'pilot' else 'Pilot')
    doc.table(['option', 'used by', 'depends on', 'applied to'], [
        ['1. Fitted panel efficiency', ', '.join(who.get('fit', [])) or 'none',
         'emitter (liner inner face) temperature, cell flux', 'all power the active cells absorb'],
        ['2. Flat efficiency', ', '.join(who.get('flat', [])) or 'none at present',
         'nothing (one number)', 'all power the active cells absorb'],
        ['3. Bandgap-optimized cells: 2J_opt', ', '.join(who.get('2J_opt', [])) or 'none',
         'emitter temperature and the temperature the cells were designed for', 'only the power absorbed above the bandgap'],
        ['3. Bandgap-optimized cells: 3J_opt', ', '.join(who.get('3J_opt', [])) or 'none',
         'same', 'same'],
        ['4. Contractor tandem cells: 2J_SS (= 2J_SS_bull)', ', '.join(who.get('2J_SS', [])) or 'none',
         'emitter temperature, design temperature, bottom-gap offset dEg', 'only the power absorbed above the bandgap'],
        ['4. Contractor tandem cells: 2J_SS_bear', ', '.join(who.get('2J_SS_bear', [])) or 'selectable (cells.case)',
         'same', 'same'],
    ], widths=[2.0, 0.9, 2.3, 1.9], size=8.5)
    doc.p("In all four, the carbon deposit (section 4.7) multiplies the efficiency by 1 - f_dep, the share of the "
          "above-gap light the deposit takes (sim.cell_eff_factor), and raises the cells' below-gap absorptance; for "
          "the fit and flat efficiencies the extra below-gap heat makes no electricity. Everything the stick absorbs that doesn't come "
          "out as electricity is waste heat into the stick's cooling water:")
    doc.eq(r'Q_{waste,k} = Q_{ps,k} - P_{el,k}',
           where=f"cells.electric_power, {ref('cells.py', 'def electric_power')}, called once per ring and time step "
                 "by the discharge loop.")

    # ---- option 1
    a_, b_, c_ = _PANEL_EFF_COEFFS[bg] if bg in _PANEL_EFF_COEFFS else (np.nan,) * 3
    Tpk = -b_ / (2 * a_)
    doc.h3('Option 1: fitted panel efficiency (Pilot)')
    doc.p("A quadratic fit of efficiency against the emitter temperature, for cells with a bandgap wavelength "
          f"lambda_g of 1.24, 1.38 or 1.55 um (section 7.5). The example-case cells have lambda_g = {bg} um, taken from the "
          f"first band edge of the emissivity table ({ref('axial.py', 'self.band_gap = tab[0][0][1]')}). The emitter "
          "temperature is the liner inner face, ring by ring, and a factor reduces the efficiency slightly as the "
          "cell flux q rises (W_t/cm2):")
    doc.eq(r'\eta_0 = a\,T_{Li}^2 + b\,T_{Li} + c,\qquad \eta = \eta_0\;0.998^{\,2\,q_{cell}\,(1-\eta_0)},\qquad '
           r'P_{el,k} = (1 - D_c)\,\eta\,Q_{cell,k}')
    doc.p(f"For lambda_g = {bg} um, eta_0 peaks at {panel_efficiency(bg, Tpk):.3f} at T = {Tpk:.0f} K "
          f"({Tpk - C2K:.0f} C). At the target flux of {qset:g} W_t/cm2 the flux factor is "
          f"{0.998 ** (2 * qset * (1 - panel_efficiency(bg, Tpk))):.3f}. The efficiency multiplies everything the "
          "active cells absorb, including the long-wavelength light below the bandgap that they can't convert "
          f"(the example-case cells absorb {tab[-1][1]:g} of it). The fit is "
          "read as electricity per total absorbed power, and that is intended (checked 2026-12-04).")
    doc.review(f"panel_efficiency: the docstrings ({ref('properties.py', 'η = η_0(T) · 0.998^(2 · flux · η_0)')}, "
               f"{ref('components.py', 'η = η_0 · 0.998^(2 · flux · η_0)')}) write the flux exponent as "
               f"2 flux eta_0, but the code uses 2 flux (1 - eta_0) ({ref('properties.py', 'return eta_0 * (0.998')}). "
               f"Which one is meant? The difference is {_dfac(bg, m.T_min, qset):.2f} % at T_min and "
               f"{_dfac(bg, m.T_max, qset):.2f} % at T_max for q = {qset:g} W_t/cm2: small today, but it grows with "
               "flux and as eta_0 falls.")
    doc.review("Where the fit comes from isn't recorded: which cell and emitter it describes, what cell temperature, "
               "and whether it was efficiency per absorbed power or per above-bandgap power. It ignores the cell "
               "temperature (powerstick.cooling_temp isn't used) and the spectrum that actually reaches the cells. "
               "It isn't clamped and goes negative below about "
               f"{_eta_root(a_, b_, c_)[0]:.0f} K or above {_eta_root(a_, b_, c_)[1]:.0f} K. It sets every electrical "
               "output of the Pilot cases.")

    # ---- option 2
    doc.h3('Option 2: flat efficiency')
    doc.p("Setting the optimizer input cells.efficiency (or the input file powerstick.cell_efficiency) to a number uses "
          "that efficiency everywhere, with no dependence on temperature or flux. It overrides options 1 and 3. No "
          "cost scenario uses it now. NOAK used a flat 55 % until 2026-12-04.")

    # ---- option 3
    doc.h3('Option 3: bandgap-optimized multi-junction cells (2J_opt, 3J_opt)')
    doc.p(("What the bandgap does. ", {'bold': True}),
          "A PV cell can only convert photons whose energy is above its bandgap E_g, i.e. light at wavelengths "
          "shorter than lambda_g = 1.2398 / E_g (lambda in um, E_g in eV). Each converted photon delivers "
          "roughly the bandgap energy as electricity; any energy it carries above that becomes heat in the cell. "
          "Photons below the bandgap can't be converted at all. TPV cells put a mirror behind the cell that sends "
          "most of this long-wavelength light back to the emitter, where it is reabsorbed, so it isn't lost.")
    doc.p(("Why more than one junction. ", {'bold': True}),
          "A multi-junction cell stacks two (2J) or three (3J) cells with different bandgaps. The top cell takes "
          "the highest-energy photons and passes the rest down to the next. Each photon is then converted by a "
          "junction whose bandgap is closer to its energy, so less is lost as heat. The junctions are connected "
          "in series, so they carry the same current.")
    doc.p(("Why the cells have a design temperature. ", {'bold': True}),
          "The best bandgaps depend on the emitter's spectrum, so on its temperature. A hotter emitter puts out "
          "more short-wavelength light and favors higher bandgaps. A real cell's bandgaps are fixed when it is "
          "made, so it has to be designed for one emitter temperature, T_design. The shades hold the cell flux at "
          "the target while the block cools, so the liner's inner face (the emitter the cells see) stays close to "
          "one temperature for most of the discharge. That is the temperature the cells are designed for: "
          "T_design = the liner inner-face temperature at which clean cells absorb the design's target flux. "
          "Each design gets its own T_design, so a design with a higher target flux gets cells with higher "
          "bandgaps.")
    doc.p(("Finding T_design. ", {'bold': True}),
          "There is one complication. Above the bandgap the cells absorb 95 % of the light, and below it 2 %. "
          "So the flux they absorb at a given liner temperature depends on the bandgap, and the bandgap depends on "
          "T_design. The model solves the two together. It guesses T_design, sets the bandgap from it, finds the "
          "liner temperature that gives the target flux with that bandgap, and repeats until the two temperatures "
          f"agree (a root solve, {ref('cells.py', 'def design_temperature')}). The input-file key "
          "powerstick.cell_design_T [K] (optimizer: cells.design_T_C [C]) sets T_design directly instead.")
    doc.p("The bottom (lowest) bandgap, which sets lambda_g, is a fit in T_design:")
    doc.eq(r'E_{g,bottom} = g_0 + g_1 t + g_2 t^2,\quad t = T_{design}[\mathrm{K}]/1000,\qquad '
           r'\lambda_g = 1.2398 / E_{g,bottom}')
    doc.p("The stick's emissivity table is replaced for these cells by two bands split at lambda_g: the cells absorb "
          "0.95 above the gap and 0.02 below it (98 % of the long-wavelength light reflected). The bare and inactive "
          "areas keep the input file table's values: those of its first band above the gap, those of its last band below "
          f"({ref('cells.py', 'def opt_table')}).")
    doc.p(("Efficiency. ", {'bold': True}),
          "The efficiency of these cells is defined per watt absorbed ABOVE the bandgap, eta_inband. It is a fit in "
          "the emitter temperature for a cell designed for that same temperature, plus a correction for running a "
          "cell away from its design temperature:")
    doc.eq(r'\eta_{inband} = c_0 + c_1 u + c_2 u^2 + \Delta\eta(x),\qquad u = \frac{1000}{T_{Li}[\mathrm{K}]},\qquad '
           r'x = \frac{T_{Li} - T_{design}}{100\ \mathrm{K}}')
    doc.eq(r'\Delta\eta = d_1 x + d_2 x^2 + d_3 x^3 + d_4 x^4 + u_d\,(d_5 x + d_6 x^2),\qquad '
           r'u_d = \frac{1000}{T_{design}[\mathrm{K}]}')
    doc.eq(r'P_{el,k} = (1 - D_c)\;\eta_{inband}(T_{Li,k}, T_{design})\;Q_{above,k}',
           where="Q_above: the part of Q_cell absorbed above the gap (LinerTable.above_frac). All light absorbed "
                 "below the gap is heat.")
    rows = []
    for name, case in CL.OPT_CASES.items():
        rows.append([name, ', '.join(f"{x:g}" for x in case.g), ', '.join(f"{x:g}" for x in case.c),
                     ', '.join(f"{x:g}" for x in case.d)])
    doc.table(['case', 'g0, g1, g2 [eV]', 'c0, c1, c2 [%]', 'd1 ... d6 [% points]'], rows,
              widths=[0.7, 1.5, 1.6, 3.3], size=8)
    doc.p("Efficiency rises with the emitter temperature mainly because the cell voltage gets closer to the "
          "bandgap voltage as the emitter gets hotter relative to the cell (roughly by the factor 1 - T_cell / "
          "T_emitter, like a Carnot efficiency). The efficiency per TOTAL absorbed power, which is what options 1 "
          "and 2 give, follows from the optics: eta_total = eta_inband x Q_above / Q_cell. It depends on how much "
          "of the emitter's light falls above the gap, so on the liner emissivity (section 7.2) as well as the cell.")
    doc.p(("Where the fits come from. ", {'bold': True}),
          "An offline detailed-balance model of the cells (Dec 2026; full spec in docs/tpv_opt_cell_cases_spec.md). "
          "A detailed-balance model counts the photons each junction absorbs and emits and gives the best "
          "performance a cell can reach with stated losses. The losses assumed are 'moderate', set from recent "
          "TPV cells:")
    doc.bl([
        '98 % of below-gap light reflected, 95 % of above-gap light absorbed, 98 % of absorbed photons collected '
        'as current (internal quantum efficiency);',
        'each junction 70 mV below the open-circuit voltage it would have with only radiative losses (record '
        'cells today are about 85 mV below);',
        'series resistance 15 mOhm cm2, junctions in series;',
        'cells at the 25 C cooling water + 0.5 K per W_t/cm2 (26-37 C), so no separate cell-temperature or flux '
        'derate is applied;',
        'bandgaps chosen for the highest efficiency per total absorbed heat at T_design;',
        'efficiency defined as electricity / (incident - reflected) light, as in LaPotin et al. (Nature 2022) '
        'and Roy-Layinde et al. (Joule 2024).',
    ])

    # ---- live table + figure
    fit_pts = {}
    pts = {name: {} for name in CL.OPT_CASES}
    for q in FLUXES:
        try:
            fit_pts[q] = _fit_point(cfg, q)
        except Exception as e:                                  # noqa: BLE001
            print(f"[docs_secF] fit point {q}: {type(e).__name__}: {e}")
        for name in CL.OPT_CASES:
            try:
                pts[name][q] = _design_point(cfg, name, q)
            except Exception as e:                              # noqa: BLE001
                print(f"[docs_secF] {name} at {q}: {type(e).__name__}: {e}")
    rows = []
    for q in FLUXES:
        f = fit_pts.get(q)
        row = [f"{q:g}", f"{f['T_C']:.0f}" if f else '-', f"{f['eta'] * 100:.1f}" if f else '-']
        for name in CL.OPT_CASES:
            d = pts[name].get(q)
            row += ([f"{d['T_dC']:.0f}", f"{d['Eg']:.3f} / {d['lam_g']:.2f}", f"{d['eta_in'] * 100:.1f}",
                     f"{d['share'] * 100:.0f}", f"{d['eta_tot'] * 100:.1f}"] if d else ['-'] * 5)
        rows.append(row)
    doc.p(f"The table shows each option on the example-case stick and liner ({cfg['powerstick']['side_len'] * 1e3:.0f} mm "
          f"stick in a {cfg['powerstick']['liner_side_len'] * 1e3:.0f} mm liner, f_bare = "
          f"{cfg['powerstick']['f_bare']:g}, f_active = {cfg['powerstick']['f_active']:g}, the selected liner "
          "emissivity) across the optimizer's range of target flux, at the design point (clean cells, emitter at "
          "the temperature that gives the target flux). Efficiencies are per total absorbed power unless marked "
          "'above gap'.")
    hdr = ['target flux [W_t/cm2]', 'fit: T_Li [C]', 'fit: eta [%]']
    for name in CL.OPT_CASES:
        hdr += [f"{name}: T_design [C]", 'E_g [eV] / lambda_g [um]', 'eta above gap [%]', 'above-gap share [%]',
                'eta [%]']
    doc.table(hdr, rows, widths=[0.55, 0.5, 0.45] + [0.6, 0.75, 0.5, 0.5, 0.45] * 2, size=7)
    try:
        doc.fig(_fig_cells(cfg, pts, fit_pts), 'Cell efficiency. Left: efficiency per above-gap absorbed power of '
                'the optimized cells. Solid: a cell designed for the emitter temperature it runs at. Dashed: cells '
                'designed for 1200, 1500 and 1800 C, run 300 C either side of that (the range the off-design '
                'correction was fitted over). Right: efficiency per total absorbed power at the design point versus '
                'target flux for the three options on the example-case stick.', name='Figure 4.5.2')
    except Exception as e:                                      # noqa: BLE001
        print(f"[docs_secF] cell figure: {type(e).__name__}: {e}")
    cooler = [q for q in FLUXES if q in fit_pts and all(q in pts[n] and pts[n][q]['T_dC'] < fit_pts[q]['T_C']
                                                         for n in pts)]
    if cooler:
        doc.p("At the same target flux the optimized cells can run with a cooler liner than the example-case cells "
              f"(here at {', '.join(f'{q:g}' for q in cooler)} W_t/cm2). Their bandgap wavelength is longer than the "
              "example-case cells' "
              f"{bg} um, so they absorb a wider band of the spectrum at 0.95 and reach the flux at a lower emitter "
              "temperature. As the target flux rises, T_design rises and the bandgap wavelength shortens.")
    doc.review("The off-design correction was fitted only within 300 C of T_design. At the end of a discharge, "
               "once the shades are fully open, the liner can fall further than that. The model then extrapolates the "
               "fit and prints a warning once per run.")
    doc.review(f"T_design is fitted over {CL.T_DESIGN_RANGE_C[0]:.0f}-{CL.T_DESIGN_RANGE_C[1]:.0f} C. A design "
               "outside that range gets a warning and an extrapolated cell.")
    doc.review("The biggest uncertainty in these cells is the below-gap reflectance: going from 99 % to 98 % costs "
               "about 3-4 points of efficiency. The assumed 70 mV voltage loss per junction is a little better than "
               "today's record cells (about 85 mV).")
    doc.review("The bandgap fit comes from a design with a 1.5:1 emitter-to-cell area ratio and is used for every "
               "geometry. The spec puts the error under 0.005 eV (under 0.2 efficiency points) from 1:1 to a large "
               "cavity.")
    doc.review("Worn-cell runs (section 9.4) keep the fresh cells' T_design and bandgap. A real worn cell is still "
               "the same cell, so this is intended.")
    _sec_ss(doc, cfg)
    return [['stick / cells', 'T_design solve', 'brentq on T_design in 1000-3600 K (xtol 1e-4 K); inner brentq on '
             'T_Li in 400-5000 K (xtol 1e-6 K)', ref('cells.py', 'def design_temperature')],
            ['stick / cells', 'off-design warning', f"|T_Li - T_design| > {CL.OFF_DESIGN_MAX_C:.0f} C, once per run",
             ref('cells.py', 'OFF_DESIGN_MAX_C =')]]


def _sec_ss(doc, cfg):
    """Option 4: the contractor's 2-junction tandem model (2J_SS, FOAK / NOAK)."""
    from . import cells as CL
    from . import ss_tandem as SS
    case = CL.get_case('2J_SS')
    p = SS.load_params()[0]
    doc.h3('Option 4: contractor 2-junction tandem cells (2J_SS: FOAK, NOAK)')
    doc.p("Since 2026-12-07 FOAK and NOAK use a 2-junction cell model from one of our contractors (Sylvia Spruytte, "
          "spec docs/tpv_ss_tandem_cell_spec.md). It gives about 2-3 points less efficiency than 2J_opt. It is a "
          "detailed-balance model like option 3, but with its own loss assumptions and its own way of picking the "
          "bandgaps, and it is tabulated instead of fitted:")
    doc.bl([
        f"blackbody emitter, view factor 1; below-gap reflectance {p.R_sub:g} (the cells absorb {case.abs_below:g} of "
        f"the light below the gap and {case.abs_above:g} above it); parasitic loss {p.f_parasitic:g} of the above-gap "
        "power;",
        f"open-circuit voltage = bandgap - {p.W_oc:g} V per junction, {p.dVoc_dT * 1e3:g} mV/K, ideality "
        f"{p.n_ideal:g}, no series resistance; cells at {p.T_sink_C:g} C + {p.R_th:g} K per W_t/cm2;",
        "bottom gap E_b chosen for the highest efficiency per total absorbed heat at T_design; the top gap E_t "
        "then chosen for the most power; a bottom-gap offset dEg (optimizer cells.dEg or the optional design "
        "variable cell_dEg, -0.40 to 0 eV) moves the bottom gap down for more power per area at some efficiency.",
    ])
    doc.p("The model is precomputed on a grid of T_design (1300-2200 C), dEg (-0.40 to 0 eV) and emitter minus "
          "design temperature (-400 to +400 C) by tools/generate_ss_tandem_table.py into data/ss_tandem_2J.npz. "
          "The run interpolates that table linearly (bottom gap: a spline in T_design). Its efficiency is per watt "
          "absorbed above the bottom gap, as in option 3, and the bin edge of the stick's two-band table is hc / E_b. "
          f"T_design is found the same way as in option 3 ({ref('cells.py', 'def design_temperature')}).")
    rows = []
    for q in FLUXES:
        try:
            d = _design_point(cfg, '2J_SS', q)
            rows.append([f"{q:g}", f"{d['T_dC']:.0f}", f"{d['Eg']:.3f} / {case.Et_eV(d['T_dC']):.3f}",
                         f"{d['lam_g']:.2f}", f"{d['eta_in'] * 100:.1f}", f"{d['share'] * 100:.0f}",
                         f"{d['eta_tot'] * 100:.1f}"])
        except CL.CellDesignOutOfRange as e:
            rows.append([f"{q:g}", 'off the table', '-', '-', '-', '-', '-'])
            print(f"[docs_secF] 2J_SS at {q}: {e}")
    doc.table(['target flux [W_t/cm2]', 'T_design [C]', 'E_b / E_t [eV]', 'lambda_g [um]', 'eta above gap [%]',
               'above-gap share [%]', 'eta [%]'], rows, widths=[0.9, 0.9, 1.1, 0.8, 0.9, 0.9, 0.7], size=8)
    doc.p("Same stick and liner as the table above, dEg = 0, clean cells at the design point.")
    _sec_ss_bear(doc, cfg, p)
    doc.review(f"A target flux that needs cells designed below {case.T_design_range_C[0]:.0f} C or above "
               f"{case.T_design_range_C[1]:.0f} C is off the contractor's table. The design is then infeasible "
               "(optimizer violation cell_design) instead of extrapolated. On the example-case stick the low end is about "
               "4.6 W_t/cm2.")
    doc.review(f"Off design, the emitter is clamped to within {case.off_design_max_C:.0f} C of T_design (the "
               "table's range), with a warning once per run.")


def _sec_ss_bear(doc, cfg, p_bull):
    """Option 4, bull vs bear: the contractor's v3 (Dec 7) and v4 (Dec 9) parameter sets."""
    from . import cells as CL
    from . import ss_tandem as SS
    pb, raw = SS.load_params(SS.PARAMS_FILE_BEAR)
    doc.h3('Option 4: bull and bear versions of the contractor cells')
    doc.p("The contractor has sent two versions of her model, and both are in the code (Nate, 2026-12-11). "
          "2J_SS_bull is the Dec 7 model above (her v3; 2J_SS means the same and is the FOAK / NOAK default). "
          "2J_SS_bear is her v4 of Dec 9 (data/ss_tandem_params_bear.json, notes in docs/Sylvia_v4_cell_model.md), "
          "with less optimistic losses. Both are computed from her parameters through the same detailed-balance "
          "code (thermal/ss_tandem.py) and tabulated the same way; her plots were used only to check the result. "
          "A run picks one with the optimizer input cells.case (batch: overrides).")

    def em(q):
        return 'blackbody' if not q.emissivity or q.emissivity >= 1 else f"gray {q.emissivity:g}"

    def ff(q):
        return 'diode maximum power point' if not q.ff else f"fixed fill factor {q.ff:g}"
    doc.table(['parameter', '2J_SS_bull (v3, Dec 7)', '2J_SS_bear (v4, Dec 9)'], [
        ['emitter', em(p_bull), em(pb)],
        ['above-gap light absorbed (a_above)', f"{p_bull.a_above:g}", f"{pb.a_above:g} (10% reflected or shaded)"],
        ['parasitic absorption (share of absorbed above-gap)', f"{p_bull.f_parasitic:.3g}", f"{pb.f_parasitic:.3g}"],
        ['below-gap reflectance R_sub', f"{p_bull.R_sub:g}", f"{pb.R_sub:g}"],
        ['voltage offset W_oc (Voc = Eg/q - W_oc)', f"{p_bull.W_oc:g} V", f"{pb.W_oc:g} V"],
        ['power point', ff(p_bull), ff(pb)],
        ['cell temperature', f"{p_bull.T_sink_C:g} C + {p_bull.R_th:g} K cm2/W x heat flux",
         f"{pb.T_sink_C:g} C + {pb.R_th:g} K cm2/W x heat flux"],
    ], widths=[2.4, 2.3, 2.4], size=8)
    doc.p("Her v4 subtitle gives 10% above-gap reflection / shading and 10% parasitic above-gap absorption. We read "
          "both as shares of the incident above-gap light (10% reflected back to the emitter, 10% absorbed without "
          "making current, 80% generating), so a_above = 0.90 and f_parasitic = 0.10 / 0.90 of what is absorbed. "
          "This reading matches her figures better than 0.9 x 0.9 (at 1600 C: 41.6% against her ~41%).")
    rows = []
    for q in FLUXES:
        r = [f"{q:g}"]
        for name in ('2J_SS_bull', '2J_SS_bear'):
            try:
                d = _design_point(cfg, name, q)
                r += [f"{d['T_dC']:.0f}", f"{d['eta_tot'] * 100:.1f}"]
            except CL.CellDesignOutOfRange as e:
                r += ['off the table', '-']
                print(f"[docs_secF] {name} at {q}: {e}")
        rows.append(r)
    doc.table(['target flux [W_t/cm2]', 'bull: T_design [C]', 'bull: eta [%]', 'bear: T_design [C]',
               'bear: eta [%]'], rows, widths=[1.3, 1.4, 1.1, 1.4, 1.1], size=8)
    doc.p("Efficiency per all absorbed power at the design point, same stick and liner as above, dEg = 0, clean "
          "cells. On the Dec 11 NOAK weekly comparison (capex vs RTE curves, batch_20261211_174134), with every loss "
          "of the cycle counted, the bull optima reached 40.7-41.5% and the bear optima 33.6-34.7%.")
    doc.review("Which contractor cell version is closer to a real cell is open: bear (v4) is about 7 points of "
               "plant RTE below bull (v3). FOAK uses bull and NOAK bear (Nate 2026-12-24), unless a run sets cells.case. The "
               "reading of her 10% / 10% subtitle (shares of the incident above-gap light) is our interpretation.")


def _fig_cells(cfg, pts, fit_pts):
    from . import cells as CL
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1))
    ax = axs[0]
    Te = np.linspace(1000, 2600, 200)
    for name, case in CL.OPT_CASES.items():
        col = CASE_COLORS.get(name, GRAY)
        ax.plot(Te, case.eta_inband_opt_pct(Te), color=col, lw=1.8, label=f"{name}, designed for T_emitter")
        for Td in (1200.0, 1500.0, 1800.0):
            x = np.linspace(Td - 300, Td + 300, 80)
            ax.plot(x, case.eta_inband_pct(x, Td), color=col, lw=0.9, ls='--', alpha=0.8)
            ax.plot([Td], [case.eta_inband_pct(Td, Td)], 'o', color=col, ms=3)
    ax.set_xlabel('emitter (liner inner face) T [C]')
    ax.set_ylabel('efficiency above gap [%]')
    ax.set_title('optimized cells', fontsize=9)
    ax.legend(fontsize=6.5, loc='lower right')
    ax = axs[1]
    q = [x for x in FLUXES if x in fit_pts]
    if q:
        ax.plot(q, [fit_pts[x]['eta'] * 100 for x in q], 'o-', color=ORANGE, lw=1.6, ms=4, label='fit (Pilot)')
    for name in CL.OPT_CASES:
        qq = [x for x in FLUXES if x in pts[name]]
        ax.plot(qq, [pts[name][x]['eta_tot'] * 100 for x in qq], 'o-', color=CASE_COLORS.get(name, GRAY), lw=1.6,
                ms=4, label=name)
    ax.set_xlabel('target cell flux [W_t/cm2]')
    ax.set_ylabel('efficiency, all absorbed power [%]')
    ax.set_title('at the design point', fontsize=9)
    ax.legend(fontsize=6.5)
    for a in axs:
        a.tick_params(labelsize=7)
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# 7.2 Graphite emissivity
# --------------------------------------------------------------------------
def sec_graphite_emissivity(doc, ctx, T_lo, T_hi):
    from . import properties as P
    cfg = ctx['base_cfg']
    sel = P.graphite_emissivity(cfg).names
    lam, eps = np.array(P.GRAPHITE_IG210_LAM_UM), np.array(P.GRAPHITE_IG210_EPS)
    doc.h3('Emissivity')
    doc.p("Graphite is every radiating surface in the hot zone. The shade vanes and the pad are graphite felt with "
          "their own constant emissivity; everything else uses the models below. Since "
          "2026-12-04 the model uses measured emissivity data for isotropic graphite: Toyo Tanso IG210, sandblasted "
          "and annealed, from the EMPIR Hi-TRACE project (Anhalt, Urban, Manara, Arduini and Stark, 'Spectral "
          "emissivity of isotropic graphite from 1290 K to 2300 K', Zenodo record 6033315, CC BY 4.0; also Urban et "
          "al., High Temp.-High Press. 53, 255 (2024)). The data give the emissivity at each wavelength from "
          f"{lam[0]:g} to {lam[-1]:g} um, measured at 1473, 1673 and 2073 K. The three temperatures agree within "
          "about 0.01, so the model uses one curve for all temperatures "
          f"({ref('properties.py', 'def eps_graphite_IG210')}). Outside 1-20 um the end values are held.")
    sel_i = [0, 4, 8, 12, 16, 20, 26, 36, len(lam) - 1]
    doc.table(['wavelength [um]'] + [f"{lam[i]:g}" for i in sel_i], [['emissivity'] + [f"{eps[i]:.3f}" for i in sel_i]],
              widths=[1.2] + [0.65] * len(sel_i), size=8)
    doc.p("Graphite is close to black at short wavelengths and gets more reflective at long ones. Where the shape "
          "of that curve matters, the model uses it directly: only on the liner's inner face (and the inner face of "
          "the liner-bottom plate), which is the emitter the cells see. The cells convert short wavelengths and "
          "reflect long ones, so the emitter's spectrum changes both the cell flux and how much of it is above the "
          "bandgap (section 4.5).")
    doc.p("Every other graphite surface (the block's cavity walls, the liner's outer face, the heater element and "
          "the heater-cavity wall) only trades heat with other hot graphite, where one 'gray' number per "
          "temperature is enough. That number is the Planck mean: the spectral emissivity averaged over the "
          "blackbody spectrum at the surface's temperature,")
    doc.eq(r'\varepsilon_{gray}(T) = \frac{\int_{0.1\,\mu m}^{200\,\mu m} \varepsilon(\lambda)\,E_{b\lambda}(\lambda, T)'
           r'\,d\lambda}{\sigma T^4} \approx 0.98006 - 0.18704\,u + 0.01972\,u^2,\qquad u = \frac{1000}{T[\mathrm{K}]}',
           where=f"gr_emis_IG210, {ref('properties.py', 'def gr_emis_IG210')}: T held within 800-3400 K; the quadratic "
                 "matches the integral within 0.0011.")
    Tc = np.array([1000, 1500, 2000, 2400, 2600.])
    dif = P.gr_emis_IG210(Tc + C2K) - P.gr_emis(Tc + C2K)
    doc.p("A hotter surface radiates more at short wavelengths, where graphite's emissivity is higher, so the gray "
          "value rises with temperature. The old model, a straight line in T with no recorded source, is still "
          f"available. It is {dif.min():.2f}-{dif.max():.2f} lower over 1000-2600 C:")
    doc.table(['T [C]'] + [f"{t:.0f}" for t in Tc], [
        ['IG210 gray (in use)'] + [f"{float(P.gr_emis_IG210(t + C2K)):.3f}" for t in Tc],
        ['old linear 0.679 + 6e-5 T[K]'] + [f"{float(P.gr_emis(t + C2K)):.3f}" for t in Tc],
    ], widths=[2.1] + [0.9] * len(Tc), size=8.5)
    doc.p("The models are picked in the input file, so either can be switched back with one line:")
    doc.table(['input-file key', 'options', 'this build', 'applies to'], [
        ['graphite_emissivity.emitter', 'IG210_spectral, IG210_gray, linear', sel['emitter'],
         'liner inner face, liner-bottom plate inner face'],
        ['graphite_emissivity.gray', 'IG210_gray, linear', sel['gray'],
         'block cavity walls, liner outer face, heater-cavity wall, heater element when heater.emissivity is null, '
         '2-D plan-view models'],
        ['heater.emissivity', 'null or a number', ('null' if cfg.get('heater', {}).get('emissivity') is None else str(cfg['heater']['emissivity'])),
         'heater element: null = the gray graphite model; a number = that constant'],
    ], widths=[1.7, 1.6, 0.9, 2.9], size=8)
    try:
        doc.fig(_fig_graphite(T_lo, T_hi), 'Graphite emissivity. Left: the IG210 spectral data, with the blackbody '
                'spectrum at 1500 C and 2400 C (scaled to a peak of 1) to show which wavelengths carry the heat. '
                'Right: the gray (Planck-mean) value versus temperature, against the old linear model. Shaded: block '
                'operating range of the example case.', name='Figure 7.2')
    except Exception as e:                                      # noqa: BLE001
        print(f"[docs_secF] graphite figure: {type(e).__name__}: {e}")
    doc.review("The data are near-normal (measured close to perpendicular to the surface) and are used as "
               "hemispherical (all directions), treating the rough sandblasted surface as diffuse. Sandblasted IG210 is "
               "on the high side for bare graphite, and the carbon block is a different grade (FOAK and NOAK price "
               "baked anode-type carbon for storage). A smoother or different surface would have a lower emissivity.")
    return [['properties', 'IG210 spectral data', f"{lam[0]:g}-{lam[-1]:g} um, linear interpolation, ends held",
             ref('properties.py', 'def eps_graphite_IG210')],
            ['properties', 'IG210 gray fit', 'T clipped to 800-3400 K', ref('properties.py', '_IG210_GRAY_T =')]]


def _fig_graphite(T_lo, T_hi):
    from . import properties as P
    from .cells import planck
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axs[0]
    lam = np.logspace(np.log10(0.5), np.log10(25), 400)
    for Tc, a, ha, dx in ((1500.0, 0.10, 'left', 1.08), (2400.0, 0.18, 'right', 0.93)):
        B = planck(lam, Tc + C2K)
        ax.fill_between(lam, 0, B / B.max(), color=GRAY, alpha=a, lw=0)
        ax.text(lam[np.argmax(B)] * dx, 1.02, f"{Tc:.0f} C", fontsize=6.5, ha=ha, color='#555555')
    ax.plot(lam, P.eps_graphite_IG210(lam), color='k', lw=1.8, label='IG210 measured')
    ax.plot(P.GRAPHITE_IG210_LAM_UM, P.GRAPHITE_IG210_EPS, 'o', color='k', ms=2)
    ax.set_xscale('log')
    ax.set_xlabel('wavelength [um]')
    ax.set_ylabel('spectral emissivity')
    ax.set_ylim(0, 1.1)
    ax.set_title('spectral (liner inner face)', fontsize=9)
    ax.legend(fontsize=6.5, loc='lower left')
    ax = axs[1]
    T = np.linspace(800, 3400, 300)
    ax.plot(T - C2K, P.gr_emis_IG210(T), color='k', lw=1.8, label='IG210 gray (Planck mean)')
    ax.plot(T - C2K, P.gr_emis(T), color=ORANGE, lw=1.2, ls='--', label='old linear')
    ax.axvspan(T_lo - C2K, T_hi - C2K, color='#F3E0C8', alpha=0.5, lw=0)
    ax.set_xlabel('T [C]')
    ax.set_ylabel('gray emissivity')
    ax.set_ylim(0.6, 1.0)
    ax.set_title('gray (all other graphite)', fontsize=9)
    ax.legend(fontsize=6.5, loc='lower right')
    for a in axs:
        a.tick_params(labelsize=7)
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    return fig
