"""Model documentation: section 4.6 (heater and the charge cell), 4.7 (deposition and
degradation), 6 (transient simulation) and the matching appendix-A alternatives.

Numbers are read from the input file (ctx['base_cfg']), the optimizer settings (ctx['opt']) and
the code (function defaults, constants) when the document is built. file:line references
are found by searching the source, so they follow the code.
"""
import inspect
import os

import numpy as np

from .docs_base import flowchart as _flowchart, DIM

C2K = 273.15
_SRC = {}
_FIG = {'n': 0}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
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


def _dflt(fn, name):
    return inspect.signature(fn).parameters[name].default


def _figname(sec):
    _FIG['n'] += 1
    return f"Figure {sec}.{_FIG['n']}"


def _log10_fit(fn, T1=2000.0, T2=2600.0):
    """(A, B) with log10 fn(T) = A - B / T, recovered from the code by two evaluations."""
    y1, y2 = np.log10(fn(T1)), np.log10(fn(T2))
    B = (y1 - y2) / (1.0 / T2 - 1.0 / T1)
    return y1 + B / T1, B


def _C(T):
    return np.asarray(T, float) - C2K


def _ring_means(T, r):
    w = np.diff(np.asarray(r) ** 2)
    return (np.asarray(T) * w).sum(axis=-1) / w.sum()


def _geom_model(ctx):
    """Stick model geometry from the input file (cheap: no radiation model). None on failure."""
    try:
        from .build import build_tinless
        return build_tinless(ctx['base_cfg'], geometry_only=True)
    except Exception as e:                       # pragma: no cover - documentation only
        print(f"[docs] secC: geometry build failed ({type(e).__name__}: {e})")
        return None


def flowchart(*a, **k):
    """docs_base.flowchart with the arrows drawn after the boxes. The arrows clip against the
    boxes' frames, which are only updated when the boxes are drawn; drawn first (zorder 2)
    they clip against the previous draw's frames, wrong for a savefig at another dpi or
    with bbox_inches='tight'."""
    from matplotlib.text import Annotation
    fig = _flowchart(*a, **k)
    for ax in fig.axes:
        for t in ax.texts:
            if isinstance(t, Annotation):
                t.set_zorder(3.5)
    return fig


def _nl(doc, items):
    """Numbered list that restarts at 1 (Word's List Number style continues across lists)."""
    for i, it in enumerate(items, 1):
        para = doc.p((f"{i}.  ", {'bold': True}), it)
        para.paragraph_format.left_indent = doc.Inches(0.32)
        para.paragraph_format.first_line_indent = doc.Inches(-0.22)


def _A_act_cm2(m):
    ps = m.powerstick
    return 4 * ps.width * ps.height * ps.f_cov * ps.f_active * 1e4


# ==========================================================================
# 4.6 Heater, 4.7 Deposition
# ==========================================================================
def sec_heater_deposition(doc, ctx):
    cfg, opt, cy = ctx['base_cfg'], ctx['opt'], ctx.get('cy')
    rows = []
    rows += _sec_heater(doc, cfg, opt, cy)
    rows += _sec_deposition(doc, ctx, cfg, opt, cy)
    return rows


def _sec_heater(doc, cfg, opt, cy):
    from .build import heater_max_power
    from .heater import element, describe
    h = cfg['heater']
    H = float(cfg['storage'].get('block_height') or cfg['storage']['L'])
    el = element(h, H, float(cfg['storage']['T_min']))
    r_h = el['r_h']
    P_cap = heater_max_power(h, H)
    _FIG['n'] = 0
    doc.h2('4.6 Heater and the charge cell')
    doc.p("We model charging on its own cell, separate from the discharge. A cell here means the share of "
          "graphite that belongs to one cavity. The heater cell is one resistive heater in its own square cavity "
          "in the graphite, modeled as a round cavity with the same perimeter (section 3.2). The layout (section 5.1) has N_h heaters for N_ps sticks (powersticks, the "
          "water-cooled TPV receivers), and the heaters heat the same graphite the sticks later drain. So the "
          "heater cell holds N_ps / N_h times a stick cell's graphite (heater.cell_graphite_ratio). Charge and "
          "discharge then describe the same block, seen from the two kinds of cavity. The heater cell is built by ",
          ('build.build_heater', {'mono': True}), f" ({_ref('build.py', 'def build_heater')}) from an already "
          "built stick model, and run by ", ('TinlessSimulation.run_heating_simulation', {'mono': True}),
          f" ({_ref('tinless.py', 'def run_heating_simulation')}). The time loop is described in section 6.6.")
    doc.h3('Geometry')
    doc.p("The heater cell is a hollow cylinder of graphite around the heater cavity. Its outer radius is set so "
          "that it holds the right graphite volume:")
    doc.eq(r'r_h = \frac{D}{2},\qquad r_{in,h} = a_h\,r_h,\qquad '
           r'r_{out,h} = \sqrt{\frac{V_{block}}{\pi H} + r_{in,h}^2},\qquad '
           r'V_{block} = \pi\,(r_{out}^2 - r_{in}^2)_{stick}\,H\,\frac{N_{ps}}{N_h}',
           where='r_h [m]: heater radius; D [m]: outer diameter of the graphite tube element (section 4.8, sized from '
                 'its power and supply voltage); a_h: heater.area_ratio, cavity radius / heater radius; r_in,h, '
                 'r_out,h [m]: inner (cavity) and outer radius of the heater cell; V_block [m3]: graphite volume of '
                 'the heater cell, the stick cell\'s volume times N_ps / N_h (heater.cell_graphite_ratio); H [m]: '
                 'block height.')
    doc.bl([
        'The heater cell uses the same axial ring edges and the same number of radial rings as the stick cell '
        f"({_ref('build.py', 'storage.set_axial_mesh(st.axial_edges)')}), so the two runs have matching meshes.",
        'The heater runs the full block height. The cavity has no liner and no shade. The heater model carries a '
        'placeholder powerstick that is never used.',
        'No heat crosses the outer radius (adiabatic). It stands for the symmetry line halfway between a heater '
        'and its neighboring sticks. Roof and floor losses are taken out of the top and bottom rings as a heat '
        'sink (section 6.8).',
        f"Starting state: every node at T_min ({_ref('build.py', 'np.full((nA, nR), float(m.T_min))')}). This is "
        "a simplification: it is not the temperature field a discharge actually leaves behind.",
    ])
    doc.table(['heater input', 'value', 'use'], [
        ['element', 'graphite tube', f"element sized at the power cap: {describe(el)}; r_h = {r_h:.4f} m "
                                                    f"({_ref('heater.py', 'def element')}). Cross-section A = rho_e legs^2 H P / V^2; "
                                                    "wall t = min(w D, wall_max), A = pi t (D - t), with P the heater power, "
                                                    "V the supply voltage, w the wall ratio and rho_e the electrical resistivity: the highest value of "
                                                    "properties.heater_graphite_resistivity (Mersen 2020 data to 2002 C, extrapolated above) over "
                                                    "[T_min, max_temperature]. The element is resized for every heater "
                                                    "power the charge search tries"],
        ['heater.voltage / wall_ratio / wall_max / legs',
         f"{h.get('voltage')} V / {h.get('wall_ratio')} / {h.get('wall_max')} m / {h.get('legs', 1)}",
         'DC supply voltage at full power (sets the current I = P / V the leads carry, section 4.8; the optimizer '
         'picks it, design variable heater_V); tube wall thickness / outer diameter; fixed wall of tubes over '
         'wall_max / wall_ratio OD; number of strips in series'],
        ['heater.density', f"{h.get('density', 1850.0)} kg/m3", 'element mass = cross-section area x block height x '
                                                               'density when the heater leads are modeled (section 4.8), '
                                                               'otherwise x (block height + t_top); costed at '
                                                               'heater_graphite_per_kg'],
        ['heater.area_ratio', f"{h['area_ratio']}", f"cavity radius {h['area_ratio'] * r_h:.3f} m; the optimizer "
                                                   "searches over it (section 9)"],
        ['heater.max_temperature', f"{h['max_temperature']} K", f"limit on the heater surface temperature "
                                                                f"({h['max_temperature'] - C2K:.0f} C)"],
        ['heater.max_power_per_m', f"{h['max_power_per_m']:,.0f} W/m", f"power cap = max_power_per_m x H = "
                                                                       f"{P_cap / 1e6:.2f} MW at H = {H:g} m"],
        ['heater.max_power', str(h.get('max_power')), 'sets the power cap directly, overriding the line above (used by '
                                                       'the power searches in cycle.py / optimize.py)'],
        ['heater.emissivity', f"{h.get('emissivity')}", 'one constant value for all wavelengths (gray); null = use the '
                                                        'graphite gray model (graphite_emissivity.gray) at the element '
                                                        'temperature'],
        ['heater.charge_hr', f"{h.get('charge_hr')}", 'target charge time [h] for the heater-power search'],
    ], widths=[1.7, 1.3, 4.1])

    doc.h3('Radiation from the heater')
    doc.p("The heater heats the block only by radiation to the cavity wall. For each axial ring we use the "
          "textbook result for two long concentric cylinders, one inside the other: the heater and the cavity wall. "
          "Both are gray (emissivity the same at all wavelengths). All radiation leaving the heater lands on the "
          "wall, so the view factor (the fraction of radiation leaving one surface that reaches another) from heater "
          f"to wall is 1 ({_ref('tinless.py', 'def _q_segs')}):")
    doc.eq(r'Q_i = \frac{\sigma\,(T_h^4 - T_{w,i}^4)\,A_{h,i}}'
           r'{\frac{1-\varepsilon_h}{\varepsilon_h} + 1 + \frac{A_{h,i}}{A_{w,i}}\,\frac{1-\varepsilon_{gr}(T_{w,i})}'
           r'{\varepsilon_{gr}(T_{w,i})}},\qquad A_{h,i} = \pi D_h\,\Delta z_i,\quad A_{w,i} = 2\pi r_{in,h}\,\Delta z_i',
           where='Q_i [W]: heat into ring i; sigma: Stefan-Boltzmann constant; T_h [K]: heater temperature (one '
                 'value for the whole heater); T_w,i [K]: temperature of the cavity-wall node of ring i; A_h,i, '
                 'A_w,i [m2]: heater and wall areas of ring i; D_h [m]: heater diameter; dz_i [m]: ring height; '
                 'eps_h, eps_gr: heater and wall emissivity. eps_gr (and eps_h when heater.emissivity is null) come '
                 'from the graphite gray model (properties.graphite_emissivity: graphite_emissivity.gray).')
    doc.p("Rings don't exchange radiation with each other, and we don't model the cavity floor and ceiling. So "
          "the power each ring receives depends only on its own wall temperature.")
    doc.h3('Heater temperature and power control')
    doc.p("The heater has two limits: a power cap P_max and a surface-temperature limit (heater.max_temperature). "
          "It runs at whichever one it hits first. Early in the charge the wall is cold, so the heater can push "
          "its full power at a moderate temperature (phase 1, power-limited). As the wall heats up, the heater "
          "has to run hotter to push the same power, until it reaches its temperature limit. From then on it "
          "stays at that limit and the power falls (phase 2, temperature-limited). At each time step "
          f"_solve_T_heater ({_ref('tinless.py', 'def _solve_T_heater')}) picks T_h from the wall temperatures at "
          "the start of the step:")
    _nl(doc, [
        'If the hottest wall node is already at or above heater.max_temperature: no heat this step (Q = 0).',
        'Otherwise, compute the total power at T_h = max_temperature. If that is at least P_max, the heater is '
        'power-limited (phase 1). Solve sum_i Q_i(T_h) = P_max for T_h with Brent\'s method (a standard '
        'bracketing root finder) between max T_w + 0.1 K and max_temperature, to within 1 K, in at most 50 '
        'iterations. If the power doesn\'t cross P_max in that range, use T_h = max_temperature.',
        'Otherwise the heater is temperature-limited (phase 2): T_h = max_temperature, and the power is whatever '
        'the wall takes at that temperature (less than P_max).',
    ])
    doc.p("All of the heater power goes into the block as radiation: the element has no losses inside the "
          "transient. The heater efficiency (economics.heater_eff / eta_in) is applied only in the plant energy "
          "accounting (sections 8, 9).")
    fig = _fig_heater_curve(h, H, cfg)
    if fig is not None:
        dP = getattr(_fig_heater_curve, 'dP', np.nan)
        doc.fig(fig, "Heater power per meter and heater temperature against cavity-wall temperature (the same at all "
                     "heights), from the equations above, for the example-case heater. Left of the knee the heater is at its "
                     "power cap (phase 1); right of it, at its temperature limit (phase 2). Charging slows sharply as "
                     "the wall gets close to the heater limit. The cavity area ratio barely changes the radiation "
                     f"exchange: between area ratios 3 and 7 the power differs by at most {dP * 100:.1f}%. The cavity "
                     "size matters in other ways: it sets the wall area the power spreads over (so how much hotter "
                     "the wall runs than the graphite behind it) and how much graphite the cavity displaces.",
                width=6.4, name=_figname('4.6'))
    if cy is not None:
        hm = cy.hm
        doc.p(f"Example design (section 8): heater {hm.heater.max_power / 1e3:,.0f} kW over {hm.H:.2f} m, cavity "
              f"radius {hm.r_in:.3f} m (area ratio {hm.area_ratio:.2f}), cell outer radius {hm.r_out:.3f} m, charge "
              f"{cy.t_charge_hr:.1f} h from {hm.T_min - C2K:.0f} C to a volume-average {hm.T_max - C2K:.0f} C. "
              "The run is shown in section 6.6.")
    doc.review(f"The heater has one temperature T_h along its whole length, so the power each ring gets follows "
               f"that ring's wall temperature ({_ref('tinless.py', 'def _q_segs')}). A real resistive element has "
               "the same current all along it, so it puts out roughly the same power per meter and its temperature "
               "varies instead. The model sends more power to cold rings, for example the top and bottom rings "
               "that carry the roof and floor losses. The cavity floor, ceiling and ring-to-ring radiation are also "
               "missing. We're sure of the code behavior; the effect on charge time is probably low to moderate, "
               "but we haven't run it.")
    doc.review(f"The power cap can be exceeded. If Brent's method can't bracket P_max, T_h falls back to "
               f"max_temperature and the total power is above P_max "
               f"({_ref('tinless.py', 'T_h = heater.max_temperature')}). This can only happen when one wall ring is "
               "much hotter than the rest. It should be rare, but the run doesn't report it when it does.")
    doc.review(f"The charge stops when the volume-average block temperature reaches T_max "
               f"({_ref('tinless.py', 'if T_avg_list[-1] >= T_block_max')}). The cavity wall can run far above "
               f"T_max, up to the heater limit ({h['max_temperature'] - C2K:.0f} C). Neither the optimizer's T_max cap "
               "nor any other check limits the cavity-wall temperature, and we don't model graphite loss "
               "(evaporation) from the heater cavity wall.")
    rows = [
        ['heater', 'heater temperature solve', 'Brent, xtol 1 K, maxiter 50', _ref('tinless.py', 'lambda Th: _total_q')],
        ['heater', 'heater solve bracket', '[max T_w + 0.1 K, T_h,max]', _ref('tinless.py', 'T_lo = T_inner_max + 0.1')],
        ['heater', 'heater fallback', 'T_h = T_h,max (power may exceed cap)', _ref('tinless.py', 'T_h = heater.max_temperature')],
        ['heater', 'heater power cap', f"max_power_per_m x H ({P_cap / 1e6:.2f} MW in the input file)",
         _ref('heater.py', 'def heater_max_power')],
        ['heater', 'heater-cell initial state', 'uniform T_min', _ref('build.py', 'np.full((nA, nR), float(m.T_min))')],
    ]
    return rows


def _fig_heater_curve(h, H, cfg):
    try:
        import matplotlib.pyplot as plt
        from scipy.optimize import brentq
        from .properties import graphite_emissivity
    except Exception:
        return None
    gr_emis = graphite_emissivity(cfg).gray
    sig = 5.67036713e-8
    from .heater import element
    r_h = element(h, H, float(cfg['storage']['T_min']))['r_h']
    D = 2 * r_h
    eps_el = h.get('emissivity')                     # None: graphite gray model at the element temperature
    eps_h_of = (lambda Tx: float(gr_emis(Tx))) if eps_el is None else (lambda Tx: float(eps_el))
    T_hmax = float(h['max_temperature'])
    Pm = float(h['max_power_per_m'])
    T_max = float(cfg['storage']['T_min']) + float(cfg['storage']['block_temp_range'])
    Tw = np.linspace(1300.0, T_hmax - 5.0, 160)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    curves = {}
    for ar in (3.0, float(h['area_ratio']), 7.0):
        P, Th = [], []
        for T in Tw:
            eg = float(gr_emis(T))
            R = lambda Tx: (1 - eps_h_of(Tx)) / eps_h_of(Tx) + 1 + (1 / ar) * (1 - eg) / eg     # noqa: E731
            q = lambda Tx: sig * (Tx ** 4 - T ** 4) * np.pi * D / R(Tx)                         # noqa: E731
            if q(T_hmax) >= Pm:
                t_ = brentq(lambda Tx: q(Tx) - Pm, T + 0.1, T_hmax, xtol=0.5)
                P.append(Pm); Th.append(t_)
            else:
                P.append(q(T_hmax)); Th.append(T_hmax)
        curves[ar] = (np.array(P), np.array(Th))
    P, Th = curves[float(h['area_ratio'])]
    ax[0].plot(_C(Tw), P / 1e3, c='C3', label=f"example-case heater, area ratio {h['area_ratio']}")
    ax[1].plot(_C(Tw), _C(Th), c='C3', label=f"example-case heater, area ratio {h['area_ratio']}")
    # sensitivity to the cavity size (used in the caption)
    P3, P7 = curves[3.0][0], curves[7.0][0]
    _fig_heater_curve.dP = float(np.max(np.abs(P3 - P7) / P7))
    for a in ax:
        a.axvline(T_max - C2K, c='0.5', lw=0.8, ls=':')
        a.text(T_max - C2K, 0.04, ' example-case T_max ', fontsize=7, color='0.4', ha='right',
               transform=a.get_xaxis_transform())
        a.set_xlabel('cavity wall temperature [C]')
        a.grid(alpha=0.3)
        a.legend(fontsize=7, loc='center left')
    ax[0].set_ylabel('heater power [kW per m of heater]')
    ax[0].set_title(f"power (cap {Pm / 1e3:.0f} kW/m)", fontsize=9)
    ax[1].set_ylabel('heater temperature [C]')
    ax[1].set_title(f"heater temperature (limit {T_hmax - C2K:.0f} C)", fontsize=9)
    fig.tight_layout()
    return fig


def _sec_deposition(doc, ctx, cfg, opt, cy):
    from . import deposition as dp
    _FIG['n'] = 0
    doc.h2('4.7 Deposition and degradation')
    doc.p("At these temperatures graphite slowly evaporates from the hot surface facing the stick (for carbide or "
          "tungsten surfaces, the metal does too). The vapor drifts across the gap and condenses on the cold, "
          "water-cooled stick. The deposit darkens the bare and inactive areas of the stick, so they absorb more "
          "heat that can't become electricity, and it lowers the cell efficiency. The model has two separate "
          "parts:")
    doc.bl([
        ('A rate model (thermal/deposition.py). It is evaluated at each step of a discharge and added up to a '
         'deposit thickness per cycle. It is a diagnostic only: it doesn\'t change the run it is computed in.'),
        ('A degradation state (D_c for the cells, D_b for the bare area; 0 = clean, 1 = fully degraded). It is '
         'applied to a whole run by changing the emissivity table and scaling the cell efficiency (build.py). The '
         'optimizer turns the deposit per cycle into a lifetime-average D (section 9.4).'),
    ])
    doc.h3('Transport model')
    doc.p("We treat the vapor as diffusing steadily, in one dimension, across a still layer of argon of width d "
          "(a stagnant film). At the emitter surface (the hot liner face) the vapor is at its saturation pressure. "
          "The stick is a perfect sink: every atom that reaches it sticks, so the concentration there is zero. "
          "The flux leaving the emitter is then scaled by the area ratio (emitter area / stick area) to give a "
          f"thickness growth rate on the stick ({_ref('deposition.py', 'def deposition_rate_tinless')}):")
    doc.eq(r'\bar{T} = \frac{T_e + T_{ps}}{2},\qquad h_C = \frac{D_{C\!-\!Ar}(\bar{T})}{d},\qquad '
           r'C_{sat} = \frac{P_C(T_e)}{R\,T_e},\qquad J_C = h_C\,C_{sat}\;\;[\mathrm{mol\,m^{-2}s^{-1}}]')
    doc.eq(r'\dot{\delta}_C = \frac{J_C\,(A_e/A_{ps})}{\rho_{m,gr}}\times 3.154\times10^{16}\;\;[\mathrm{nm/yr}],'
           r'\qquad \dot{\delta}_M = \frac{h_M\,P_M(T_e)/(R T_e)\,(A_e/A_{ps})}{\rho_{m,M}}\times 3.154\times10^{16}',
           where='T_e [K]: emitter (liner inner face) temperature; T_ps [K]: stick (cooling) temperature; T-bar [K]: '
                 'their mean, where the diffusivity is evaluated; d [m]: emitter-to-stick gap; D_C-Ar [m2/s]: '
                 'diffusivity of carbon vapor in argon; h_C [m/s]: mass-transfer coefficient; P_C [Pa]: carbon '
                 'vapor pressure; R: gas constant; C_sat [mol/m3]: saturated vapor concentration at the emitter; '
                 'J_C: molar flux of carbon; A_e/A_ps: emitter area / stick area; rho_m [mol/m3]: molar density of '
                 'the deposit; subscript M: the metal (Ta, Zr or W). 3.154e16 = 1e9 nm/m x 3.154e7 s/yr.')
    A_C, B_C = _log10_fit(dp.vapor_pressure_graphite)
    A_T, B_T = _log10_fit(dp.vapor_pressure_tac_ta)
    A_Z, B_Z = _log10_fit(dp.vapor_pressure_zrc_zr)
    A_W, B_W = _log10_fit(dp.vapor_pressure_tungsten)
    DC0 = dp.diffusion_coefficient_carbon_argon(298.0)
    DW0 = dp.diffusion_coefficient_tungsten_argon(298.0)
    nC = np.log(dp.diffusion_coefficient_carbon_argon(2000.0) / DC0) / np.log(2000.0 / 298.0)
    doc.p("The vapor pressures and diffusivities below are recovered from the code when this document is built. "
          "The vapor pressures rise very steeply with temperature (log P falls as 1/T), which is why the emitter "
          "temperature controls the deposition rate.")
    doc.table(['quantity', 'expression / value (from the code)', 'source in code'], [
        ['carbon vapor pressure P_C', f"log10 P [Pa] = {A_C:.3f} - {B_C:,.0f} / T   ('Brewer et al.')",
         _ref('deposition.py', 'def vapor_pressure_graphite')],
        ['Ta over C-saturated TaC', f"log10 P [Pa] = {A_T:.3f} - {B_T:,.0f} / T", _ref('deposition.py', 'def vapor_pressure_tac_ta')],
        ['Zr over ZrC', f"log10 P [Pa] = {A_Z:.3f} - {B_Z:,.0f} / T   ('Pollock')", _ref('deposition.py', 'def vapor_pressure_zrc_zr')],
        ['W', f"log10 P [Pa] = {A_W:.3f} - {B_W:,.0f} / T   ('Plante & Sessoms')", _ref('deposition.py', 'def vapor_pressure_tungsten')],
        ['C in Ar diffusivity', f"{DC0:.2e} (T/298)^{nC:.2f} m2/s (includes a x3.5 factor labeled 'from CFD studies' in the code)",
         _ref('deposition.py', 'def diffusion_coefficient_carbon_argon')],
        ['metal in Ar diffusivity (all metals)', f"{DW0:.2e} (T/298)^{nC:.2f} m2/s (includes x3.5)",
         _ref('deposition.py', 'def diffusion_coefficient_tungsten_argon')],
        ['C through W (solid)', '9.22e-7 exp(-169805 / (R T)) m2/s (Buhsmer & Crayton)',
         _ref('deposition.py', 'def diffusion_coefficient_carbon_tungsten')],
        ['molar densities', f"graphite {dp.gr_rho_molar(0):,.0f}, TaC {dp.tac_rho_molar(0):,.0f}, ZrC "
                            f"{dp.zrc_rho_molar(0):,.0f}, W {dp.w_rho_molar(0):,.0f} mol/m3", _ref('deposition.py', 'def gr_rho_molar')],
        ['C solubility in W', f"{_dflt(dp.deposition_rate_tinless, 'f_C_sol_W')} (mole fraction, at a_C = 1)",
         _ref('deposition.py', 'f_C_sol_W=0.003')],
        ['argon pressure', f"P_total = {_dflt(dp.deposition_rate_tinless, 'P_total')} Pa: accepted but not used",
         _ref('deposition.py', 'P_total=101325')],
    ], widths=[1.8, 3.7, 1.6], size=8)
    doc.h3('Surface materials')
    doc.p("The code has options for what the emitter surface is made of. They differ in what evaporates and in "
          "what stands between the graphite and the gap:")
    doc.bl([
        'Graphite, TaC, ZrC: the carbon flux is that of saturated graphite at T_e. A carbide sitting on graphite '
        'is taken as saturated with carbon (carbon activity 1, meaning carbon is as available as in pure '
        'graphite), so a carbide coating doesn\'t reduce carbon deposition. TaC and ZrC add a metal (Ta or Zr) '
        'vapor term.',
        'Tungsten foil (thickness th_w) in front of the liner: carbon has to dissolve into the W and diffuse '
        'through it before it can evaporate. The resistance of the solid and the resistance of the gas gap act '
        'in series, like two resistors. k_s = C_W / C_sat is the partition coefficient, the ratio of carbon '
        'concentration in the tungsten to that in the saturated gas:',
    ])
    doc.eq(r'J_C = \frac{h_C\,D_{C,W}\,C_{W}}{t_W\,h_C + D_{C,W}\,k_s},\qquad C_W = \rho_{m,W}\,x_{C,sol},\qquad '
           r'k_s = C_W / C_{sat}',
           where='D_C,W [m2/s]: diffusivity of carbon in solid tungsten; C_W [mol/m3]: carbon concentration in the '
                 'tungsten at saturation; x_C,sol: carbon solubility in W (mole fraction); t_W [m]: foil thickness '
                 '(th_w); rho_m,W [mol/m3]: molar density of W.')
    doc.bl(['w_shell (a solid W liner): the same series form, with the carbon loading set by the face toward the '
            'graphite, at T_graphite. The tinless model doesn\'t use it.'])
    m0 = cy.m if cy is not None else _geom_model(ctx)
    if m0 is not None:
        dk = m0.dep_kwargs
        doc.p(f"Values the model uses now (set in {_ref('build.py', 'dep_kwargs = dict(')}). The liner and stick are "
              "square, so the gap and area ratio use the radii of circles with the same perimeter (equivalent-circle "
              "radii, internal to this 1-D model):")
        doc.kv([
            ('surface_material', f"{dk['surface_material']} (liner {cfg.get('liner_material')}, tungsten foil "
                                 f"{cfg['powerstick'].get('tungsten_foil', False)})"),
            ('gap d', f"{dk['d'] * 1e3:.1f} mm  = r_liner,eff - r_ps,eff (equivalent-circle radii)"),
            ('area ratio A_e / A_ps', f"{dk['area_ratio']:.3f}  = r_liner,eff / r_ps,eff"),
            ('T_ps', f"{dk['T_ps']:.0f} K (powerstick cooling temperature)"),
            ('emitter temperature T_e', 'mean liner inner-face temperature over the active rings at the start of the '
                                        f"step ({_ref('tinless.py', 'def _dep_T_emitter')})"),
        ], w0=2.0)
        fig = _fig_dep_rate(dk, cy)
        if fig is not None:
            doc.fig(fig, "Deposition rate on the stick against emitter temperature, with the gap and area ratio in "
                         "use, for each surface option in the code. The liner in use is graphite, so only carbon "
                         "deposits. With a 25 um tungsten foil the carbon rate is the same as for bare graphite "
                         "(markers on the black line): in this series model the resistance of diffusion through the "
                         "solid foil is negligible next to the gas gap, so the foil only adds tungsten deposit. "
                         "Shaded band: the range of liner inner-face temperatures in the example discharge (when the "
                         "document is built with one).", width=6.0,
                    name=_figname('4.7'))
    doc.h3('Accumulation over a run')
    doc.p(f"While the stick is in, the rate is evaluated once per step ({_ref('tinless.py', '_T_e = self._dep_T_emitter')}). "
          "Once the stick is removed the rate is 0, and that includes the step in which the cutoff is crossed. The "
          "deposit per discharge is the rate integrated over time with the trapezoid rule, over the recorded times "
          f"({_ref('tinless.py', 'dep_C_nm     = np.trapz')}):")
    doc.eq(r'\delta_{run}\;[\mathrm{nm}] = \frac{1}{3.154\times10^{7}}\int_0^{t_{end}}\dot{\delta}(t)\,dt\qquad'
           r'(\dot{\delta}\ \mathrm{in\ nm/yr},\ t\ \mathrm{in\ s})')
    if cy is not None:
        r = cy.r_dis
        doc.p(f"Example discharge: {float(r['dep_total_nm']) * 1e3:.3f} pm per cycle "
              f"(carbon {float(r['dep_C_nm']) * 1e3:.3f} pm, metal {float(r['dep_metal_nm']) * 1e3:.3f} pm).")
    doc.h3('Degradation state')
    from . import deposit_optics as DO
    dpo = dict(opt.get('deposition') or {})
    mdl = str(dpo.get('model', 'film'))
    d_rep_ex = float(dpo.get('cell_replace_nm', 1.0))
    d_cln_ex = float(dpo.get('bare_clean_nm', 0.1))
    doc.p("The deposit acts on a run through a degradation state, set in the config as "
          f"cfg['degradation'] = {{'cell_nm': d_c, 'bare_nm': d_b}} ({_ref('build.py', 'deg = cfg.get(')}): the "
          "deposit on the cell-covered area and on the bare area, in nm of a uniform carbon film of density "
          "2.0 g/cm3 (1 nm = 200 ng/cm2). The rate model counts carbon at the graphite density (1.86 g/cm3), so its "
          f"thickness is multiplied by {DO.MODEL_RHO_C / DO.FILM_RHO:.3f} first "
          f"({_ref('deposit_optics.py', 'def film_nm')}). Since 2026-12-30 the deposit's effect comes from "
          "thin-film optics (transfer-matrix calculations averaged over angle and polarization, weighted by a "
          "blackbody at the emitter temperature; docs/carbon_deposit_optical_model.md). The deposit is a weak "
          "absorber: about 2 % of the light at 1 nm and about 19 % at 10 nm. It acts in three ways "
          f"({_ref('deposit_optics.py', 'def degrade_table')}):")
    doc.bl([
        "It lowers the cells' sub-bandgap reflectance, so light that the back reflector should return to the "
        "liner is absorbed as heat instead. This is most of the efficiency loss.",
        "It absorbs part of the above-gap light before the semiconductor can use it. That light is also heat.",
        "It raises the emissivity of the gold surfaces: the inactive cell area (deposit d_c) and the bare stick "
        "area (deposit d_b; with the gas director on, the bare area is the gas directors, which get the full "
        "rate model deposit).",
    ])
    doc.eq(r"a_{below}' = \min\left(1,\ a_{below} + A_s\,(1 - e^{-d_c/d_s})\right),\qquad "
           r"P_{el}' = \eta_{inband}\,Q_{above}\,\left(1 - k_t A_i\,(1 - e^{-d_c/d_i})\right),\qquad "
           r"\varepsilon_{gold}' = \varepsilon_{gold} + a\,d + b\,d^2",
           where="a_below: the active cells' absorptance in the below-gap band(s) (1 - R_sub); the above-gap "
                 "absorptance is unchanged; A_s, d_s, A_i, d_i: fit constants by emitter temperature (1600, 2000, "
                 "2400 C, linear between, held at the ends) and cell front (anti-reflection coated, the default, or "
                 "uncoated), scaled for the bin edge (x1.18 / 1.00 / 0.85 on A_s and x1.09 / 1.00 / 0.86 on A_i at "
                 "1.0 / 1.3 / 1.6 um); k_t: 1.1 for 2- and 3-junction cells (the series current follows the junction "
                 "that loses most), else 1; a, b: gold fit by emitter temperature, valid to 30 nm (held there), "
                 "added to the input-file emissivity in every band (d = d_c on the inactive area, d_b on the bare "
                 "area). The curtain gap never changes.")
    doc.p("Everything the deposit absorbs ends up in the cells as heat, so it goes to the stick cooling water and the "
          "heat rejection with the rest of the waste heat. The fit constants are taken at the liner inner-face "
          "temperature of the target flux (the design emitter temperature for the optimized cell cases). For the "
          "fitted and flat cell efficiencies, which are per heat absorbed by clean cells, the efficiency applies to "
          "the clean-equivalent absorbed heat, so the extra below-gap heat makes no electricity "
          f"({_ref('cells.py', 'dep_below_ratio')}). deposition.optical_factor multiplies the deposit in the optics: "
          "1 for amorphous carbon (the fits), about 4 bounds graphite-like carbon. deposition.rate_factor multiplies "
          "the rate model's deposit.")
    T_ex = 2000.0
    lam_ex = float(cfg['emissivity_tables'][0]['value'][0][0][1])
    pex = DO.cell_params(T_ex, dpo.get('cell_front', 'coated'), lam_ex)
    trows = [[f"{d:g}", f"{float(DO.dA_below(d, pex)):.4f}", f"{float(DO.f_dep(d, pex)) * 100:.2f}%",
              f"{float(DO.d_eps_gold(d, T_ex)):.4f}"] for d in sorted({0.1, d_cln_ex, d_rep_ex, 2 * d_rep_ex, 10.0})]
    doc.p(f"The effects at a {T_ex:.0f} C emitter and the input-file bin edge ({lam_ex:g} um), "
          f"{dpo.get('cell_front', 'coated')} cells, single junction. The cells are replaced at {d_rep_ex:g} nm and "
          f"the bare area cleaned at {d_cln_ex:g} nm (deposition.cell_replace_nm, bare_clean_nm):")
    doc.table(['deposit (nm)', 'below-gap absorptance rise', 'above-gap light lost', 'gold emissivity rise'],
              trows, widths=[1.2, 1.9, 1.7, 1.7])
    doc.p("On a 2J_SS cell at R_sub 0.98 this costs about 0.6-0.7 points of cell efficiency per 0.1 nm, and about "
          "5-6 points at 1 nm. The block is always sized with the clean table, so a degraded model has exactly the "
          "same geometry as a clean one. How the deposit is averaged over the plant life is in section 9.4: it rises "
          "and resets with each replacement and cleaning (a saw-tooth), and it is represented by one run at 2x the "
          "mean deposit.")
    doc.p(("The linear model before 2026-12-30. ", {'bold': True}),
          "deposition.model 'linear' keeps the old rule: cfg['degradation'] = {'cell': D_c, 'bare': D_b, 'emis_end'}, "
          "D = deposit / d_dead with d_dead 10 nm, the cell efficiency x (1 - D_c), the bare and inactive emissivities "
          "moving linearly to e_end = 0.7, and the thresholds cell_replace_D and bare_clean_D. "
          f"This build: '{mdl}'.")
    doc.p(("Switching deposition off. ", {'bold': True}),
          "The optimizer input deposition.surfaces (batch case key deposition) sets where the deposit lands: 'all' "
          "(the default), 'bare' (the cells stay clean: D_c = 0, no efficiency loss, no darkening of the inactive "
          "area and no cell replacements; the bare area still darkens and is cleaned) or 'none' (no deposit on the "
          "stick: D_c = D_b = 0, no replacements or cleanings). The rate model above still runs; its result is "
          "just not applied. Use it to see what deposition costs, or for a stick design that keeps the cells "
          f"clean. This build: '{opt.get('deposition', {}).get('surfaces', 'all')}'.")
    from . import gas_curtain as GC
    _gf = GC.settings(cfg)['cell_deposition_factor']
    doc.p(("Gas director. ", {'bold': True}),
          "The batch deposition setting 'gas_director:<factor>' (section 9.8) puts the gas director on the stick "
          "(section 4.5) and multiplies the deposit on the cell-covered area by the factor; the bare area gets the "
          "rate model's deposit as before. The factor is an assumption to sweep, not a result of the rate model: "
          f"the input-file default is gas_curtain.cell_deposition_factor = {_gf:g} (a CFD estimate for 1 mm slots "
          "at 5 m/s), and the deposition batch runs 0.1 and 0.01. It applies with deposition.surfaces 'all' only. "
          "A smaller cell deposit stretches the time between cell replacements by 1 / factor; how that changes the "
          f"maintenance schedule is in section 9.4 ({_ref('optimize.py', 'def deposition_schedule')}).")
    doc.review("The rate is evaluated at the plain average liner temperature over the active rings "
               f"({_ref('tinless.py', '_T_e = self._dep_T_emitter')}). The rate rises exponentially with temperature "
               f"(about x2 per {np.log10(2) * 2100 ** 2 / B_C:.0f} K near 2100 K). So if the liner is hotter at one "
               "end than the other, the hot end contributes far more than the cold end takes away, and the rate at "
               "the average temperature underestimates the average rate. Computing the rate ring by ring and "
               "averaging by area would fix it. We're sure of the code; how much it matters depends on the liner's "
               "top-to-bottom temperature difference.")
    doc.review("Transport model: the vapor diffuses through still argon across the whole liner-stick gap into a "
               "perfect sink. Both diffusivities carry a x3.5 enhancement credited to CFD studies; we keep it, but "
               "its source and the range where it applies aren't documented and should be. There is no pressure "
               f"dependence: P_total is accepted but unused ({_ref('deposition.py', 'P_total=101325')}), although "
               "gas diffusivity goes as 1/P, so an argon fill pressure other than 1 atm would scale the result "
               "directly. There is no Stefan flow (the bulk gas motion the evaporation itself drives) and no "
               "buoyant convection beyond what the x3.5 factor covers.")
    doc.review(f"The carbon vapor pressure fit, log10 P = {A_C:.3f} - {B_C:,.0f}/T Pa, gives about "
               f"{dp.vapor_pressure_graphite(2840):.1f} Pa at 2840 K. As a sanity check, the handbook total carbon "
               "vapor pressure is about 1 Pa near 2840 K (CRC), so the fit looks about 3x high. That would "
               "overpredict deposition. It's unclear whether the fit is for C1 (single atoms) or all carbon species; "
               "the model deposits every mole as one C atom. We have low to medium confidence in this comparison: "
               "please check the source.")
    doc.review(f"The metal diffusivity {DW0:.1e} m2/s at 298 K is used for Ta, Zr and W. It looks 5-10x lower than "
               "a kinetic-theory estimate for a metal atom in argon (low confidence: a rough estimate). It doesn't "
               "affect the graphite liner in use, but it does affect the TaC and W options.")
    doc.review("Only the liner inner face is a vapor source. The vanes and the cavity wall of the block are hotter "
               "and larger, and sit in the same argon, but are not considered. The liner gap is assumed to be the "
               "only path to the stick. The deposit is spread evenly over the stick, so cells and bare area get "
               "the same thickness. The optics treat the deposit as a uniform amorphous-carbon film: below about "
               "0.3 nm it is really scattered clusters that absorb up to about 2x less per unit mass, so the fits "
               "may overstate the loss at the thinnest deposits, and graphite-like carbon absorbs about 4x more per "
               "nm. The real value is meant to come from the MTR deposition test.")
    rows = [
        ['deposition', 'deposition rate evaluation', 'once per step, start-of-step mean liner T',
         _ref('tinless.py', '_T_e = self._dep_T_emitter')],
        ['deposition', 'deposit integration', 'trapezoid over recorded times / 3.154e7 s/yr',
         _ref('tinless.py', 'dep_C_nm     = np.trapz')],
        ['deposition', 'gas diffusivity enhancement', 'x3.5 (C and metal)', _ref('deposition.py', 'conv_factor = 3.5')],
        ['deposition', 'deposit optics fits', 'thin film, coated cells, k_t 1.1 for tandems',
         _ref('deposit_optics.py', 'def degrade_table')],
    ]
    return rows


def _fig_dep_rate(dk, cy):
    try:
        import matplotlib.pyplot as plt
        from .deposition import deposition_rate_tinless as rate
    except Exception:
        return None
    T = np.linspace(1700.0, 2600.0, 120)
    base = dict(T_ps=dk['T_ps'], d=dk['d'], area_ratio=dk['area_ratio'])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for lab, kw, c, sty in (('graphite or TaC: carbon (in use)', dict(surface_material='graphite'), 'k',
                             dict(lw=2.4)),
                            ('W foil 25 um: carbon', dict(surface_material='tungsten', th_w=25e-6), 'C0',
                             dict(lw=1.0, ls='none', marker='o', ms=3, markevery=8)),
                            ('TaC: tantalum', dict(surface_material='tac'), 'C1', dict(ls='--')),
                            ('W foil: tungsten', dict(surface_material='tungsten', th_w=25e-6), 'C9', dict(ls='--'))):
        key = 'metal' if lab.endswith('tantalum') or lab.endswith('tungsten') else 'C'
        y = np.array([rate(t, **base, **kw)[key] for t in T])
        ax.semilogy(_C(T), np.maximum(y, 1e-12), c=c, label=lab, **sty)
    if cy is not None:
        on = np.asarray(cy.r_dis['ps_active'], bool)
        tl = np.asarray(cy.r_dis['T_liner'], float)[on]
        tl = tl[np.isfinite(tl) & (tl > 0)]
        if tl.size:
            ax.axvspan(_C(tl.min()), _C(tl.max()), color='C2', alpha=0.15, label='example liner inner face')
    ax.set_xlabel('emitter temperature T_e [C]')
    ax.set_ylabel('deposition rate on the stick [nm/yr]')
    ax.set_title(f"gap {dk['d'] * 1e3:.0f} mm, area ratio {dk['area_ratio']:.2f}, T_ps {dk['T_ps']:.0f} K", fontsize=9)
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


# ==========================================================================
# 6. Transient simulation
# ==========================================================================
def sec_transient(doc, ctx):
    cfg, opt, cy = ctx['base_cfg'], ctx['opt'], ctx.get('cy')
    from . import sizing as S
    from .tinless import TinlessSimulation as TS
    from .components import StorageModule
    _FIG['n'] = 0
    rows = []
    dts = float(opt.get('fidelity', {}).get('dt_scale', 1.0))
    doc.h1('6. Transient simulation')
    doc.p("We simulate a cycle as two separate time runs (transients) on two cells (section 1.2): the discharge of "
          "the stick cell, with the stick in its cavity, and the charge of the heater cell. Both step the block "
          "temperature field T(z, r) (height z, radius r) forward in time. At each step we first work out the heat "
          "exchange at the cavity wall: radiation out to the stick through the vanes and liner, or in from the "
          "heater. We treat it as quasi-steady: computed for the current wall temperatures as if nothing were "
          "changing, then held fixed while the conduction solver (section 4.1) moves the block forward one step. "
          "This assumes the liner, vanes and heater settle much faster than the block changes: in the model they "
          "have no heat capacity at all (review item in 6.2). Around the discharge, a sizing loop (6.7) sets T_min and the block volume. This section covers "
          "what is repeated and in what order, the step sizes, the stopping rules, and what is recorded.")
    fig = flowchart({
        'y': (3.7, 7.0, 'Inputs: input file (dt_*, sub_steps, end_time, T_min, swing, flux target,\n'
                        'heater, tank) + optimizer fidelity (dt_scale, tolerances)', 'io'),
        'b': (3.7, 5.9, 'build_tinless: stick cell, mesh, vanes (ray-traced anchors),\nblock at uniform T_max', 'proc'),
        'd': (2.4, 4.6, 'Discharge transient (6.2)\nstick in until T_avg = T_min', 'loop'),
        's': (5.9, 4.6, 'Shade-open sizing (6.7)\nT_min, volume factor', 'loop'),
        'k': (0.95, 3.3, 'roof/floor sink\n(provisional\nplant, 5, 6.8)', 'proc'),
        'h': (3.1, 3.3, 'build_heater: same graphite\nvolume, block at uniform T_min', 'proc'),
        'c': (3.1, 2.05, 'Charge transient (6.6)\nheater until T_avg = T_max', 'loop'),
        'o': (5.3, 0.75, 'stick energy and power, deposition,\ncharge time, heater energy\n-> sections 5, 8, 9', 'out'),
    }, [('y', 'b'), ('b', 'd'), ('d', 's', 'run'), ('s', 'b', 'new T_min, V', 0.25), ('k', 'd'), ('k', 'c'),
        ('d', 'h', 'final design'), ('h', 'c'), ('c', 'o'), ('s', 'o', 'final run')], size=(7.4, 7.5))
    doc.fig(fig, 'How the transients fit together. Green: loops in time or iteration; blue: one-off computations.',
            width=5.6, name=_figname('6'))

    # ---------------------------------------------------------------- 6.1 inputs
    doc.h2('6.1 Inputs and settings')
    rk = dict(end_time=cfg['end_time'], dt_short=cfg['dt_short'], dt_medium=cfg['dt_medium'], dt_long=cfg['dt_long'],
              dt_short_duration=cfg.get('dt_short_duration', 3600), sub_steps=cfg['sub_steps'])
    doc.p("The time-step and run settings come from the input file. The optimizer evaluates many designs, so it "
          "runs them with coarser settings to save time; we call this screening. The last column shows what "
          f"screening changes (dt_scale = {dts:g} multiplies the time steps).")
    doc.table(['setting', 'input file', 'meaning in the code', 'optimizer screening'], [
        ['end_time', f"{rk['end_time']:,} s ({rk['end_time'] / 3600:.1f} h)",
         'longest discharge simulated; the optimizer uses max(end_time, 4 x duration)', 'same rule'],
        ['dt_short', f"{rk['dt_short']} s", 'time step for the first dt_short_duration seconds, while the vanes are '
                                             'fully closed (by default), and for the whole charge', f"x{dts:g}"],
        ['dt_medium', f"{rk['dt_medium']} s", 'time step while the vanes regulate', f"x{dts:g}"],
        ['dt_long', f"{rk['dt_long']} s", 'time step while the vanes are fully open, and after the stick is removed',
         f"x{dts:g}"],
        ['dt_short_duration', f"{rk['dt_short_duration']} s", 'length of the starting period run at dt_short',
         'not scaled'],
        ['dt_at_shade_limit', '(argument)', 'time step while the vanes are fully closed; None means use dt_short',
         f"dt_long x {dts:g}"],
        ['sub_steps', f"{rk['sub_steps']}", 'minimum number of conduction sub-steps per step (raised automatically '
                                            'when needed for stability, section 4.1)', 'same'],
        ['stop_at_cutoff', '(argument)', 'end the discharge as soon as the stick is removed (skip the conduction-only '
                                         'tail, 6.5)', 'True'],
        ['storage.T_min', f"{cfg['storage']['T_min']} K", 'block-average temperature at which the stick is removed '
                                                         '(T_ps_cutoff); starting guess for the sizing loop',
         'T_max - swing_guess'],
        ['storage.avg_flux', f"{cfg['storage']['avg_flux']} W_t/cm2", 'target cell flux the vanes hold', 'design variable'],
        ['tank.block_axial_losses', f"{cfg.get('tank', {}).get('block_axial_losses', True)}",
         'take roof and floor losses out of the top and bottom rings in both runs', 'True'],
    ], widths=[1.35, 1.1, 3.3, 1.35], size=8)
    doc.p("Screening values come from optimize._run_kw "
          f"({_ref('optimize.py', 'return dict(dt_scale=dts, dt_at_shade_limit')}). The notebook, cycle.py and the "
          "example in section 8 use the input-file values: dt_scale = 1, dt_at_shade_limit = None, and the "
          "conduction-only tail is kept.")

    # ---------------------------------------------------------------- 6.2 discharge
    doc.h2('6.2 Discharge loop')
    doc.p("The discharge runs in ", ("TinlessSimulation.run_simulation", {'mono': True}),
          f" ({_ref('tinless.py', 'def run_simulation')}), called through ", ('sizing.run_discharge', {'mono': True}),
          f" ({_ref('sizing.py', 'def run_discharge')}).")
    doc.h3('Starting state')
    doc.bl([
        f"Every node of the block starts at T_max = T_min + swing, where the swing is the design temperature drop "
        f"over a discharge ({_ref('build.py', 'np.full((n_ax_tot, num_rad), float(T_max))')}). We don't start from "
        "the temperature field the charge leaves, and we don't let the block even out during a hold period.",
        'A radiation calculation at t = 0 fills record 0 (fluxes, vane position, liner temperature, deposition '
        'rate). The stick is in: ps_active[0] = True.',
        'The vanes control the flux when the shade exists and a flux target is set (both true in the current '
        'design).',
    ])
    doc.p("The block average temperatures used for the cutoff and recorded in the results are weighted by ring "
          "volume: ring cross-section times ring height. Density isn't included, so they are volume averages, not "
          f"mass or energy averages ({_ref('tinless.py', '_Tavg = lambda T_d')}). T_inner and T_outer are the "
          "cavity-wall and outer-node temperatures averaged over height:")
    doc.eq(r'\bar{T} = \frac{\sum_{j,k} (r_{k+1}^2 - r_k^2)\,\Delta z_j\,T_{jk}}{\sum_{j,k}(r_{k+1}^2 - r_k^2)\,\Delta z_j},'
           r'\qquad T_{inner} = \frac{\sum_j \Delta z_j\,T_{j,0}}{\sum_j \Delta z_j},\qquad '
           r'T_{outer} = \frac{\sum_j \Delta z_j\,T_{j,n_R-1}}{\sum_j \Delta z_j}')
    doc.h3('One step (stick in)')
    doc.p("Each time step does the following, in this order:")
    _nl(doc, [
        'Radiation and vane control, using the wall temperatures at the start of the step, T_w = T[:, 0] (the '
        'innermost radial node of each ring; sections 4.2-4.4). The vane model works from full radiation solutions '
        'at three fixed vane angles, called anchors: closed (0 deg), 10 deg and open (90 deg). Each step it solves '
        'the 10 deg anchor first, then whichever of closed or open brackets the flux target, and finds the vane '
        'position s that holds the target (6.4). It returns, for each ring: the heat leaving the block, Q_rad (all '
        'rings, the lower zone below the liner included); the heat the cells absorb, Q_cell; the liner '
        'temperatures; and dQ_rad/dT_w, how fast Q_rad changes with each wall temperature '
        f"({_ref('axial.py', 'def step(self, T_dist, control)', 2)}).",
        'Electrical power per active ring: P_i = Q_cell,i x eta(T_liner,in,i, q_i) x (1 - D_c), with eta the cell '
        'efficiency at that ring\'s liner inner-face temperature and cell flux (section 4.5).',
        'Choose the time step dt from the time and the vane state (6.3).',
        'Compute the roof/floor loss Q_sink(T) at the start-of-step temperatures and hold it for the step (6.8).',
        f"Conduction update ({_ref('tinless.py', 'dQ_dTw=-_D_eff')}): storage.update_temps(T, -Q_rad, dt, sub_steps, "
        "dQ_dTw, Q_out = Q_sink). The step is split into sub-steps. In each one, conduction inside the block is "
        "explicit (computed from the temperatures at the start of the sub-step). The heat leaving the wall is "
        "implicit: it is updated with the new wall temperatures, using the straight-line estimate from dQ_rad/dT_w "
        "(equation below). This mix of explicit and implicit terms is called IMEX (section 4.1). The wall heat has to be "
        "implicit because radiation between rings acts like a very high conductivity (order 1e3 W/m-K, section "
        "4.1), which would make an explicit update unstable.",
        'Advance the time, t <- t + dt, and test the stick-removal cutoff (6.5).',
        'Record the step (6.9) and, while the stick is in, the deposition rate (4.7). Save a snapshot of the whole '
        'field when one is due (every 600 s, which in practice means every step).',
    ])
    doc.p("Heat into the wall of ring j partway through a step (negative while discharging). It starts at the "
          "radiation result and is corrected linearly as the wall temperatures change:")
    doc.eq(r'Q_{w,j}(\tau) =-Q_{rad,j} - \sum_{k} \frac{\partial Q_{rad,j}}{\partial T_{w,k}}\,'
           r'\left(T_{w,k}(\tau) - T_{w,k}(t)\right),\qquad t \leq \tau \leq t + \Delta t',
           where='Q_w,j [W]: heat into the wall of ring j at time tau within the step; Q_rad,j [W]: heat leaving '
                 'ring j from the start-of-step radiation solve; dQ_rad,j/dT_w,k [W/K]: its sensitivity to the wall '
                 'temperature of ring k (the Jacobian matrix); T_w,k(tau) [K]: wall temperature of ring k. In the '
                 'vane model the Jacobian is blended in s between the anchors, each computed with its vanes fixed: '
                 'the vane position is frozen during the step.')
    fig = flowchart({
        'i': (3.7, 10.5, 'build: block T = T_max (uniform); sink = cell_loss_sink(m)\n'
                         'record 0: radiation step at t = 0', 'io'),
        'w': (3.7, 9.5, 't < end_time ?', 'dec'),
        'z': (6.4, 9.5, 'final snapshot,\ndeposit integral,\nreturn results', 'out'),
        'a': (3.7, 8.6, 'stick in ?', 'dec'),
        'c': (6.4, 8.6, 'conduction-only:\nQ_rad = 0, f = 0\ndt = dt_long', 'proc'),
        'r': (3.7, 7.35, 'Radiation + vane control at T_w(t)\n10 deg anchor + closed or open anchor\n'
                         's = 0 | Brent on s | s = 2\nQ_rad (rings), Q_cell, T_liner, dQ/dT_w', 'loop'),
        'e': (3.7, 6.1, 'P_elec = sum Q_cell eta(T_L, q) (1 - D_c)\ndt rule (6.3)', 'proc'),
        'k': (3.7, 5.15, 'Q_sink(T) on top / bottom rings (held)', 'proc'),
        'u': (3.7, 4.2, 'update_temps: n_sub = max(sub_steps, stability)\nexplicit conduction + implicit '
                        'linearized wall flux - Q_sink', 'loop'),
        't': (3.7, 3.3, 't += dt;  T = T_new', 'proc'),
        'x': (3.7, 2.4, 'T_avg(T_new) <= T_min\nand stick in ?', 'dec'),
        'o': (6.4, 2.4, 'stick out;\nt_ps_removed = t\n(stop_at_cutoff -> exit)', 'out'),
        'g': (3.7, 1.15, 'record step k (+ deposition rate)', 'proc'),
        'n': (0.65, 5.8, 'next\nstep', 'loop'),
    }, [('i', 'w'), ('w', 'a', 'yes'), ('w', 'z', 'no'), ('a', 'r', 'yes'), ('a', 'c', 'no'), ('r', 'e'), ('e', 'k'),
        ('c', 'k', '', -0.3), ('k', 'u'), ('u', 't'), ('t', 'x'), ('x', 'o', 'yes'), ('x', 'g', 'no'), ('o', 'g'),
        ('g', 'n', '', -0.25), ('n', 'w', '', -0.25)], size=(7.4, 11.0))
    doc.fig(fig, 'Discharge time loop (TinlessSimulation.run_simulation).', width=5.7, name=_figname('6'))
    doc.review("Uniform starting temperatures: the discharge starts at a uniform T_max "
               f"({_ref('build.py', 'np.full((n_ax_tot, num_rad), float(T_max))')}) and the charge at a uniform "
               f"T_min ({_ref('build.py', 'np.full((nA, nR), float(m.T_min))')}). So the cycle isn't closed. In "
               "reality the charge leaves the graphite near the cavity hotter than the outside, the discharge "
               "leaves it colder, and the block evens out during holds, which we don't simulate. The volume average "
               "is right. But the temperature field late in the discharge decides when the vanes open fully, and "
               "that opening point is what the sizing is based on (6.7). So T_min and the block volume depend on "
               "this assumption. We're sure of the code; the effect on T_min is unknown, plausibly tens of K. "
               "Suggest one closed-cycle test.")
    doc.review("Quasi-steady radiation: the liner, vanes and liner-bottom pad have no heat capacity, and the vane "
               "position is frozen within a step. Inside the step, the wall heat follows the straight-line estimate "
               f"for fixed vanes ({_ref('axial.py', "dQ_dTw=self._bl(sols, lambda so, i: so['dQ_dTw']")}), not the controller. So the heat actually "
               "removed (storage.last_Q_wall) differs from the recorded start-of-step Q_rad, and the sum of "
               "Q_rad x dt (used for E_rad, eta_block and heat rejection) isn't exactly the block's energy loss. "
               "We estimate the difference is below 1% at the input-file steps, growing with dt_scale. "
               "Neither last_Q_wall nor the update's energy error is recorded; recording them would give an "
               "energy-balance check.")

    # ---------------------------------------------------------------- 6.3 dt
    doc.h2('6.3 Time-step rules')
    doc.p("Short steps are needed where the heat flow changes quickly, and long steps save time where it "
          "doesn't. The model uses the vane state as its guide. The time step dt is chosen after the step's "
          "radiation solve, from the vane state just computed "
          f"({_ref('tinless.py', 'if t < dt_short_duration')}). The first rule that matches is used:")
    dsl = 'dt_at_shade_limit if given, else dt_short'
    doc.table(['#', 'condition', 'dt', 'input file / screening value'], [
        ['1', 't < dt_short_duration', 'dt_short', f"{rk['dt_short']} s / {rk['dt_short'] * dts:g} s"],
        ['2', 'vanes fully closed (f_shade == f_shade_max, s = 0)', dsl,
         f"{rk['dt_short']} s / {rk['dt_long'] * dts:g} s"],
        ['3', 'vanes regulating (f_shade > f_shade_min)', 'dt_medium', f"{rk['dt_medium']} s / {rk['dt_medium'] * dts:g} s"],
        ['4', 'vanes fully open, or no shade', 'dt_long', f"{rk['dt_long']} s / {rk['dt_long'] * dts:g} s"],
        ['-', 'stick removed (conduction-only)', 'dt_long', f"{rk['dt_long']} s / -"],
        ['-', 'always', 'min(dt, end_time - t)', ''],
    ], widths=[0.3, 3.0, 2.0, 1.8])
    doc.p("Rule 2 tests for exact equality (f_shade == f_shade_max). That works because the vane controller "
          "returns exactly s = 0 or s = 2 when it hits a limit. There is no error control: dt depends only on the "
          "vane state, not on an estimate of how accurate the step was. Inside each step the conduction solver "
          "uses n_sub = max(sub_steps, ceil(dt / (0.9 dt_crit))) sub-steps, where dt_crit is the longest stable "
          f"explicit conduction step (section 4.1) ({_ref('components.py', 'n_sub = max(n_sub, int(np.ceil(time_step / (safety * dt_crit))))')}).")
    doc.review(f"The input-file comments don't match the code. tinless_model_input.yaml says dt_medium is 'used when shade "
               f"is active and not clamped' and dt_long is 'used when shade is clamped at f_shade_max'. In the code "
               f"({_ref('tinless.py', 'f_shade == self.f_shade_max')}), vanes clamped closed get dt_short (or "
               "dt_at_shade_limit), and dt_long is used when the vanes are fully OPEN and after the stick is "
               "removed. The comment only matches the optimizer screening call. Also, dt_short_duration isn't "
               "scaled by dt_scale, and the input file end_time comment says '50 hr' but 240000 s is 66.7 h.")
    doc.review("There is no time-step error control. We haven't documented a time-step convergence check (for "
               "example, halving all dt_* and comparing t_open, T_open, stick energy and deposit). The optimizer "
               f"screens at dt_scale = {dts:g}.")
    rows += [
        ['transient', 'dt_short / dt_medium / dt_long', f"{rk['dt_short']} / {rk['dt_medium']} / {rk['dt_long']} s "
                                                         f"(screening x{dts:g})", 'input file; ' + _ref('tinless.py', 'if t < dt_short_duration')],
        ['transient', 'dt_short_duration', f"{rk['dt_short_duration']} s (not scaled)", 'input file'],
        ['transient', 'dt at vanes-closed limit', f"dt_short (screening {rk['dt_long'] * dts:g} s)",
         _ref('tinless.py', 'f_shade == self.f_shade_max')],
        ['transient', 'conduction sub-steps', f"max({rk['sub_steps']}, ceil(dt / (0.9 dt_crit)))",
         _ref('components.py', 'n_sub = max(n_sub, int(np.ceil(time_step / (safety * dt_crit))))')],
        ['transient', 'snapshot interval', '600 s (every step once dt > 600 s)', _ref('sizing.py', 'snap_every=600')],
        ['transient', 'discharge end_time', f"{rk['end_time']:,} s (optimizer: max(that, 4 x duration))", 'input file; '
         + _ref('optimize.py', "cfg['end_time'] = max(")],
    ]
    if cy is not None:
        fig = _fig_dt_shade(cy)
        if fig is not None:
            doc.fig(fig, "Example discharge (stick in). Top: cell flux with the vanes fully closed and fully open "
                         "(the range the vanes can reach), the flux actually delivered, and the target. Each step "
                         "solves only the closed or the open anchor (6.2), so each limit line is drawn only where it "
                         "was computed. Middle: vane opening (blend parameter s/2: 0 closed, 1 open) and the "
                         "estimated vane angle. Bottom: time step taken, colored by the rule that chose it.",
                    width=6.6, name=_figname('6'))

    # ---------------------------------------------------------------- 6.4 shade control
    doc.h2('6.4 Shade control over time')
    doc.p("The vanes (rotating shades between the liner and the block wall) throttle the heat reaching the stick. "
          "At every step they are set from scratch to whatever position holds the target cell flux at the current "
          "wall temperatures. We don't model a controller: no limit on how fast the actuator moves, no deadband, "
          "no lag and no hysteresis. Within a step the position is frozen. With the rotating-vane model "
          f"({_ref('axial.py', 'class VaneHybridRadiation')}):")
    doc.eq(r'Q_{tgt} = q_{tgt}\,A_{cell},\quad A_{cell} = 4\,w\,L\,(1-f_{bare})\,f_{active},\qquad '
           r's = \left\{0\ \mathrm{if}\ Q_{lo} \geq Q_{tgt};\ \ 2\ \mathrm{if}\ Q_{hi} \leq Q_{tgt};\ \ '
           r'\mathrm{root\ of}\ \sum Q_{cell}(s) = Q_{tgt}\ \mathrm{otherwise}\right\}',
           where='Q_tgt [W]: target heat into the cells; q_tgt [W_t/cm2]: target cell flux (storage.avg_flux; heat '
                 'absorbed by the active cells, not electric output); A_cell '
                 '[cm2]: active cell area of the stick (w: stick face width, L: stick height, f_bare: bare fraction, '
                 'f_active: active fraction of the rest); Q_lo, Q_hi [W]: total cell heat with the vanes closed / '
                 'open; s: vane position from 0 (closed) to 2 (open). Values between the closed (s = 0), 10 deg '
                 '(s = 1) and open (s = 2) anchors are blended in straight lines. The reported shade fraction is '
                 'f_shade = 1 - s/2 (1 closed, 0 open).')
    doc.bl([
        "The 10 deg anchor is solved first. If it gives at least the target, s is found between 0 and 1, "
        "otherwise between 1 and 2, with Brent's method to within 1e-9 "
        f"({_ref('axial.py', 's = brentq(lambda x: qcell_tot(x) - Q_tgt')}).",
        'A discharge has three phases: (1) the block is hot, the vanes are fully closed and the flux is still '
        'above target (the cells are over-driven); (2) the vanes regulate, holding the flux at target, so the '
        'power is constant; (3) the vanes are fully open, and flux and power fall until the stick is removed. '
        'Shade-open sizing (6.7) puts the end of phase 2 at T_min, so phase 3 is short.',
        'build.py sets the shade limits f_shade_min, f_shade_max = 0, 1 for the vane model '
        f"({_ref('build.py', 'sim.f_shade_min, sim.f_shade_max = f_shade_min, f_shade_max')}). The older "
        'perimeter-based limits apply only to the porous and local models (appendix A.C).',
    ])
    doc.review("Vane control is ideal and instantaneous: any position between closed and open is reached each step. "
               "Nothing limits the actuator speed or resolution, the vane-angle accuracy (the angle is only an "
               "estimate for plotting) or the vane temperatures. Early on, while the vanes are closed, the cells "
               "see more than the target flux. Nothing limits that phase except, indirectly, the peak heat "
               "rejection and peak power.")
    rows += [['shade control', 'vane position solve', 'Brent on s in [0, 1] or [1, 2], xtol 1e-9',
              _ref('axial.py', 's = brentq(lambda x: qcell_tot(x) - Q_tgt')],
             ['shade control', 'vane limits (f_shade)', '0 (open) .. 1 (closed)',
              _ref('build.py', 'sim.f_shade_min, sim.f_shade_max = f_shade_min, f_shade_max')]]

    # ---------------------------------------------------------------- 6.5 cutoff
    doc.h2('6.5 Stick removal and the conduction-only tail')
    doc.p("The discharge ends when the block has given up its design energy, which we take as the volume-average "
          "temperature reaching T_min (T_ps_cutoff = storage.T_min, "
          f"{_ref('build.py', 'run_kwargs = dict(')}). After each step "
          f"({_ref('tinless.py', '_Tavg(T_new) <= T_ps_cutoff')}), if the stick is still in and the new "
          "volume-average temperature is at or below T_min, the stick is removed and t_ps_removed = t. The test is "
          "only made at the end of a step, so T_avg can end up below T_min by as much as one step's drop (a few K).")
    doc.p("With stop_at_cutoff the run ends there. Otherwise it carries on to end_time with no radiation at all "
          "(the conduction-only tail): Q_rad = 0, f_shade = 0, dt = dt_long, the liner temperature is recorded as "
          "the wall temperature, and the roof/floor loss stays on. The tail shows how the block evens out after the "
          "stick is pulled. If T_min is never reached, the stick stays in until end_time.")
    doc.review("The step that crosses the cutoff is left out of the stick energy. ps_active is set False BEFORE the "
               f"step is recorded ({_ref('tinless.py', 'ps_active_arr.append(_ps_active)')}), so that step is logged "
               "as stick-out even though it produced power. With stop_at_cutoff (all optimizer runs) the loop "
               f"exits before recording it at all ({_ref('tinless.py', 'if stop_at_cutoff:')}). tank.stick_from_run "
               f"({_ref('tank.py', 't_end = float(r[')}) and optimize.discharge_metrics count energy only from "
               "steps with ps_active True, but use t_end = t_ps_removed, which includes that last step's duration. "
               "So the stick power P_stick = E_e / t_end reads low by about dt_last / t_end: roughly 0.5-1% at "
               "input-file steps and up to about 2% at screening steps. That's the same size as the sizing tolerance. "
               "The step's deposition is also 0. The axial diagnostics, on the other hand, keep the step "
               "(_on = ... or t_ps_removed == t), which is inconsistent. We're sure of the behavior; the size of "
               "the effect is estimated.")

    # ---------------------------------------------------------------- 6.6 charge
    doc.h2('6.6 Charge loop')
    doc.p("The charge runs in ", ("TinlessSimulation.run_heating_simulation", {'mono': True}),
          f" ({_ref('tinless.py', 'def run_heating_simulation')}) on the heater cell (4.6). It is called by "
          "cycle._charge and by optimize._charge / heater_search, both with the roof/floor loss on "
          f"({_ref('cycle.py', 'for_storage(hm.storage)')}). It is simpler than the discharge:")
    doc.bl([
        f"The time step is fixed at the input-file dt_short ({rk['dt_short']} s; times dt_scale in optimizer screening), "
        "for n_steps = int(end_time / dt) steps at most. The dt_short / medium / long rules of 6.3 don't apply.",
        'Each step: solve T_h and the heat into each ring at the start-of-step wall temperatures (4.6), compute the '
        'roof/floor loss, then update_temps(T, +Q, dt, sub_steps, Q_out = sink). Unlike the discharge, the heater '
        'heat is fully explicit: there is no dQ/dT_w correction, and the start-of-step value is held through all '
        'sub-steps.',
        f"The run stops after the first step with volume-average T_avg >= T_max ({_ref('tinless.py', 'if T_avg_list[-1] >= T_block_max')}), "
        'or after n_steps. The callers get the charge time by interpolating in a straight line between the last '
        f"two records to the time where T_avg = T_max ({_ref('optimize.py', 't_c = float(np.interp(hm.T_max, Ta[-2:], t[-2:]))')}). "
        'If T_max is never reached, t_charge = inf (optimizer) or the end time (cycle).',
        'The optimizer runs the charge for up to 1.5 x the target charge time '
        f"({_ref('optimize.py', 'end_hr = 1.5 * target')}). The cycle runs it for the cycle length minus the "
        'discharge.',
        'Recorded: time, Q_heater (0 in record 0), T_heater, T_avg, T_inner, T_outer, T_liner (always 0: the '
        'heater cell has no liner), Q_sink, and field snapshots.',
    ])
    fig = flowchart({
        'i': (3.7, 6.5, 'build_heater(m): same V and mesh, r_in = a_h r_h\nT = T_min (uniform); sink from the '
                        'stick plant', 'io'),
        'w': (3.7, 5.5, 'step < int(end_time / dt) ?', 'dec'),
        'z': (6.5, 5.5, 'end\n(not charged)', 'out'),
        'h': (3.7, 4.3, 'solve T_h at T_w(t):\nmax T_w >= T_h,max -> Q = 0\nsum Q(T_h,max) >= P_max -> Brent: '
                        'sum Q(T_h) = P_max\nelse T_h = T_h,max', 'loop'),
        'u': (3.7, 3.05, 'Q_sink(T);  update_temps(T, +Q_i explicit, dt, - Q_sink)', 'loop'),
        'r': (3.7, 2.15, 'record t, sum Q, T_h, T_avg, T_inner, T_outer, Q_sink', 'proc'),
        'x': (3.7, 1.2, 'T_avg >= T_max ?', 'dec'),
        'o': (6.5, 1.2, "'fully charged';\ncaller interpolates\nt_charge", 'out'),
        'n': (0.6, 3.4, 'next\nstep', 'loop'),
    }, [('i', 'w'), ('w', 'h', 'yes'), ('w', 'z', 'no'), ('h', 'u'), ('u', 'r'), ('r', 'x'), ('x', 'o', 'yes'),
        ('x', 'n', 'no', -0.25), ('n', 'w', '', -0.25)], size=(7.4, 7.0))
    doc.fig(fig, 'Charge time loop (TinlessSimulation.run_heating_simulation).', width=5.2, name=_figname('6'))
    if cy is not None:
        fig = _fig_charge(cy)
        if fig is not None:
            doc.fig(fig, "Example charge (heater cell). Left: heater, cavity-wall, block-average and outer "
                         "temperatures. Right: heater power with its cap, and the roof + floor loss. Phase 1 (at the "
                         "power cap) ends when the heater reaches its temperature limit; in phase 2 the power falls as "
                         "the wall warms.", width=6.8, name=_figname('6'))
    doc.review("The heater heat is explicit in the charge: computed once per step and held. A rough estimate: near "
               "2400 K the radiation from heater to wall changes by about 500 W/m2K per unit wall area for each "
               "kelvin the wall warms (at area ratio 4.5). The wall node stores about 4e5 J/m2K, so the wall "
               "responds with a time constant of about 800 s. A step of 600 s (1200 s in screening) is inside the "
               "explicit stability limit, but not by a wide margin "
               f"({_ref('tinless.py', 'T_h, Q_segs = _solve_T_heater(T[:, 0])')}). It is only first-order accurate "
               "around phase 2, and the charge time is interpolated over the last step only. Medium confidence "
               "(an estimate, not a test).")
    rows += [
        ['charge', 'charge time step', f"dt_short = {rk['dt_short']} s (x dt_scale)", 'build.py; '
         + _ref('optimize.py', "kw = dict(hm.run_kwargs, dt=hm.run_kwargs['dt'] * dt_scale)")],
        ['charge', 'charge end time (optimizer)', '1.5 x charge_hr', _ref('optimize.py', 'end_hr = 1.5 * target')],
        ['charge', 'charge stop', 'T_avg >= T_max; t_charge by linear interpolation over the last step',
         _ref('tinless.py', 'if T_avg_list[-1] >= T_block_max')],
        ['discharge', 'stick-removal cutoff', 'T_avg <= T_min, tested at step ends', _ref('tinless.py', '_Tavg(T_new) <= T_ps_cutoff')],
        ['discharge', 'initial block state', 'uniform T_max', _ref('build.py', 'np.full((n_ax_tot, num_rad), float(T_max))')],
    ]

    # ---------------------------------------------------------------- 6.7 sizing
    doc.h2('6.7 Shade-open sizing loop')
    tolT, tolt = _dflt(S.shade_open_resize, 'tol_T'), _dflt(S.shade_open_resize, 'tol_t')
    mi, sd = _dflt(S.shade_open_resize, 'max_iter'), _dflt(S.shade_open_resize, 'step_down')
    nfit, tol_o = _dflt(S.shade_open_point, 'n_fit'), _dflt(S.shade_open_point, 'tol')
    so_ = opt.get('sizing', {})
    doc.p("The goal: with T_max fixed, choose T_min and the block volume so that the vanes reach fully open at the "
          "same moment the volume-average block temperature reaches T_min, and that moment is t = duration (the "
          "design discharge time). Power is constant while the vanes regulate. So the plant then delivers its full "
          "duration at the target flux, and T_min is as low as the target flux allows: any colder, and the stick "
          "couldn't draw the target flux even with the vanes open. ", ('sizing.shade_open_resize', {'mono': True}),
          f" ({_ref('sizing.py', 'def shade_open_resize')}) finds this by repeating full discharge runs, adjusting "
          "T_min and the volume after each one.")
    doc.h3('Finding when the vanes open in a run')
    doc.p(('sizing.shade_open_point', {'mono': True}), f" ({_ref('sizing.py', 'def shade_open_point')}) looks at "
          f"the stick-in records. 'Open' means f_shade <= f_shade_min + {tol_o:g}. There are four cases:")
    doc.bl([
        "The vanes are open in every stick-in record: the target flux can't be reached even fully open. It raises "
        f"FluxUnreachable ({_ref('sizing.py', 'raise FluxUnreachable')}), and the optimizer marks the design "
        "infeasible.",
        'The opening is seen in the run: i is the first record after the last one that isn\'t open. t_open starts '
        'as t_i, and is refined by extending the falling cell flux of the next record back in a straight line to '
        'where it equals the target, kept within [t_(i-1), t_i]. T_open is then interpolated in time:',
    ])
    doc.eq(r't_{open} = \mathrm{clip}\left(t_i - \frac{q_{tgt} - q_i}{(q_i - q_{i+1})/(t_{i+1} - t_i)},\; t_{i-1},\; t_i\right)')
    doc.bl([f"The opening isn't seen (the vanes are still regulating at the cutoff, or at end_time): fit straight "
            f"lines through the last {nfit} regulating records, f_shade against T_avg and T_avg against time "
            f"({_ref('sizing.py', 'b, a = np.polyfit')}), and extend them to where f_shade reaches its open "
            "limit f_min (f_shade_min, 0 for the vanes):"])
    doc.eq(r'f = a + b\,\bar{T}\;\Rightarrow\; T_{open} = \frac{f_{min} - a}{b},\qquad '
           r'\bar{T} = c + d\,t\;\Rightarrow\; t_{open} = \frac{T_{open} - c}{d}')
    doc.bl(['The vanes never regulated (closed to the end, fewer than 2 regulating records): no opening point '
            '(None).'])
    doc.h3('Updating T_min and the volume')
    doc.p("After each run, the opening temperature becomes the new T_min. The volume is scaled by how far the "
          "opening time missed the target duration: while the vanes regulate the power is constant, so the time "
          "to drain a given temperature drop is proportional to the volume.")
    doc.eq(r'T_{min}^{(n+1)} = T_{open}^{(n)},\qquad V^{(n+1)} = V^{(n)}\,\frac{t_{req}}{t_{open}^{(n)}},\qquad '
           r'\mathrm{volume\_factor} = V^{(n+1)}/V_{build}(T_{max} - T_{min}^{(n+1)})',
           where='n: pass number; T_open [K], t_open [s]: block-average temperature and time when the vanes '
                 'reached fully open in pass n; V [m3]: block volume; t_req: the design duration '
                 '(storage.duration_hr); V_build [m3]: the volume build_tinless gives for the new swing from the '
                 'energy requirement alone, at volume_factor 1 (section 3). volume_factor is the multiplier the '
                 'sizing loop passes back to the build.')
    doc.bl([
        f"Converged when |T_open - T_min| <= tol_T and |t_open / t_req - 1| <= tol_t "
        f"({_ref('sizing.py', 'if abs(dT) <= tol_T and abs(dt_frac) <= tol_t')}).",
        f"If the vanes never opened, T_min drops by step_down ({sd:g} K) and volume_factor resets to 1.",
        'If T_min falls below T_min_floor, stop with below_floor = True. If max_iter passes are used up, stop with '
        'converged = False. In both cases the last run is returned.',
        'Each pass simply plugs in the last result (successive substitution): no damping, and no secant or '
        'Newton step to speed it up. The extrapolated part of the opening point shrinks to zero as the loop '
        'converges, because the opening point then falls at the cutoff and there is nothing left to '
        'extrapolate.',
    ])
    doc.table(['setting', 'function default', 'optimizer'], [
        ['tol_T', f"{tolT} K", f"{so_.get('tol_T')} K"],
        ['tol_t', f"{tolt}", f"{so_.get('tol_t')}"],
        ['max_iter', f"{mi}", f"{so_.get('max_iter')}"],
        ['step_down', f"{sd} K", f"{sd} K"],
        ['T_min_floor', 'None', f"{opt.get('geometry', {}).get('T_min_floor_C')} C"],
        ['first guess T_min', 'cfg storage.T_min', f"T_max - {so_.get('swing_guess')} K (swing_guess)"],
        ['n_fit (extrapolation)', f"{nfit} records", f"{nfit}"],
        ['open tolerance on f_shade', f"{tol_o:g}", f"{tol_o:g}"],
        ['discharge runs', 'run_discharge defaults', f"dt_scale {dts:g}, dt_at_shade_limit 2 x dt_long, stop_at_cutoff"],
    ], widths=[2.0, 2.2, 2.9])
    fig = flowchart({
        'i': (3.5, 7.7, 'cfg: T_max = T_min0 + swing0 (fixed); volume_factor', 'io'),
        'r': (3.5, 6.8, 'run_discharge(cfg)  (full transient, 6.2)', 'loop'),
        'p': (3.5, 5.6, 'shade_open_point:\nseen -> flux back-extrapolation\nnot seen -> linear fits (last 8)\n'
                        'none regulating -> None', 'proc'),
        'f': (6.4, 5.6, 'FluxUnreachable\n(infeasible)', 'out'),
        'nn': (1.2, 3.1, 'None:\nT_next =\nT_min - 100 K', 'proc'),
        'c': (3.5, 4.3, '|T_open - T_min| <= tol_T and\n|t_open/t_req - 1| <= tol_t ?', 'dec'),
        'ok': (6.4, 4.3, 'converged:\nreturn last run', 'out'),
        'b': (3.5, 3.1, 'T_next < T_min_floor\nor it = max_iter ?', 'dec'),
        'st': (6.4, 3.1, 'stop (below_floor /\nnot converged)', 'out'),
        'u': (3.5, 1.75, 'T_min = T_next; swing = T_max - T_next\nV = V_block t_req / t_open\n'
                         'volume_factor = V / V_build(new swing)', 'proc'),
        'L': (0.35, 1.75, 'next\npass', 'loop'),
    }, [('i', 'r'), ('r', 'p'), ('p', 'f', 'all open'), ('p', 'nn'), ('p', 'c', 'point'),
        ('c', 'ok', 'yes'), ('c', 'b', 'no: T_next = T_open'), ('nn', 'b'), ('b', 'st', 'yes'),
        ('b', 'u', 'no'), ('u', 'L'), ('L', 'r', '', -0.3)], size=(7.4, 8.2))
    doc.fig(fig, 'Shade-open sizing loop (sizing.shade_open_resize).', width=5.4, name=_figname('6'))
    if cy is not None and getattr(cy, 'sizing', None) is not None and cy.sizing.history:
        hist = cy.sizing.history
        doc.p(f"Example design: {len(hist)} passes, converged = {cy.sizing.converged}.")
        doc.table(['pass', 'T_min [C]', 'swing [K]', 'volume factor', 'r_out [m]', 'T_open [C]', 't_open [h]',
                   'opening'], [[str(h['it']), f"{h['T_min'] - C2K:.1f}", f"{h['swing']:.1f}", f"{h['volume_factor']:.4f}",
                                f"{h['r_out']:.4f}", '-' if not np.isfinite(h['T_open']) else f"{h['T_open'] - C2K:.1f}",
                                '-' if not np.isfinite(h['t_open_hr']) else f"{h['t_open_hr']:.2f}",
                                {True: 'seen', False: 'extrapolated', None: 'none'}[h['seen']]] for h in hist],
                   widths=[0.5, 0.9, 0.85, 1.0, 0.9, 0.9, 0.85, 1.2], size=8)
        fig = _fig_sizing(cy)
        if fig is not None:
            doc.fig(fig, 'Sizing passes of the example design: the T_min tried and the opening temperature found '
                         '(left), and the opening time against the target duration (right).', width=6.2,
                    name=_figname('6'))
    doc.review("Off-by-one-step pairing in shade_open_point: f_shade[i] and Q_cell[i] describe the state at "
               f"time[i-1] (6.9) but are paired with time[i] and T_avg[i] ({_ref('sizing.py', 'is_open = on &')}). "
               "So the opening is detected about one step late, and T_open comes out about one step's temperature "
               "drop too low: about 2.5-5 K at input-file steps, against a tol_T of 2-3 K. The loop converges on this "
               "biased definition, so in the final design the vanes probably open slightly before T_min, with a "
               "brief power sag at the end. We're sure of the indexing; the size of the effect is estimated.")
    doc.review("Sizing loop robustness. The volume update assumes t_open is proportional to V (true while the "
               "vanes regulate). The T_min update ignores how a change in V (r_out, the radial temperature profile) "
               "shifts T_open. The slopes of the straight-line fits aren't guarded against being near 0 (b or d), "
               "and the fit isn't checked for shade histories that go back and forth "
               f"({_ref('sizing.py', 'T_open = (m.f_shade_min - a) / b')}). The 'never regulated' branch steps a "
               "fixed 100 K and throws away the volume correction. When max_iter is reached the last, unconverged "
               "pass is used (the optimizer records sizing_converged but doesn't penalize it).")
    rows += [
        ['sizing', 'tol_T / tol_t (default)', f"{tolT} K / {tolt}", _ref('sizing.py', 'def shade_open_resize')],
        ['sizing', 'tol_T / tol_t (optimizer)', f"{so_.get('tol_T')} K / {so_.get('tol_t')}", 'optimize.OPT_DEFAULTS'],
        ['sizing', 'max_iter (default / optimizer)', f"{mi} / {so_.get('max_iter')}", _ref('sizing.py', 'def shade_open_resize')],
        ['sizing', 'step_down when vanes never open', f"{sd} K", _ref('sizing.py', 'T_next = T_min - step_down')],
        ['sizing', 'extrapolation window', f"last {nfit} regulating records, linear", _ref('sizing.py', 'b, a = np.polyfit')],
        ['sizing', 'first guess T_min (optimizer)', f"T_max - {so_.get('swing_guess')} K", _ref('optimize.py', "T_lo = d.get('T_min_guess_C'")],
    ]

    # ---------------------------------------------------------------- 6.8 sink
    doc.h2('6.8 Roof and floor losses in the transient')
    doc.p("Heat leaks out of the block through the tank roof and floor during both runs. Section 5 works out these "
          "losses per unit area, q_top(T) and q_bot(T), as functions of the hot-face temperature. The transient "
          "needs them before the plant is sized, so "
          f"cell_loss_sink ({_ref('tank.py', 'def cell_loss_sink')}) builds them from a provisional plant: the "
          "number of sticks N is set from the required energy, assuming 45% of the stored heat becomes electricity. "
          "The code notes that the per-area losses hardly depend on plant size, which is why a rough plant is "
          "good enough here. "
          "The losses are tabulated at 40 hot-face temperatures from T_min - 150 C to T_max + 100 C. "
          f"CellLossSink.for_storage ({_ref('tank.py', 'def for_storage')}) then turns them into a heat sink on "
          "this cell's block model:")
    doc.eq(r'Q_{n_A-1,k} = q_{top}(T_{n_A-1,k})\,a_k,\qquad Q_{0,k} = q_{bot}(T_{0,k})\,a_k,\qquad '
           r'a_k = \pi\,(r_{k+1}^2 - r_k^2)\,\frac{1}{\phi_{fill}}',
           where='Q [W]: heat removed from a node; k: radial node; the top ring (n_A-1) loses to the roof and the '
                 'bottom ring (0) to the floor; a_k [m2]: roof or floor area assigned to node k; r_k [m]: radial '
                 'node edges; phi_fill = graphite volume / (hot-zone plan area x block height). Dividing by phi_fill '
                 'means the roof and floor area over the cavities and the margins is charged to the graphite. Each '
                 'node uses its own temperature (np.interp in the table, held at the end values outside it).')
    doc.bl([
        'The sink is computed from the field at the start of the step and held for the step (explicit). '
        f"update_temps subtracts it from each node ({_ref('components.py', 'if Q_node is not None:')}).",
        'The discharge applies it while the stick is in and during the conduction-only tail. The charge uses the '
        'same object mapped onto the heater cell, which has the same volume and radial rings, so the same total '
        'area and sink.',
        'Side-wall and edge losses aren\'t applied in the transients. They only affect the cells at the edge of '
        'the plant, and are charged afterwards in the tank model (section 5).',
        "The recorded Q_sink is the total sink held over each step. Its time integral over the stick-in part is "
        "E_sink, the discharge's roof + floor loss in the energy accounting.",
    ])
    if cy is not None:
        on = np.asarray(cy.r_dis['ps_active'][1:], bool)
        dtd = np.diff(cy.r_dis['time'])
        E_sd = float(np.sum((np.asarray(cy.r_dis['Q_sink'][1:]) * dtd)[on]))
        E_sc = float(np.sum(np.asarray(cy.r_chg['Q_sink'][1:]) * np.diff(cy.r_chg['time'])))
        E_rd = float(np.sum((np.asarray(cy.r_dis['Q_rad'][1:]) * dtd)[on]))
        doc.p(f"Example: roof + floor loss {E_sd / 3.6e6:,.0f} kWh per stick cell during the discharge "
              f"({E_sd / max(E_rd, 1e-9) * 100:.1f}% of the heat into the stick) and {E_sc / 3.6e6:,.0f} kWh per "
              "heater cell during the charge.")
    doc.review("Sink approximations. The losses come from a 1-D plant model with a uniform hot-face temperature, "
               "but are applied node by node at start-of-step temperatures. They are built from a provisional plant "
               f"(heat-to-electricity 0.45, N from energy; {_ref('tank.py', 'N = int(math.ceil(E_req / (eta_e')}) "
               "and never updated to the final plant. The whole top-face loss comes out of one ring of height "
               "H/n_A. These are reasonable first-order choices, but the final plant's sink (TankResult.cell_sink) "
               "could be compared, and the run repeated if they differ.")
    rows += [
        ['sink', 'loss table', '40 points, T_min - 150 C .. T_max + 100 C', _ref('tank.py', 'T = np.linspace(T_lo - 150.0')],
        ['sink', 'provisional plant ratio eta_e', f"{_dflt(__import__('thermal.tank', fromlist=['x']).cell_loss_sink, 'eta_e')}",
         _ref('tank.py', 'def cell_loss_sink')],
        ['sink', 'time treatment', 'start-of-step, held over the step', _ref('tinless.py', '_Qs = None if Q_sink_fn is None')],
    ]

    # ---------------------------------------------------------------- 6.9 outputs
    doc.h2('6.9 Recorded outputs and timing conventions')
    doc.p("Each record mixes values from two moments, and anyone post-processing the results needs to know which. "
          "Record k >= 1 is written at the END of step k (time t_k). The fluxes, vane position, liner and vane "
          "temperatures and deposition rate in it were computed at the START of the step (state at t_(k-1)) and "
          "held through it. The block temperatures are the end-of-step field. So the energy sum_k P_k (t_k - t_(k-1)) "
          "multiplies each step's start-of-step power by that step's length (a left-Riemann sum), which matches "
          "how the power was held during the step. It also means records 0 and 1 hold identical fluxes.")
    fig = _fig_timing()
    if fig is not None:
        doc.fig(fig, 'Timing of a record. The step from t_(k-1) to t_k uses fluxes evaluated at the start state; '
                     'record k stores those fluxes with the end-of-step temperatures and time.', width=6.2,
                name=_figname('6'))
    doc.table(['key (discharge)', 'meaning', 'timing'], [
        ['time', 's, step ends', 'end'],
        ['Q_rad', 'W, total heat leaving the block wall (all rings) = heat into liner + liner-bottom pad', 'start'],
        ['Q_cell', 'W, absorbed by the active cell area (all bands)', 'start'],
        ['P_elec', 'W, DC electricity (eta x (1 - D_c))', 'start'],
        ['f_shade, vane_angle', '1 - s/2 (1 closed, 0 open); approximate vane angle [deg]', 'start'],
        ['Q_cell_min, Q_cell_max', 'W, cell heat with the vanes closed / open (the range the vanes can reach); '
                                   'NaN at steps where that anchor wasn\'t solved', 'start'],
        ['T_avg, T_inner, T_outer', 'K, volume-average; height-averaged inner wall / outer node', 'end'],
        ['T_liner, T_liner_out', 'K, mean liner inner / outer face over the active rings', 'start'],
        ['T_sh_in, T_sh_out', 'K, mean vane outer / inner face', 'start'],
        ['Q_pad, T_R, T_LB, Q_cap, q_cap, Q_LB_cells', 'liner-bottom model outputs (section 4.4)', 'start'],
        ['T_wall_spread, Q_rad_low, Q_vert_rad, Q_vert_cond', 'axial diagnostics (wall spread, lower-zone heat, '
                                                              'vertical transport)', 'start'],
        ['Q_sink', 'W, roof + floor sink held over the step', 'held'],
        ['ps_active, t_ps_removed', 'stick in after this step\'s cutoff test; removal time', 'end'],
        ['dep_rate; dep_C_nm, dep_metal_nm, dep_total_nm', 'nm/yr per record; nm per run', 'start; integral'],
        ['snap_times, temp_snapshots, liner_out_snaps', 'full field (n_A x n_R) and liner outer faces at snapshots', 'end'],
    ], widths=[2.3, 3.9, 0.9], size=8)
    doc.p("Not recorded: the heat actually applied at the wall over the step (storage.last_Q_wall), the number of "
          "sub-steps (last_n_sub), the change in the block's stored energy over the update, and the waste heat per "
          "step. The waste heat is computed later as Q_rad - P_elec: it is the heat the stick's cooling water "
          "rejects, used to size the dry coolers and their fan energy (section 9).")
    doc.review("Records 0 and 1 carry identical fluxes, both evaluated at t = 0. That's harmless for left-Riemann "
               "sums, but it slightly biases the trapezoid deposition integral and the plots. Also cosmetic: the "
               "charge run's T_liner is always 0, and print_interval counts steps in the charge but seconds in the "
               "discharge.")

    # ---------------------------------------------------------------- 6.10 example fields
    doc.h2('6.10 Example runs: block temperature fields')
    if cy is None:
        doc.p('No example design was run for this build. The figures of this section appear when the document is '
              'built with the example design (section 8).')
    else:
        doc.p("These figures show where the heat sits in the block at key moments of the example design, so a "
              "reader can check the gradients the runs produce.")
        fig = _fig_fields(cy)
        if fig is not None:
            doc.fig(fig, 'Block temperature fields (radius across, height up, cavity wall on the left). Charge end: '
                         'heater cell. Discharge: stick cell when the vanes start regulating, halfway through, and '
                         'when the stick is removed. Dashed line: the plane of the liner bottom (the stick and liner '
                         'hang in the active zone above it).', width=6.8, name=_figname('6'))
        fig = _fig_rings(cy)
        if fig is not None:
            doc.fig(fig, 'Example discharge: mean temperature of four rings (averaged over radius, weighted by '
                         'volume), with the block average. The rings are the bottom ring, the ring just below the '
                         'liner bottom, the ring just above it, and the top ring. Vertical line: stick removal. After '
                         'it comes the conduction-only tail, with roof + floor losses still on.', width=6.4,
                    name=_figname('6'))
        r = cy.r_dis
        on = np.asarray(r['ps_active'], bool)
        doc.kv([
            ('discharge records', f"{len(r['time'])} ({int(on.sum())} stick-in)"),
            ('stick removed', f"{(r['t_ps_removed'] or np.nan) / 3600:.2f} h"),
            ('block average at removal', f"{np.asarray(r['T_avg'])[on][-1] - C2K:.1f} C (T_min "
                                         f"{cy.T_min_C:.1f} C)"),
            ('charge records', f"{len(cy.r_chg['time'])}, charge time {cy.t_charge_hr:.2f} h"),
        ], w0=2.4)
    return rows


# --------------------------------------------------------------------------
# example figures
# --------------------------------------------------------------------------
def _fig_dt_shade(cy):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None
    r, m = cy.r_dis, cy.m
    t = np.asarray(r['time'], float)
    on = np.asarray(r['ps_active'], bool)
    A = _A_act_cm2(m)
    k = np.where(on)[0]
    if k.size < 3:
        return None
    th = t[k] / 3600
    fig, ax = plt.subplots(3, 1, figsize=(8.5, 8.2), sharex=True)
    a = ax[0]
    qmin = np.asarray(r.get('Q_cell_min', np.full_like(t, np.nan)), float)[k] / A
    qmax = np.asarray(r.get('Q_cell_max', np.full_like(t, np.nan)), float)[k] / A
    a.fill_between(th, qmin, qmax, color='C0', alpha=0.15, label='reachable (closed .. open)')
    a.plot(th, qmin, c='C0', lw=0.8, ls='--', label='vanes closed')
    a.plot(th, qmax, c='C0', lw=0.8, ls=':', label='vanes open')
    a.plot(th, np.asarray(r['Q_cell'], float)[k] / A, c='k', lw=1.3, label='delivered')
    a.axhline(m.avg_flux, c='C3', lw=0.9, label='target')
    a.set_ylabel('cell flux [W_t/cm2]')
    a.set_ylim(0, min(np.nanmax(qmax) * 1.05, m.avg_flux * 4) if np.isfinite(np.nanmax(qmax)) else None)
    a.legend(fontsize=7, ncol=3)
    a = ax[1]
    a.plot(th, 1 - np.asarray(r['f_shade'], float)[k], c='C1', label='opening s/2 (0 closed, 1 open)')
    a.set_ylabel('vane opening s/2')
    a.set_ylim(-0.05, 1.05)
    if 'vane_angle' in r:
        a2 = a.twinx()
        a2.plot(th, np.asarray(r['vane_angle'], float)[k], c='C4', lw=0.9, ls='--', label='vane angle (estimate)')
        a2.set_ylabel('vane angle [deg]')
        a2.set_ylim(-4, 94)
        a2.legend(fontsize=7, loc='center right')
    a.legend(fontsize=7, loc='center left')
    a = ax[2]
    dt = np.diff(t)
    tk = t[1:]
    fs = np.asarray(r['f_shade'], float)[1:]
    onk = np.asarray(r['ps_active'], bool)[1:] | (t[1:] == (r['t_ps_removed'] or -1))
    sel = onk & (tk <= (r['t_ps_removed'] or tk[-1]) + 1)
    cat = np.where(tk - dt < float(cy.cfg.get('dt_short_duration', 3600)), 0,
                   np.where(fs >= m.f_shade_max, 1, np.where(fs > m.f_shade_min, 2, 3)))
    names = ['initial period (dt_short)', 'vanes closed', 'vanes regulating (dt_medium)', 'vanes open (dt_long)']
    for c in range(4):
        s = sel & (cat == c)
        if s.any():
            a.scatter(tk[s] / 3600, dt[s], s=6, c=f"C{c}", label=names[c])
    a.set_ylabel('time step [s]')
    a.set_xlabel('time in discharge [h]')
    a.legend(fontsize=7, ncol=2)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def _fig_charge(cy):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None
    rc, hm = cy.r_chg, cy.hm
    t = np.asarray(rc['time'], float) / 3600
    Th = np.asarray(rc['T_heater'], float)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    a = ax[0]
    a.plot(t, _C(Th), c='C3', label='heater')
    a.plot(t, _C(rc['T_inner']), c='C1', label='cavity wall (height avg.)')
    a.plot(t, _C(rc['T_avg']), c='k', label='block average')
    a.plot(t, _C(rc['T_outer']), c='C0', label='block outer')
    a.axhline(hm.T_max - C2K, c='k', ls=':', lw=0.8)
    a.axhline(hm.heater.max_temperature - C2K, c='C3', ls=':', lw=0.8)
    a.set_ylabel('C')
    a = ax[1]
    a.plot(t, np.asarray(rc['Q_heater'], float) / 1e3, c='C3', label='heater power')
    a.axhline(hm.heater.max_power / 1e3, c='C3', ls=':', lw=0.8, label='power cap')
    a.plot(t, np.asarray(rc['Q_sink'], float) / 1e3, c='C7', label='roof + floor loss')
    a.set_ylabel('kW per heater cell')
    ph = np.where(Th >= hm.heater.max_temperature - 1.0)[0]
    for a in ax:
        if ph.size:
            a.axvline(t[ph[0]], c='0.5', ls='--', lw=0.8)
            a.text(t[ph[0]], a.get_ylim()[1], ' phase 2', fontsize=7, va='top', color='0.35')
        a.set_xlabel('time in charge [h]')
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    return fig


def _fig_sizing(cy):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None
    h = cy.sizing.history
    it = [x['it'] for x in h]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(it, [x['T_min'] - C2K for x in h], 'o-', c='C0', label='T_min used')
    ax[0].plot(it, [x['T_open'] - C2K for x in h], 's--', c='C1', label='T_open found')
    ax[0].set_ylabel('C')
    ax[1].plot(it, [x['t_open_hr'] for x in h], 'o-', c='C2', label='t_open')
    dur = float(cy.cfg['storage']['duration_hr'])
    ax[1].axhline(dur, c='k', ls=':', lw=0.8, label='target duration')
    ax[1].set_ylabel('h')
    for a in ax:
        a.set_xlabel('pass')
        a.set_xticks(it)
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    return fig


def _fig_timing():
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None
    fig, ax = plt.subplots(figsize=(8, 2.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.1, 2.6)
    ax.axis('off')
    x0, x1 = 1.6, 8.0
    ax.annotate('', xy=(9.8, 0.5), xytext=(0.2, 0.5), arrowprops=dict(arrowstyle='-|>', lw=1))
    for x, lab in ((x0, 't_(k-1)'), (x1, 't_k')):
        ax.plot([x, x], [0.38, 0.62], c='k')
        ax.text(x, 0.08, lab, ha='center', fontsize=9)
    ax.add_patch(plt.Rectangle((x0, 0.8), x1 - x0, 0.5, fc='#E8EEF7', ec='#2F5F9E'))
    ax.text(0.5 * (x0 + x1), 1.05, 'step k: fluxes of state T(t_(k-1)) held;  conduction sub-steps',
            ha='center', va='center', fontsize=8)
    ax.text(x0, 2.05, 'evaluated here: radiation, vane\nposition, dt, Q_sink, deposition rate', ha='center',
            va='center', fontsize=8, color='#2F5F9E')
    ax.text(x1, 2.05, 'record k: time t_k, field T(t_k), T_avg(t_k)\n+ fluxes / f_shade of the start state',
            ha='center', va='center', fontsize=8, color='#8E2C6E')
    ax.annotate('', xy=(x0, 1.33), xytext=(x0, 1.75), arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#2F5F9E'))
    ax.annotate('', xy=(x1, 1.75), xytext=(x1, 1.33), arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#8E2C6E'))
    return fig


def _edges_z(st):
    dz = st.axial_dz() if hasattr(st, 'axial_dz') else st.dz
    return np.concatenate([[0.0], np.cumsum(dz)])


def _fig_fields(cy):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None
    r, m, hm = cy.r_dis, cy.m, cy.hm
    snaps = np.asarray(r['temp_snapshots'], float)
    ts = np.asarray(r['snap_times'], float)
    if snaps.ndim != 3 or len(ts) < 3:
        return None
    t = np.asarray(r['time'], float)
    fs = np.asarray(r['f_shade'], float)
    on = np.asarray(r['ps_active'], bool)
    t_rem = r['t_ps_removed'] or t[on][-1]
    reg = np.where(on & (fs < m.f_shade_max - 1e-9))[0]
    t_reg = t[reg[0]] if reg.size else 0.0
    picks = [('discharge: regulation starts', t_reg), ('discharge: half-way', 0.5 * (t_reg + t_rem)),
             ('discharge: stick removed', t_rem)]
    panels = []
    cs = np.asarray(cy.r_chg['temp_snapshots'], float)
    if cs.ndim == 3:
        panels.append(('charge end (heater cell)', cs[-1], hm.storage))
    for lab, tt in picks:
        i = int(np.argmin(np.abs(ts - tt)))
        panels.append((f"{lab}, {ts[i] / 3600:.1f} h", snaps[i], m.storage))
    vmin = min(float(p[1].min()) for p in panels) - C2K
    vmax = max(float(p[1].max()) for p in panels) - C2K
    fig, ax = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 4.6), sharey=True)
    ax = np.atleast_1d(ax)
    z_lb = None
    try:
        z_lb = float(m.mesh.z_act0) if m.mesh.n_low else None
    except Exception:
        pass
    pc = None
    for a, (lab, T, st) in zip(ax, panels):
        rr = st.block.rad_in + np.arange(st.num_rad_segments + 1) * (st.block.rad_out - st.block.rad_in) / st.num_rad_segments
        zz = _edges_z(st)
        pc = a.pcolormesh(rr, zz, T - C2K, cmap='inferno', vmin=vmin, vmax=vmax, shading='flat')
        if z_lb is not None:
            a.axhline(z_lb, c='w', ls='--', lw=0.8)
        a.set_title(lab, fontsize=8)
        a.set_xlabel('r [m]')
    ax[0].set_ylabel('z [m] (0 = cavity floor)')
    fig.colorbar(pc, ax=list(ax), label='C', shrink=0.9)
    return fig


def _fig_rings(cy):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None
    r, m = cy.r_dis, cy.m
    snaps = np.asarray(r['temp_snapshots'], float)
    ts = np.asarray(r['snap_times'], float) / 3600
    if snaps.ndim != 3 or len(ts) < 3:
        return None
    st = m.storage
    rr = st.block.rad_in + np.arange(st.num_rad_segments + 1) * (st.block.rad_out - st.block.rad_in) / st.num_rad_segments
    rm = _ring_means(snaps, rr)                     # (n_snap, nA)
    zc = 0.5 * (_edges_z(st)[1:] + _edges_z(st)[:-1])
    nA = rm.shape[1]
    n_low = int(getattr(m.mesh, 'n_low', 0) or 0)
    idx = [(0, 'bottom ring'), (nA - 1, 'top ring')]
    if 0 < n_low < nA:
        idx[1:1] = [(n_low - 1, 'below liner bottom'), (n_low, 'above liner bottom')]
    t_end = (r['t_ps_removed'] or ts[-1] * 3600) / 3600
    keep = ts <= t_end * 1.3 + 2
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for c, (j, lab) in enumerate(idx):
        ax.plot(ts[keep], rm[keep, j] - C2K, c=f"C{c}", label=f"{lab} (z = {zc[j]:.2f} m)")
    t = np.asarray(r['time'], float) / 3600
    kk = t <= t_end * 1.3 + 2
    ax.plot(t[kk], np.asarray(r['T_avg'], float)[kk] - C2K, c='k', lw=1.4, label='block average')
    ax.axvline(t_end, c='0.5', ls='--', lw=0.8)
    ax.axhline(cy.T_min_C, c='k', ls=':', lw=0.8)
    ax.set_xlabel('time in discharge [h]')
    ax.set_ylabel('C')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


# ==========================================================================
# Appendix A
# ==========================================================================
def alternatives(doc, ctx):
    doc.h2('A.C Transient, heater and deposition options not used')
    doc.p("Options that exist in the code but that the current design doesn't use.")
    doc.p(('Local per-segment radiation (radiation.axial: false). ', {'bold': True}),
          f"TinlessSimulation._step_calc / _compute_f_shade ({_ref('tinless.py', 'def _compute_f_shade')}). Each ring "
          "exchanges radiation only with the stick segment facing it, not with rings above or below. The shade "
          "fraction is found with Brent's method (to within 1e-4, at most 30 iterations) on the total of the local "
          "fluxes. The wall heat is explicit (no dQ/dT_w correction). It only works when the block height equals "
          "the stick length.")
    doc.p(('Porous shade (shade.model: porous). ', {'bold': True}),
          "The shade is a thin porous sheet with an adjustable open fraction instead of rotating vanes. It is "
          "solved inside one radiation enclosure (AxialRadiation) by Newton's method, together with the flux "
          "target. The wall-heat sensitivity (Jacobian) it hands to the conduction step includes how the shade "
          "would respond. Its time steps follow the same rules (6.3).")
    doc.p(('Discharge run options. ', {'bold': True}),
          "stop_at_cutoff (skip the conduction-only tail) and dt_at_shade_limit (longer steps while the vanes are "
          "closed) are only used in optimizer screening. dt_scale makes all three time steps longer by the same "
          "factor. Deposition can be switched off.")
    doc.p(('Deposition surfaces. ', {'bold': True}),
          "tac and zrc (carbon as from graphite, plus Ta or Zr vapor), tungsten (W foil in front of a TaC liner: "
          "carbon has to cross the solid foil and the gas in series, plus W vapor) and w_shell (a solid W liner). "
          "They are selected by powerstick.tungsten_foil and liner_material. The graphite liner in use deposits "
          "carbon only.")
    doc.p(('Heater power. ', {'bold': True}),
          "heater.max_power sets the heater power cap directly, overriding max_power_per_m x H. The cycle and "
          "optimizer power searches use it to cut the heater to the smallest power that still charges within "
          "charge_hr.")
