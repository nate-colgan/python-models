"""Model documentation, section 5: tank and plant (thermal/tank.py).

sec_tank(doc, ctx) writes section 5 and returns the numerical-settings rows for section 10;
alternatives(doc, ctx) writes the tank options for Appendix A. Numbers are computed live
from thermal.tank and the input file `tank:` block (tank_system_reference = v3 design point)."""
import copy
import math

import numpy as np

from . import tank as tk
from .docs_base import flowchart
from .report import _fmt


def _code_ref(fname, pattern, nth=1):
    """'file.py:N' of a code line (docs_secA.ref; `ref` in sec_tank is the reference plant)."""
    from .docs_secA import ref
    return ref(fname, pattern, nth)

C2K = 273.15
DIM = '666666'
OPT_SET = {'t_side', 't_top', 'L_bot', 'P_rated', 'duration_hr', 'block_axial_losses', 'layout', 'elec_price',
           'heater_eff'}   # what optimize.design_cfg / apply_tank_costs overwrite per design

# key -> (unit, meaning, used in)
DESC = {
    'P_rated': ('W_e', 'plant AC power rating; sets the stick count N_ps = ceil(P_rated / P_stick)', 'size_hot_zone'),
    'duration_hr': ('h', 'rated discharge duration; the energy mismatch N E_stick,e / (P_rated t) - 1 is reported, '
                         'not used to resize', 'size_hot_zone'),
    'layout': ('-', 'stick / heater pattern: checkerboard, hex6, honeycomb or hex3 (section 5.1)',
               'size_hot_zone, cavity_webs'),
    'T_amb': ('C', 'annual-mean ambient: what the shell and deck lose heat to, and the floor-air inlet in every '
                   'loss calculation', 'losses, side_wall, roof'),
    'T_air_design': ('C', 'floor-air inlet on the hot design day: used only for the floor temperature check and '
                          'the column design', '_design_bottom'),
    't_side': ('m', 'side Thermax thickness (cylindrical wall)', 'tank_geometry, side_wall'),
    't_top': ('m', 'roof Thermax thickness (flat); its weight also loads the columns', 'tank_geometry, roof'),
    'L_bot': ('m', 'bottom stack height: columns side by side with Thermax', 'design_columns, bottom_heat'),
    'H_wd': ('m', 'headspace above the roof Thermax for pulling a stick out; null -> L_ps + t_top', 'tank_geometry'),
    'H_deck': ('m', 'height allowed for the deck structure at the top of the tank', 'tank_geometry'),
    'c_shell': ('m', 'radial gap from the side Thermax to the shell (geometry only, no thermal role)', 'tank_geometry'),
    'soil_allowable': ('Pa', 'allowable foundation pressure on the soil (warning; optimizer constraint)', '_system'),
    'thermax.rho': ('kg/m3', 'Thermax density (column load, mass, cost); conductivity k(T) is in '
                             'properties.thermax_tcx', 'tank_geometry, costs'),
    'base_rgf.thickness': ('m', 'rigid graphite felt (RGF) sheet under the whole storage zone, between the block and '
                                'the column tops and bottom Thermax (2 in); 0 -> none', 'bottom_heat, tank_geometry, costs'),
    'base_rgf.rho': ('kg/m3', 'RGF sheet density (column load, foundation weight) (PLACEHOLDER)', 'tank_geometry, costs'),
    'base_rgf.sigma_allow': ('Pa', 'compressive allowable of the RGF sheet under the column heads (warning only; '
                                   'PLACEHOLDER)', 'rgf_bearing, _system'),
    'columns.pitch': ('m', 'column spacing on the square grid; null -> computed from the area per column '
                           '(column_area)', 'column_area'),
    'columns.thickness': ('m', 'column thickness of rectangular sections (the width varies with height)',
                          'design_columns'),
    'columns.w_max': ('m', 'largest graphite width (at the hot face); sets the capacity area per column',
                      'column_area'),
    'columns.block_length': ('m', 'storage-block brick length; with block_width, one column carries at most half a '
                                  'brick (2 columns per brick); null -> no brick limit', 'column_area'),
    'columns.block_width': ('m', 'storage-block brick width (see block_length)', 'column_area'),
    'columns.w_min': ('m', 'smallest graphite width; null -> none (the buckling section is the minimum)',
                      'min_section, design_columns'),
    'columns.round_below_thickness': ('-', 'sections narrower than the thickness are round, same area; false -> '
                                           'thickness x width at every size', 'section_width, section_I'),
    'columns.E_graphite': ('Pa', 'graphite Young\'s modulus (neck buckling)', 'buckling_area'),
    'columns.buckling_K': ('-', 'effective-length factor on L_bot (1 = pinned ends)', 'buckling_area'),
    'columns.buckling_sf': ('-', 'required neck Euler load / column load; the neck grows to meet it',
                            'buckling_area'),
    'columns.sigma_ref': ('Pa', 'creep allowable stress at T_ref (gives 1 % strain in 30 yr; no extra safety '
                                'factor)', 'sigma_allow'),
    'columns.T_ref': ('C', 'temperature at which sigma_ref applies', 'sigma_allow'),
    'columns.n': ('-', 'creep stress exponent (creep rate ~ stress^n)', 'sigma_allow'),
    'columns.Q_kcal': ('kcal/mol', 'creep activation energy (sets how fast creep rises with temperature)',
                       'sigma_allow'),
    'columns.sigma_cap': ('Pa', 'upper cap on the allowable (a fraction of strength)', 'sigma_allow'),
    'columns.T1': ('C', 'temperature at the graphite-to-oxide joint (if L_graphite is set: the oxide maximum '
                        'service temperature)', 'design_columns'),
    'columns.L_graphite': ('m', 'fixed graphite segment length (the joint temperature becomes an output); '
                                'null -> joint at T1', 'design_columns'),
    'columns.oxide': ('-', 'oxide post material: dense_alumina (dense sintered alumina) or high_al (high-alumina '
                           'refractory, the earlier model); sets the oxide k(T)', 'k_oxide, psi_oxide'),
    'columns.sigma_ox': ('Pa', 'oxide post allowable stress (same at every temperature up to T1)', 'design_columns'),
    'columns.flare_angle': ('deg', 'graphite foot flare: each side at this angle from vertical, from the neck width '
                                   'out to the oxide post width; null -> no flare', 'flare_geometry, design_columns'),
    'columns.rho_graphite': ('kg/m3', 'column graphite density (mass, cost)', 'costs'),
    'columns.rho_oxide': ('kg/m3', 'oxide post density', 'costs'),
    'columns.f_3D': ('-', 'multiplier on the 1-D column heat for 3-D effects, total bottom heat only '
                          '(calibrated to the v3 FEA)', 'bottom_heat'),
    'columns.f_foot': ('-', 'heat at the column foot / 1-D column heat, for the floor hot-spot check only '
                            '(v3 FEA: 2.1 / 1.73 kW)', 'bottom_heat, floor_air'),
    'columns.plate_area': ('m2', 'bearing plate area per column (floor hot-spot check, cost), at most the area per '
                                 'column', 'floor_air, costs'),
    'floor.plate_t': ('m', 'floor plate thickness: foundation mass only (the part thicker than costs.t_bottom); '
                           'not in the heat calculation', '_system'),
    'floor.k_steel': ('W/m-K', 'fin conductivity', 'floor_air'),
    'floor.fin_h': ('m', 'fin height (under the plate)', 'floor_air'),
    'floor.fin_t': ('m', 'fin thickness', 'floor_air'),
    'floor.fin_pitch': ('m', 'fin spacing (center to center)', 'floor_air'),
    'floor.channel_clearance': ('m', 'gap below the fins; channel height = fin_h + clearance', 'floor_air'),
    'floor.v_air': ('m/s', 'air velocity in the channels (fixed value; used only with v_air_auto false); one pass, '
                           'flow length = D_tank', 'floor_air'),
    'floor.v_air_auto': ('-', 'size v_air per design: the lowest speed meeting the floor design limit',
                         'size_floor_air'),
    'floor.v_air_min': ('m/s', 'lower bound of the sized air speed', 'size_floor_air'),
    'floor.v_air_max': ('m/s', 'upper bound of the sized air speed', 'size_floor_air'),
    'floor.K_minor': ('-', 'minor-loss coefficient (inlet, outlet, louvers)', 'floor_air'),
    'floor.eta_fan': ('-', 'fan efficiency', 'floor_air'),
    'floor.T_limit_normal': ('C', 'API 650 base floor limit - reported as a margin only', 'floor_air'),
    'floor.T_limit_annexM': ('C', 'API 650 Annex M floor limit; the design limit when T_limit_design is null',
                             'floor_limit'),
    'floor.T_limit_design': ('C', 'floor design limit on the floor max and column spot (warning and optimizer '
                                  'constraint), below Annex M for fan-failure headroom; null -> T_limit_annexM',
                             'floor_limit'),
    'foundation.rho_concrete': ('kg/m3', 'concrete density of the structural mat and the high-temperature slab',
                                '_system'),
    'foundation.slab_t': ('m', 'high-temperature concrete slab thickness (placeholder)', '_system'),
    'foundation.cellular_glass_t': ('m', 'cellular glass thickness (placeholder)', '_system'),
    'foundation.rho_cellular_glass': ('kg/m3', 'cellular glass density', '_system'),
    'foundation.hung_kg_per_pair': ('kg', 'equipment hung from the deck per stick + heater pair (stick, heater, '
                                          'liner, shades, drives; placeholder); x (N_ps + N_h) / 2', '_system'),
    'shell.h_out': ('W/m2-K', 'convection coefficient, shell and deck to ambient (radiation added separately)',
                    'side_wall, roof'),
    'shell.emissivity': ('-', 'shell and deck emissivity (outside, and deck in the headspace)', 'side_wall, roof'),
    'shell.h_headspace': ('W/m2-K', 'argon natural-convection coefficient, roof Thermax to deck', 'roof'),
    'shell.emis_insulation': ('-', 'Thermax top-face emissivity', 'roof'),
    'economics.elec_price': ('$/MWh', 'price of lost heat in the tank report only (optimizer runs copy in their '
                                      'own price)', 'report'),
    'economics.heater_eff': ('-', 'heater efficiency in the tank report only (optimizer runs copy in eta_in)',
                             'report'),
    'block_axial_losses': ('-', 'true: roof + floor losses act as a heat sink inside the cell runs (read by '
                                'sizing.run_discharge)', 'sizing.py'),
}


def _flat(d, pre=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k != 'costs':
            out.update(_flat(v, pre + k + '.'))
        elif k != 'costs':
            out[pre + k] = v
    return out


def _v(x):
    if x is None:
        return 'null'
    if isinstance(x, bool):
        return 'true' if x else 'false'
    if isinstance(x, float) and (abs(x) >= 1e5 or 0 < abs(x) < 1e-3):
        return f"{x:.3g}"
    return _fmt(x)


def _cfg(ctx):
    return tk.merge_defaults(copy.deepcopy((ctx.get('base_cfg') or {}).get('tank')))


def _ref(c):
    return tk.tank_system_reference(copy.deepcopy(c))


def _plant_tank(ctx):
    cy = ctx.get('cy')
    return getattr(cy, 'tank', None) if cy is not None else None


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _fig_plan(r_in, r_out, r_hc, label):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle
    from . import layout as LY
    S, S_h = LY.square_side(r_in), LY.square_side(r_hc)
    p = LY.spacing('checkerboard', r_out, r_in, S_h ** 2)
    rot, webs = LY.webs('checkerboard', S, S_h, p)
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    n = 4
    ax.add_patch(Rectangle((-0.5 * p, -0.5 * p), n * p, n * p, fc='#b3b3b3', ec='none'))
    for i in range(n):
        for j in range(n):
            xy = np.array([i * p, j * p])
            if (i + j) % 2 == 0:
                ax.add_patch(Polygon(LY._square(S, rot) + xy, fc='white', ec='#1f3f8f', lw=1))
                ax.add_patch(Polygon(LY._square(0.17 * S, rot) + xy, fc='#3a6fc4', ec='none'))
            else:
                ax.add_patch(Polygon(LY._square(S_h, rot) + xy, fc='white', ec='#8f1f1f', lw=1))
                ax.add_patch(Circle(xy, 0.12 * S_h, fc='#d43c2c', ec='none'))
    ax.add_patch(Circle((p, p), r_out, fc='none', ec='#1f3f8f', ls='--', lw=1))
    ax.annotate('', xy=(2 * p, 0.62 * p), xytext=(p, 0.62 * p), arrowprops=dict(arrowstyle='<->', lw=0.9))
    ax.text(1.5 * p, 0.58 * p, 'p', fontsize=9, ha='center', va='top', bbox=dict(fc='white', ec='none', pad=0.5))
    ax.set_xlim(-0.55 * p, (n - 0.45) * p)
    ax.set_ylim(-0.55 * p, (n - 0.45) * p)
    ax.set_aspect('equal')
    ax.set_xlabel('m')
    ax.set_ylabel('m')
    txt = (f"p = {p:.2f} m  (stick-heater centers)\n"
           f"S = {S:.2f} m  (stick cavity side)\n"
           f"S_h = {S_h:.2f} m  (heater cavity side)\n"
           f"turned {rot:g} deg (thickest thinnest wall)\n"
           f"r_out = {r_out:.2f} m\n\n"
           f"(1) stick-heater wall  {webs['stick-heater'] * 1e3:.0f} mm\n"
           f"(2) stick-stick wall   {webs['stick-stick'] * 1e3:.0f} mm\n"
           f"(3) heater-heater wall {webs['heater-heater'] * 1e3:.0f} mm\n\n"
           "dashed circle: stick-cell\nanalysis annulus r_out")
    ax.text(1.03, 0.98, txt, transform=ax.transAxes, fontsize=7.5, va='top', ha='left', family='monospace')
    ax.set_title(f'Checkerboard plan ({label})', fontsize=9)
    fig.subplots_adjust(right=0.62)
    return fig, p, webs


def _fig_section():
    """Schematic half section of the tank with the heat-flow paths (not to scale)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.0, 7.4))
    R = lambda x0, y0, x1, y1, fc, **k: ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=fc,
                                                               ec=k.pop('ec', '#444444'), lw=k.pop('lw', 0.6), **k))
    thx = '#f1e3bf'
    R(0, 0, 9.6, 0.55, '#cfcfcf')
    ax.text(4.6, 0.27, 'structural concrete mat', ha='center', va='center', fontsize=7)
    R(0, 0.55, 9.6, 0.9, '#e8e2bd')
    ax.text(4.6, 0.72, 'cellular glass', ha='center', va='center', fontsize=7)
    R(0, 0.9, 9.6, 1.25, '#d9b99b')
    ax.text(4.6, 1.07, 'HT slab, rails, firebrick caps  (cost only: no heat path modeled)', ha='center',
            va='center', fontsize=7)
    R(0, 1.25, 9.6, 1.65, 'white')
    for x in np.arange(0.15, 9.3, 0.3):
        ax.plot([x, x], [1.65, 1.36], color='#555555', lw=0.8)
    R(0, 1.65, 9.25, 1.75, '#555555')
    # bottom stack
    R(0, 1.75, 8.0, 3.75, thx, hatch='...', ec='#999999')
    for xc in (0.9, 2.9, 4.9, 6.9):
        ax.add_patch(Rectangle((xc - 0.3, 1.75), 0.6, 0.06, fc='#333333', ec='none'))
        ax.add_patch(Rectangle((xc - 0.22, 1.81), 0.44, 0.4, fc='#b87d5b', ec='#444444', lw=0.5))
        ax.add_patch(Polygon([(xc - 0.09, 2.21), (xc + 0.09, 2.21), (xc + 0.09, 2.7), (xc + 0.26, 3.75),
                              (xc - 0.26, 3.75), (xc - 0.09, 2.7)], fc='#6e6e6e', ec='#333333', lw=0.5))
    ax.text(6.9, 2.0, 'oxide', fontsize=6, ha='left', va='center', color='#5a3010', rotation=0,
            bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.7))
    ax.annotate('graded graphite column\n(width follows creep allowable)', xy=(6.95, 3.3), xytext=(8.5, 3.15),
                fontsize=6.5, arrowprops=dict(arrowstyle='-', lw=0.5), va='center',
                bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.85))
    ax.text(5.9, 3.05, 'bottom Thermax', fontsize=7, ha='center', bbox=dict(fc=thx, ec='none', pad=0.5))
    # hot zone
    R(0, 3.75, 8.0, 7.75, '#9e9e9e')
    for k, xc in enumerate(np.arange(0.5, 7.8, 0.95)):
        if k % 2 == 0:
            R(xc - 0.22, 3.75, xc + 0.22, 7.75, 'white', ec='#1f3f8f', lw=0.5)
            R(xc - 0.07, 5.4, xc + 0.07, 7.75 + 1.2, '#3a6fc4', ec='none')
        else:
            R(xc - 0.16, 3.75, xc + 0.16, 7.75, 'white', ec='#8f1f1f', lw=0.5)
            R(xc - 0.04, 3.95, xc + 0.04, 7.75 + 1.2, '#d43c2c', ec='none')
    ax.text(4.0, 4.3, 'HOT ZONE: graphite cells (stick cavities blue, heaters red)', ha='center', fontsize=7.5,
            bbox=dict(fc='white', ec='none', pad=1, alpha=0.85))
    # side / top insulation, shell, headspace, deck
    R(8.0, 1.75, 9.0, 8.95, thx, hatch='...', ec='#999999')
    R(0, 7.75, 8.0, 8.95, thx, hatch='...', ec='#999999')
    ax.text(4.0, 8.35, 'roof Thermax (t_top)', ha='center', fontsize=7.5, bbox=dict(fc=thx, ec='none', pad=0.5))
    ax.text(8.5, 6.6, 'side Thermax\n(t_side)', ha='center', fontsize=7, rotation=90, va='center',
            bbox=dict(fc=thx, ec='none', pad=0.5))
    R(9.1, 1.65, 9.25, 12.0, '#555555')
    R(0, 11.85, 9.25, 12.0, '#555555')
    for x in np.arange(0, 9.0, 0.6):
        ax.plot([x, x + 0.3, x + 0.6], [10.95, 11.85, 10.95], color='#888888', lw=0.6)
    ax.plot([0, 9.1], [10.95, 10.95], color='#888888', lw=0.6)
    ax.text(4.6, 10.15, 'argon headspace: stick withdrawal space H_wd\n(withdrawn stick dashed)', ha='center',
            fontsize=7)
    ax.add_patch(Rectangle((1.4, 9.2), 0.14, 1.6, fc='none', ec='#3a6fc4', ls='--', lw=0.8))
    ax.text(6.9, 11.4, 'deck trusses (H_deck)', fontsize=6.5, ha='center',
            bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.9))
    ax.text(4.6, 12.25, 'deck / roof plate (area A_tank) -> ambient: h_out + radiation to T_amb', ha='center',
            fontsize=7)
    ax.plot([0, 0], [-0.2, 12.6], color='k', lw=0.6, ls='-.')
    ax.text(0.05, 12.5, 'CL', fontsize=7)
    ax.text(9.35, 11.0, 'steel shell\n(c_shell gap)', fontsize=6.5, ha='left')

    def arrow(p0, p1, txt, tx, ty, col='#c0392b', ha='left'):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=11, lw=1.8, color=col, zorder=5))
        ax.text(tx, ty, txt, fontsize=7.5, color=col, ha=ha, va='center', zorder=6,
                bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.9))
    arrow((7.0, 5.7), (10.6, 5.7), 'Q_side\n(cylindrical,\nover H)', 9.6, 6.55)
    arrow((7.4, 7.5), (9.9, 9.4), 'Q_edge (top)', 9.95, 9.55)
    arrow((7.4, 3.95), (9.9, 2.2), 'Q_edge (bottom)', 9.95, 2.45)
    arrow((3.0, 7.0), (3.0, 12.8), 'Q_top', 3.12, 9.4)
    arrow((2.9, 3.6), (2.9, 1.45), 'Q_bot,col\n(x f_3D)', 2.75, 2.95, ha='right')
    arrow((4.4, 3.6), (4.4, 1.45), 'Q_bot,thx', 4.55, 2.4)
    arrow((0.3, 1.45), (10.8, 1.45), '', 0, 0, col='#2f5f9e')
    ax.text(10.0, 1.05, 'floor air: in at T_amb\n(annual) or T_air,design;\nout +dT_air -> fans,\nexhaust',
            fontsize=6.5, color='#2f5f9e', ha='left', va='top')
    ax.text(10.75, 5.0, 'ambient\nT_amb', fontsize=7, ha='left')
    # dimension brackets
    for y0, y1, t in ((1.75, 3.75, 'L_bot'), (3.75, 7.75, 'H'), (7.75, 8.95, 't_top'), (8.95, 10.95, 'H_wd'),
                      (10.95, 11.85, 'H_deck')):
        ax.annotate('', xy=(-0.35, y1), xytext=(-0.35, y0), arrowprops=dict(arrowstyle='<->', lw=0.6))
        ax.text(-0.45, 0.5 * (y0 + y1), t, rotation=90, ha='right', va='center', fontsize=7)
    ax.set_xlim(-1.1, 12.3)
    ax.set_ylim(-0.3, 12.9)
    ax.set_aspect('equal')
    ax.axis('off')
    return fig


def _fig_network():
    b = {
        'hz': (3.7, 7.3, 'Hot-zone graphite\nT_side = block mean,  T_top = top ring,  T_bot = bottom ring', 'io'),
        'side': (0.75, 5.75, 'Side Thermax\ncylindrical r_i -> r_o\nover H', 'proc'),
        'edge': (2.25, 5.75, 'Edges (top,\nbottom)\nS = 0.54 pi D_hot', 'proc'),
        'roof': (3.75, 5.75, 'Roof Thermax\nplanar, t_top\narea A_hot', 'proc'),
        'col': (5.35, 5.75, 'N_col columns\ngraphite -> joint\n-> oxide, x f_3D', 'proc'),
        'thx': (6.75, 5.75, 'Bottom Thermax\nA_hot - N_col A_mean\nthickness L_bot', 'proc'),
        'shell': (1.5, 4.2, 'Steel shell, T_shell\nh_out + eps sigma T^4', 'proc'),
        'hs': (3.75, 4.2, 'Argon headspace\nh_hs + eps_hs sigma T^4', 'proc'),
        'floor': (6.05, 4.2, 'Floor plate + fins\nT_floor (avg) = cold face', 'proc'),
        'deck': (3.75, 2.75, 'Deck / roof, A_tank\nh_out + eps sigma T^4', 'proc'),
        'air': (6.05, 2.75, 'Forced-air channels\nh_eff, dT_air = Q_bot/(rho V c_p)', 'loop'),
        'amb': (2.3, 1.2, 'Ambient air T_amb\n(annual mean; also on the design day)', 'out'),
        'exh': (6.05, 1.2, 'Exhaust air\nfan power dp V / eta_fan', 'out'),
    }
    a = [('hz', 'side'), ('hz', 'edge'), ('hz', 'roof'), ('hz', 'col'), ('hz', 'thx'),
         ('side', 'shell'), ('edge', 'shell'), ('roof', 'hs'), ('hs', 'deck'), ('deck', 'amb'),
         ('shell', 'amb'), ('col', 'floor'), ('thx', 'floor'), ('floor', 'air'), ('air', 'exh', 'T_in -> T_in + dT')]
    g = [(0.05, 5.12, 7.45, 6.6, 'insulation paths (1-D Kirchhoff conduction)'),
         (4.6, 0.6, 7.45, 4.72, 'floor cooling (fixed point on T_floor)')]
    return flowchart(b, a, size=(7.5, 8.0), groups=g, fontsize=7.5)


def _fig_losses(res, c):
    import matplotlib.pyplot as plt
    T = np.arange(1200.0, 2501.0, 50.0)
    L = [tk.losses(x, x, x, res.geo, res.hz, res.cols, c) for x in T]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for k, lab in (('Q_side', 'side'), ('Q_edge', 'edges'), ('Q_top', 'roof'), ('Q_bot_col', 'bottom: columns'),
                   ('Q_bot_thx', 'bottom: Thermax'), ('Q_total', 'total')):
        ax.plot(T, [d[k] / 1e3 for d in L], lw=2.2 if k == 'Q_total' else 1.3, label=lab,
                color='k' if k == 'Q_total' else None)
    ax.set_xlabel('uniform hot-face temperature [C]')
    ax.set_ylabel('loss [kW]')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)
    ax2 = ax.twinx()
    ax2.plot(T, [d['Q_total'] * 86400 / res.hz.E_th * 100 for d in L], ls=':', color='k')
    ax2.set_ylabel('total, % of stored swing per day (dotted)', fontsize=8)
    return fig


def cd_neck_name(cd):
    """What sets the smallest column section, in words."""
    return {'buckling': 'buckling', 'w_min': 'w_min', 'creep': 'creep alone'}.get(cd.neck_rule, cd.neck_rule)


def cd_ox_name(col):
    """Plain name of the oxide post material (columns.oxide)."""
    return {'dense_alumina': 'dense sintered alumina', 'high_al': 'a high-alumina refractory'}.get(
        col.get('oxide', 'dense_alumina'), str(col.get('oxide')))


def _column_profile(cd, c, T_hot):
    """tank.column_profile of the design point (T_hot = the design T)."""
    return tk.column_profile(cd, c['columns'], T_hot)


def _fig_columns(res, c, T_hot):
    import matplotlib.pyplot as plt
    col = c['columns']
    cd = res.cols
    pr = _column_profile(cd, c, T_hot)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    T = np.linspace(800, 2550, 300)
    a1.semilogy(T, tk.sigma_allow(T, col) / 1e6, color='k', label='sigma_allow(T)')
    A_min = cd.A_min
    top = 'w_max' if cd.area_rule == 'w_max' else 'load-sized'
    low = {'buckling': 'buckling', 'w_min': 'w_min'}.get(cd.neck_rule, 'buckling')
    for v, lab, ls, f in ((cd.F / cd.A_top / 1e6, f'F / A_top ({top}) = {cd.F / cd.A_top / 1e6:.2f} MPa', '--', 0.9),
                          (cd.F / A_min / 1e6, f'F / A_min ({low}) = {cd.F / A_min / 1e6:.1f} MPa', ':', 1.06),
                          (col['sigma_ox'] / 1e6, f"sigma_ox = {col['sigma_ox'] / 1e6:.1f} MPa (oxide, up to T1)", '-.',
                           1.06)):
        a1.axhline(v, ls=ls, lw=0.9, color='#2f5f9e')
        a1.text(1290, v * f, lab, fontsize=6.5, color='#2f5f9e', va='bottom' if f > 1 else 'top')
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
    a1.set_ylim(1.5, 30)
    a1.yaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20]))
    a1.yaxis.set_major_formatter(FixedFormatter(['2', '3', '5', '10', '20']))
    a1.yaxis.set_minor_formatter(NullFormatter())
    a1.axvline(col['T1'], color='#B5520A', lw=0.8)
    a1.text(col['T1'] + 15, 1.7, f"T1 {col['T1']:.0f} C", fontsize=7, color='#B5520A', rotation=90)
    a1.set_xlabel('T [C]')
    a1.set_ylabel('stress [MPa]')
    a1.set_title('creep allowable and section stresses', fontsize=8.5)
    a1.grid(alpha=0.3, which='both')
    for y, w, fc in ((pr['yg'], pr['wg'], '#6e6e6e'), (pr['yo'], pr['wo'], '#b87d5b')):
        a2.fill_betweenx(y, -w * 500, w * 500, color=fc)
    a2.set_xlabel('width or diameter [mm]'
                  if col.get('round_below_thickness', True) else
                  'column width [mm] (thickness %.0f mm)' % (col['thickness'] * 1e3))
    a2.set_ylabel('height above floor plate [m]')
    a2.set_xlim(-max(pr['wg']) * 650, max(pr['wg']) * 650)
    t2 = a2.twiny()
    t2.plot(np.concatenate([pr['To'], pr['Tg']]), np.concatenate([pr['yo'], pr['yg']]), color='#c0392b')
    t2.set_xlabel('temperature [C] (red)', fontsize=8, color='#c0392b')
    a2.axhline(cd.L_ox, color='#B5520A', lw=0.7, ls='--')
    a2.text(-max(pr['wg']) * 630, cd.L_ox + 0.03, f"joint {pr['Tj']:.0f} C", fontsize=7, color='#B5520A')
    fig.tight_layout()
    return fig, pr


def _fig_floor(res, c, T_hot):
    import matplotlib.pyplot as plt
    V = np.linspace(2.0, 12.0, 21)
    out = []
    for v in V:
        c2 = copy.deepcopy(c)
        c2['floor']['v_air'] = float(v)
        _, fl, _ = tk.bottom_and_floor(res.cols, res.geo.A_hot, res.geo.D_tank, T_hot, c['T_air_design'], c2)
        out.append(fl)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(V, [f['T_floor_max'] for f in out], label='floor max (outlet end)')
    ax.plot(V, [f['T_floor_avg'] for f in out], label='floor average (bottom-stack cold face)')
    ax.plot(V, [f['T_floor_col'] for f in out], label='under a column (bearing plate)')
    ax.axhline(c['floor']['T_limit_annexM'], color='#B5520A', ls='--', lw=0.9)
    ax.text(V[0], c['floor']['T_limit_annexM'] + 3, f"T_limit_annexM {c['floor']['T_limit_annexM']:.0f} C",
            fontsize=7, color='#B5520A')
    ax.axvline(res.floor_design.get('v_air', c['floor']['v_air']), color='k', lw=0.6, ls=':')
    ax.set_xlabel('channel air velocity v_air [m/s]')
    ax.set_ylabel('temperature [C], design-day air')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc='upper center')
    ax2 = ax.twinx()
    ax2.plot(V, [f['P_fan'] / 1e3 for f in out], color='k', ls='-.', lw=1)
    ax2.set_ylabel('fan power [kW] (dash-dot)', fontsize=8)
    return fig


def _fig_sink(sink, T_max, T_min):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(sink.T_C, sink.q_top, label='q_top (roof)')
    ax.plot(sink.T_C, sink.q_bot, label='q_bot (bottom stack + floor)')
    ax.axvspan(T_min, T_max, color='#dddddd', alpha=0.6, lw=0)
    ax.set_xlabel('hot-face (ring node) temperature [C]')
    ax.set_ylabel('W per m2 of hot-zone plan area')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)
    return fig


def _fig_order():
    b = {
        'in': (3.4, 8.78, 'StickInputs (stick_from_run)  +  input file tank: block (merge_defaults)', 'io'),
        'hz': (3.4, 7.98, 'size_hot_zone: N_ps = ceil(P_rated / P_stick), pitch, D_hot, fill, m_g, E_th, mismatch',
               'proc'),
        'geo': (3.4, 7.18, 'tank_geometry: D_tank, H_tank, H_wd, A_hot, A_tank, p_bear (+ range warnings)', 'proc'),
        'col': (2.6, 6.26, 'design_columns(T_max, T_f): pitch from capacity,\ngraded section, joint at T1 -> S_g, S_ox',
                'loop'),
        'fl': (2.6, 5.30, 'bottom_and_floor (design-day air): bottom_heat(T_f)\n<-> floor_air -> T_f,avg '
                          '(tol 1e-3 K, <= 60 it.)', 'loop'),
        'dec': (6.0, 5.78, 'T_f moved\n> 1e-3 K ?\n(<= 30 passes)', 'dec'),
        'des': (3.4, 4.34, 'design = losses(T_max, design-day air);  floor-limit warnings  (floor_design)', 'proc'),
        'pk': (3.4, 3.62, 'loss_peak = losses(T_max, annual air);  loss_fn(T) defined', 'proc'),
        'cyc': (3.4, 2.90, 'loss_cycle: losses() at <= 60 history points, trapezoid;  E_loss, E_side', 'proc'),
        'cost': (3.4, 2.18, 'costs (V_dot from design floor)  ->  weights  ->  foundation pressure', 'proc'),
        'cor': (3.4, 1.46, 'economics (report);  stick_correction: penalty_frac', 'proc'),
        'out': (3.4, 0.70, 'CellLossSink.from_system  ->  TankResult (+ mismatch / discharge-only warnings)', 'out'),
    }
    a = [('in', 'hz'), ('hz', 'geo'), ('geo', 'col'), ('col', 'fl'), ('fl', 'dec', '', 0.25),
         ('dec', 'col', 'yes', 0.25), ('dec', 'des', 'no', -0.2), ('des', 'pk'), ('pk', 'cyc'), ('cyc', 'cost'),
         ('cost', 'cor'), ('cor', 'out')]
    g = [(0.35, 4.85, 7.1, 6.85, '_design_bottom: outer fixed point on the floor temperature')]
    return flowchart(b, a, size=(7.2, 9.4), groups=g, fontsize=7.5)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def _inputs_table(doc, c):
    d = _flat(tk.TANK_DEFAULTS)
    u = _flat(c)
    rows = []
    for k, dv in d.items():
        uv = u.get(k)
        unit, mean, where = DESC.get(k, ('', '', ''))
        diff = (dv != uv) and not (dv is None and uv is None)
        if k.split('.')[-1] in OPT_SET or k in OPT_SET:
            mean += ' [set per design by the optimizer]'
        rows.append([k, _v(dv), (_v(uv), {'bold': True}) if diff else _v(uv), unit, mean, where])
    doc.table(['key (tank.)', 'code default', 'in use (input file)', 'unit', 'meaning', 'used in'], rows,
              widths=[1.35, 0.65, 0.7, 0.55, 2.75, 1.1], size=7.5)


def _constants_table(doc):
    A = tk.AIR
    kg = ', '.join(f"{t:.0f}:{k:.0f}" for t, k in zip(tk._KG_T, tk._KG_K))
    rows = [
        ['Stefan-Boltzmann sigma', f"{tk.SIGMA:.6g} W/m2-K4", 'all radiation terms'],
        ['g', f"{tk.G} m/s2", 'column load, foundation'],
        ['R (gas constant)', f"{tk.R_GAS} J/mol-K", 'creep Arrhenius term'],
        ['kcal', f"{tk.KCAL:.0f} J", 'Q_kcal -> J/mol'],
        ['steel density', f"{tk.RHO_STEEL:.0f} kg/m3", 'shell, bottom mass'],
        ['air properties (fixed, ~60 C)', f"rho {A['rho']}, mu {A['mu']:.4g}, k {A['k']}, cp {A['cp']:.0f}, "
                                          f"Pr {A['Pr']}", 'floor_air (all conditions)'],
        ['edge shape factor', '0.54 x edge length, 2 edges', 'losses (Q_edge)'],
        ['friction factor', 'Petukhov f = (0.79 ln Re - 1.64)^-2', 'floor_air'],
        ['Nusselt number', 'Gnielinski, valid 3e3 < Re < 5e6', 'floor_air'],
        ['fin efficiency', 'tanh(mH)/(mH), adiabatic tip', 'floor_air'],
        ['oxide k(T), dense_alumina', '5.5 + 34.5 exp(-0.0033 (T[C] - 20))  W/m-K (Munro 1997, dense sintered '
                                      'alumina, 20-1400 C)', 'k_oxide, psi_oxide'],
        ['oxide k(T), high_al', '2.8 + 1000 / T[K]  W/m-K (high-alumina refractory)', 'k_oxide, psi_oxide'],
        ['column graphite k(T)', f"table T[C]:k[W/m-K] = {kg}; held constant outside", 'k_graphite (Mersen 2020)'],
        ['Thermax k(T)', 'properties.thermax_tcx (section 7), exact Kirchhoff integral', 'k_thermax, phi_thermax'],
        ['storage carbon block rho, cp', 'properties.storage_rho / storage_cp (section 7) via the stick model',
         'm_graphite, E_th'],
        ['provisional heat-to-electricity ratio', '0.45 (cell_loss_sink eta_e; stick_from_run fallback)',
         'cell_loss_sink, stick_from_run'],
        ['reference-mode storage density', '1450 kg/m3 (fill only)', 'tank_system_reference'],
        ['bearing warning', '225 kPa (hard-coded, independent of soil_allowable)', 'tank_geometry'],
        ['API 650 usual range (warning)', 'H_tank 10-30 m, D_tank 15-80 m', 'tank_geometry'],
    ]
    doc.table(['constant / correlation', 'value', 'where'], rows, widths=[1.9, 3.4, 1.8], size=7.5)


COST_LINES = [   # name, quantity basis, rate key, rate unit
    ('tank shell', 'pi D_tank H_tank t_shell rho_steel', 'steel_per_t', '$/t'),
    ('tank bottom', 'A_tank t_bottom rho_steel (1 + annular frac)', 'steel_per_t', '$/t'),
    ('roof, ring girder, wind girders', 'A_tank roof_kg_m2', 'steel_per_t', '$/t'),
    ('deck trusses', 'A_tank deck_kg_m2 (low/central/high)', 'deck_per_t', '$/t'),
    ('gas tightness, nozzles', 'fixed + per penetration x (N_ps + N_h)', None, '$ + $/pen.'),
    ('Thermax side', 'pi (r_o^2 - r_i^2)(L_bot + t_rgf + H + t_top) rho_thx', 'thermax_per_kg', '$/kg'),
    ('Thermax top', 'A_hot t_top rho_thx', 'thermax_per_kg', '$/kg'),
    ('Thermax bottom', '(A_hot L_bot - N_col (V_g + V_ox)) rho_thx', 'thermax_per_kg', '$/kg'),
    ('base RGF sheet', 'A_hot t_rgf', 'base_rgf_per_m3', '$/m3'),
    ('column graphite', 'N_col V_g rho_graphite', 'column_graphite_per_kg', '$/kg'),
    ('oxide posts', 'N_col V_ox rho_oxide', 'oxide_per_kg', '$/kg'),
    ('bearing plates', 'N_col plate_area bearing_plate_t rho_steel', 'structural_steel_per_kg', '$/kg'),
    ('column tie grid', 'N_col', 'tie_grid', '$/column'),
    ('floor plate, fins, welds', 'A_tank', 'floor_per_m2', '$/m2'),
    ('HT slab, rails, firebrick', 'A_tank', 'slab_per_m2', '$/m2'),
    ('cellular glass', 'A_tank', 'cellular_glass_per_m2', '$/m2'),
    ('structural mat', 'A_tank mat_thickness', 'mat_per_m3', '$/m3'),
    ('fans, louvres, exhaust, controls', 'V_dot (design floor)', 'fans_per_m3s', '$/(m3/s)'),
]


def _r(x):
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:g}"


def _tri(v):
    v = np.broadcast_to(np.asarray(v, float), (3,))
    return ' / '.join(_r(float(x)) for x in v)


def _cost_table(doc, c, res, res2):
    k = c['costs']
    rows = []
    for name, basis, rk, unit in COST_LINES:
        ln = res.cost['lines'][name]
        rate = (f"{_tri(k['gas_tight_fixed'])} + {_tri(k['per_penetration'])}" if rk is None else _tri(k[rk]))
        q = ln['qty'][1]
        r = [name, basis, rate, unit, f"{_fmt(q)} {ln['unit']}", f"{ln['cost'][1] / 1e6:.2f}"]
        if res2 is not None:
            r.append(f"{res2.cost['lines'][name]['cost'][1] / 1e6:.2f}")
        rows.append(r)
    tot = ['total (tank)', '', '', '', '', (f"{res.cost['total'][1] / 1e6:.2f}", {'bold': True})]
    sg = ['storage carbon block (separate)', 'm_graphite', _tri(k['storage_graphite_per_kg']), '$/kg',
          f"{res.hz.m_graphite / 1e3:,.0f} t", f"{res.cost['storage_graphite'][1] / 1e6:.2f}"]
    if res2 is not None:
        tot.append((f"{res2.cost['total'][1] / 1e6:.2f}", {'bold': True}))
        sg.append(f"{res2.cost['storage_graphite'][1] / 1e6:.2f}")
    rows += [tot, sg]
    head = ['line', 'quantity', 'rate low / central / high', 'unit', 'ref. qty (central)', 'ref. $M']
    w = [1.25, 1.85, 1.35, 0.6, 0.95, 0.5]
    if res2 is not None:
        head.append('design $M')
        w = [1.2, 1.75, 1.3, 0.55, 0.85, 0.45, 0.5]
    doc.table(head, rows, widths=w, size=7)


def _summary_vals(res):
    hz, g, cd, c = res.hz, res.geo, res.cols, res.cfg
    pk, cyc, d, fl = res.loss_peak, res.loss_cycle, res.design, res.floor_design
    t = c['columns']['thickness']
    E = hz.E_th
    return [
        ('t_side / t_top', 'm', f"{c['t_side']:.2f} / {c['t_top']:.2f}"),
        ('sticks N_ps (= heaters N_h)', '-', f"{hz.N_ps}" if hz.N_ps else 'n/a (hot zone given)'),
        ('hot zone D_hot x H', 'm', f"{hz.D_hot:.1f} x {hz.H_block:.2f}"),
        ('fill (graphite / hot-zone volume)', '-', f"{hz.fill:.3f}"),
        ('storage carbon block', 't', f"{hz.m_graphite / 1e3:,.0f}"),
        ('stored swing E_th', 'GWh_th', f"{E / 3.6e12:.2f}"),
        ('energy mismatch', '%', f"{hz.energy_mismatch * 100:+.1f}" if np.isfinite(hz.energy_mismatch) else 'n/a'),
        ('tank D x H (H_wd)', 'm', f"{g.D_tank:.1f} x {g.H_tank:.1f} ({g.H_wd:.2f})"),
        ('column-grid load p_bear', 'kPa', f"{g.p_bear / 1e3:.0f}"),
        ('columns: number, pitch, load', '-, m, kN', f"{cd.N_col:.0f}, {cd.pitch:.2f}, {cd.F / 1e3:.0f}"),
        ('area per column, set by', 'm2', f"{cd.pitch ** 2:.2f}, {tk._AREA_RULE.get(cd.area_rule, cd.area_rule)}"),
        ('graphite top -> neck (-> flare), length', 'mm, m',
         f"{tk.section_label(cd.A_top, c['columns'])} -> {tk.section_label(cd.A_neck, c['columns'])} ({cd.neck_rule})"
         + (f" (-> {tk.section_label(cd.A_joint, c['columns'])} over {cd.L_flare * 1e3:.0f} mm)" if cd.L_flare > 0
            else '') + f", {cd.L_g:.2f}"),
        ('neck Euler load / column load', '-', f"{cd.P_cr / cd.F:.2f}"),
        ('oxide post, length', 'mm, m', f"{tk.section_label(cd.A_ox, c['columns'])}, {cd.L_ox:.2f}"),
        ('peak loss: side / edges / roof', 'kW', f"{pk['Q_side'] / 1e3:.0f} / {pk['Q_edge'] / 1e3:.0f} / "
                                                 f"{pk['Q_top'] / 1e3:.0f}"),
        ('peak loss: bottom (columns / Thermax)', 'kW', f"{pk['Q_bot'] / 1e3:.0f} ({pk['Q_bot_col'] / 1e3:.0f} / "
                                                        f"{pk['Q_bot_thx'] / 1e3:.0f})"),
        ('peak loss total, % per day', 'kW, %', f"{pk['Q_total'] / 1e3:.0f}, {pk['Q_total'] * 86400 / E * 100:.2f}"),
        ('cycle-average loss total, % per day', 'kW, %', f"{cyc['Q_total'] / 1e3:.0f}, "
                                                         f"{cyc['Q_total'] * 86400 / E * 100:.2f}"),
        ('shell / roof Thermax top / deck (peak)', 'C', f"{pk['T_shell']:.0f} / {pk['T_ins_top']:.0f} / "
                                                         f"{pk['T_deck']:.0f}"),
        ('joint T (design-day)', 'C', f"{d['T_joint']:.0f}"),
        ('floor avg / max / column spot (design day)', 'C', f"{fl['T_floor_avg']:.0f} / {fl['T_floor_max']:.0f} / "
                                                            f"{fl['T_floor_col']:.0f}"),
        ('floor air V_dot, dT_air, h_eff', 'm3/s, K, W/m2-K', f"{fl['Vdot']:.1f}, {fl['dT_air']:.1f}, "
                                                              f"{fl['h_eff']:.1f}"),
        ('floor-channel Re, fin efficiency', '-', f"{fl['Re']:,.0f}, {fl['eta_fin']:.2f}"),
        ('pressure drop, fan power', 'Pa, kW', f"{fl['dp']:.0f}, {fl['P_fan'] / 1e3:.1f}"),
        ('foundation pressure', 'kPa', f"{res.foundation_pressure / 1e3:.0f}"),
        ('tank capex low / central / high', '$M', ' / '.join(f"{x / 1e6:.1f}" for x in res.cost['total'])),
        ('sink f_open = 1/fill; q_top, q_bot at T_max', '-, W/m2',
         f"{res.cell_sink.f_open:.2f}; {res.cell_sink.q(res.cols.T_design)[0]:.0f}, "
         f"{res.cell_sink.q(res.cols.T_design)[1]:.0f}"),
    ]


# --------------------------------------------------------------------------
# Section 5
# --------------------------------------------------------------------------
def sec_tank(doc, ctx):
    c = _cfg(ctx)
    col, fl_c, sh = c['columns'], c['floor'], c['shell']
    ref = _ref(c)
    T_ref_max = ref.cols.T_design
    plant = _plant_tank(ctx)
    cy = ctx.get('cy')

    doc.h1('5. Tank and plant')
    doc.p("thermal/tank.py scales the per-stick results of the cell model up to a whole plant. The plant has one "
          "hot zone: a single continuous carbon block holding the stick cavities and heater cavities, in one "
          "of four layout patterns (section 5.1). Every stick is surrounded by heaters, so there are heaters all "
          "around the edge of the hot zone.")
    doc.p("The hot zone sits inside a gas-tight steel tank of the API 650 type (API 650 is the standard for "
          "welded steel storage tanks). The side, roof and bottom insulation is Thermax. The hot zone stands on "
          "support columns: graphite at the hot top, an oxide (ceramic) post at the cooler bottom, with the "
          "graphite width tapered to suit the local temperature (section 5.4). The columns pass through the "
          "bottom insulation to a finned steel floor cooled by forced air. Under the floor are a high-temperature "
          "concrete slab, cellular glass insulation and a concrete mat.")
    doc.p("Every calculation in tank.py is closed form or a 1-D integral and takes milliseconds, so the "
          "optimizer can run the whole tank model for every design it tries.")
    doc.p("In tank.py temperatures are in C unless the name ends in _K. The main functions are ",
          ('stick_from_run', {'mono': True}), " (reads the per-stick inputs from a cell run), ",
          ('tank_system', {'mono': True}), " (builds the full plant), ", ('tank_system_reference', {'mono': True}),
          " (same, but with the hot zone given directly; we use it for the v3 design point, the reference case "
          "below), ", ('cell_loss_sink / CellLossSink', {'mono': True}), " (the roof and floor losses as a heat "
          "sink on the cell model) and ", ('calibrate_f3d', {'mono': True}), " (fits the column 3-D factor, "
          "section 5.4).")
    doc.review("tank.py says its assumptions come from a design brief, 'steel_tank_system_brief.md' (sections "
               "2-8). That file isn't in the repository, so we can't check those references. [confidence high; "
               "affects reviewability only] (tank.py:1)")

    doc.h3('Inputs of the tank model')
    doc.p("All inputs come from the tank: block of the input file, laid over the code defaults in tank.TANK_DEFAULTS "
          "(tank.py:40-89). Any key missing from the input file takes its default. (merge_defaults also turns numeric "
          "strings such as '25.0e6' into floats.) Bold values in the table differ from the code default. Cost "
          "rates are in section 5.8. For every design, the optimizer overwrites t_side, t_top and L_bot (all "
          "three are optimizer design variables), P_rated, duration_hr, layout and block_axial_losses "
          "(optimize.design_cfg). It also puts its own cost inputs into the cost rates, and its electricity "
          "price and charging efficiency into the tank report's economics (optimize.apply_tank_costs).")
    _inputs_table(doc, c)
    if tk.TANK_DEFAULTS['floor']['T_limit_annexM'] != fl_c['T_limit_annexM']:
        doc.review(f"The code default floor.T_limit_annexM is {tk.TANK_DEFAULTS['floor']['T_limit_annexM']:.0f} C, "
                   f"but the input file uses {fl_c['T_limit_annexM']:.0f} C. If the input-file key were ever removed, the "
                   "default would apply with no warning. (tank.py TANK_DEFAULTS, input file tank.floor)")
    doc.h3('Fixed internal constants and correlations')
    _constants_table(doc)

    # ---------------- 5.1
    doc.h2('5.1 Hot-zone layout and sizing')
    doc.p("The tank model takes these results from one discharge run of the cell model (tank.stick_from_run, "
          "which returns a StickInputs):")
    doc.bl([
        "P_stick = E_e / t_end: the stick's electrical power averaged over the discharge. E_e is the electricity "
        "it makes while it is in the block (the integral of P_elec), and t_end is when it is pulled out (the "
        "cutoff when the shades are fully open).",
        "E_stick,th = rho V int c_p dT from T_min to T_max: the heat the stick cell's ring of graphite stores "
        "between T_min and T_max (its stored swing), with V_block = pi (r_out^2 - r_in^2) H.",
        "eta_block = E_e / E_rad: electricity out per unit of heat the block radiates into the stick. We use it to "
        "turn a heat loss into an electricity loss. If E_rad = 0 it falls back to 0.45.",
        "Temperature histories: T_avg(t), the volume-average block temperature, and T_top(t) and T_bot(t), the "
        "area-weighted average temperatures of the top and bottom rings of the block (the block is split into "
        "axial rings). They come from snapshots every 600 s, interpolated onto the solver time steps.",
        "Heater cavity area A_hcav = (pi r_hc / 2)^2. The cavity is a square of side pi r_hc / 2, which has the "
        "same perimeter as a circle of radius r_hc, the heater cell's equivalent radius (from the heater element "
        "radius and area_ratio, or from the optimizer's heater search).",
        "E_sink: the heat the roof and floor sink removes during the run (section 5.7).",
    ])
    from . import layout as LY
    doc.p("Layout (thermal/layout.py, tank.layout; optimizer input layout.pattern). Sticks and heaters share one "
          "carbon block, in one of four patterns. Every stick must be fully surrounded by heaters, including "
          "the sticks at the edge, so there are extra heaters around the perimeter. In general, then, the number "
          "of heaters N_h is not the same as the number of sticks N_ps. In the table, 'bulk' means far from the "
          "edge, and d is the center-to-center spacing between a stick and a neighboring heater:")
    doc.table(['pattern', 'heaters around a stick', 'sticks around a heater', 'heaters per stick (bulk)',
               'k = plan area per stick / d^2'],
              [[nm, str(p['around_stick']), str(p['around_heater']), f"{p['rho']:g}", f"{p['k']:.3f}"]
               for nm, p in LY.PATTERNS.items()], widths=[1.3, 1.3, 1.3, 1.3, 1.6])
    doc.p("Number of sticks (size_hot_zone -> layout.plan). The plant needs N_req = ceil(P_rated / P_stick) "
          "sticks. Below 20 sticks only 'feasible' counts are allowed: we take the smallest Tier A count >= N_req. "
          "A Tier A cluster is one where every stick is fully surrounded by heaters, no empty stick site is "
          "enclosed by heaters, every site inside the cluster's outline (its convex hull) is filled, and there "
          "are at least three mirror axes (D3 / D4 / D6 symmetry). From 20 sticks up, N_ps = N_req. The sticks "
          "take the N_ps sites nearest the symmetric center point that needs the fewest heaters, which gives a "
          "round cluster. N_h is every heater site next to a stick. As the plant grows, the heaters per stick "
          "approach the bulk value in the table.")
    doc.code(LY.table())
    doc.fig(LY.plot_patterns(), "Feasible (Tier A) layouts below 20 sticks: sticks (blue squares) and heaters "
                                "(red circles) at unit stick-heater spacing. Each title gives N_ps + N_h.", width=6.4,
            name='Figure 5.1a')
    doc.eq(r'A_s = \pi r_{out}^2 + \rho\,A_{hcav} = k\,d^2,\qquad D_{hot} = 2\,d \max_j |v_j|',
           where='A_s: plan area per stick: its cell circle (graphite + cavity) plus its share of heater cavities, '
                 'rho (heaters per stick in the bulk) times A_hcav; d: stick-heater center spacing [m]; D_hot: '
                 'hot-zone diameter [m]; v_j: corners of the graphite outline, as positions at unit spacing '
                 'measured from the cluster center. The outline (layout.graphite_outline) is the convex hull of '
                 'every site\'s lattice cell, an octagon for the small checkerboard clusters (Nate 2026-12-02), so '
                 'the hot-zone circle encloses all the graphite. For the checkerboard, k = 2 and d equals the old '
                 'pitch p = sqrt(A_c / 2), with A_c the plan area per stick.')
    doc.eq(r'm_g = \rho_g H \left[A_{out} d^2 - N_{ps} S^2 - N_h A_{hcav}\right],\qquad '
           r'\phi_{fill} = \frac{N_{ps}\,\pi (r_{out}^2 - r_{in}^2) H}{A_{hot} H}',
           where='m_g: graphite mass [kg], used for the cost and for the column and foundation loads. It is the '
                 'graphite outline (area A_out at unit spacing: the convex hull of the cavities\' lattice cells, '
                 'so the perimeter heaters have graphite around them and the notches between them are filled) '
                 'minus the cavities (S: stick cavity side), and never less than the stick cells\' own graphite. '
                 'The rest of the hot-zone circle is insulation. The '
                 'side-loss calculation still uses the full circle, which overstates the side loss (conservative). '
                 'Only the stick cells\' graphite, N_ps V_block, swings in temperature and stores energy (E_th). '
                 'phi_fill: the fill fraction, the share of the hot-zone volume that is stick-cell graphite; it '
                 'spreads the roof and floor loss over the cells (section 5.7).')
    doc.eq(r'E_{th} = N_{ps} E_{stick,th},\qquad \epsilon_E = \frac{N_{ps} E_{stick,e}}{P_{rated}\,t_{dur}} - 1',
           where='E_th: the plant\'s stored swing; epsilon_E (energy_mismatch): how much more energy the plant '
                 'delivers than its rating, as a fraction (t_dur: rated duration). It is reported, with a warning '
                 'above 1 %. Rounding up to a feasible stick count makes it positive. The optimizer treats '
                 'epsilon_E < -1 % as a constraint violation.')
    doc.p("Heaters. The N_h heaters charge the stick cells' graphite, so each heater cell holds N_ps / N_h of a "
          "stick cell's graphite (heater.cell_graphite_ratio, section 4.6). The heater power, element, leads, "
          "heater capex and charging power are all per heater, times N_h. The optimizer needs (N_ps, N_h) before "
          "its heater search, so it sets them first with a provisional heater (optimize.plant_counts). If the "
          "cavity the search picks changes the counts, it repeats the search once. The equipment hung "
          "from the deck (sticks, heaters, liners, shades, drives) weighs foundation.hung_kg_per_pair x "
          "(N_ps + N_h) / 2. It loads the foundation (section 5.6) but not the columns (section 5.2).")
    doc.p("Carbon block walls between cavities (tank.cavity_webs -> layout.webs). The thinnest wall must be at least "
          "geometry.min_wall (an optimizer constraint). Both cavities are squares (Nate 2026-12-01: heater "
          "cavities are square too, aligned with the stick cavities). Their sides are S = pi r_in / 2 for the "
          "stick and S_h = pi r_hc / 2 for the heater, so each square has the same perimeter as the round cavity "
          "of its 1-D cell. The two squares are turned together by 0 or 45 deg, whichever gives the thicker "
          "thinnest wall; these are the only orientations we consider buildable. On the checkerboard that is "
          "0 deg, with the stick and heater faces facing each other:")
    doc.eq(r'w_{sh} = d - (S + S_h)/2,\quad w_{ss} = \sqrt{2}\,(d - S),\quad w_{hh} = \sqrt{2}\,(d - S_h)'
           r'\qquad (45^\circ:\ w_{sh} = d - (S + S_h)/\sqrt{2},\ w_{ss} = \sqrt{2}\,d - S)')
    doc.p("(w_sh, w_ss, w_hh: the stick-heater, stick-stick and heater-heater walls.) In general (any pattern or "
          "rotation) the walls are the exact distances from each square to its nearest neighbor of each kind. The spacing uses the true "
          "areas, k d^2 = pi (r_out^2 - r_in^2) + S^2 + rho S_h^2, so the lattice holds exactly the 1-D stick "
          "cell's graphite per stick.")
    if cy is not None:
        r_in, r_out, r_hc, lab = cy.m.r_in, cy.m.r_out, cy.hm.r_in, 'example design'
    elif ctx.get('top'):
        t = ctx['top']
        r_in, r_out, r_hc, lab = t['r_in'], t['r_out'], t['heater_cavity_D'] / 2, 'best optimizer design'
    else:
        r_in, r_out, r_hc, lab = 0.943, 1.512, 0.345, 'illustrative dimensions'
    fig, p_, webs = _fig_plan(r_in, r_out, r_hc, lab)
    doc.fig(fig, f"Checkerboard hot zone in plan, bulk ({lab}: r_in {r_in:.3f} m, r_out {r_out:.3f} m, r_hc {r_hc:.3f} m). "
                 "Square stick cavities (blue sticks) and square heater cavities (red heaters) alternate on pitch p "
                 "and are turned together. The dashed circle is the stick cell's analysis annulus in the 1-D cell "
                 "model (area pi r_out^2). It overlaps its neighbors: it is an equal-area model, not a real "
                 "boundary.", width=5.6,
            name='Figure 5.1')
    doc.p("The 1-D cell models use round cavities with the same perimeters as the squares. That keeps the wall "
          "areas right, and the wall areas set the radiation. The round cavities' areas are 27 % larger than the "
          "squares'. The spacing above uses the true square areas together with the 1-D cell's graphite, so the "
          "plant's graphite equals what the stick cells store. (Runs before 2026-12-01 used pi r_out^2 per stick "
          "and costed ~10 % more graphite than they stored.) The 2-D plan-view check (thermal/plan2d.py) models "
          "the square cavities directly.")
    doc.p("Hairpin heater option (optimizer input heater.type 'hairpin', Nate 2026-12-24; section 4.8). The hairpin "
          "has two round graphite legs joined at the bottom by a CFC bus bar, so its cavity is a rectangle around the "
          "two legs instead of a square. The rectangle has the same gap g on every side: its long side is "
          "a = pitch + D + 2 g and its short side b = D + 2 g (D: leg outer diameter). The 1-D heater cell keeps the "
          "perimeter-equivalent radius, a + b = pi r_hc. The supply is center-tapped to the grounded block, so each "
          "leg is at most V / 2 from the cavity wall and the wall gap is set by V / 2, while the two legs are the "
          "full V apart at the top and their clearance is set by V. The leads hang straight above the legs, so the "
          "leg pitch is the wider of the leg and the lead's hot end plus that clearance. Because a rectangle is not "
          "symmetric, the walls between cavities depend on how it is turned: layout.webs_rect tries the stick "
          "cavity turns (0 and 45 deg) together with eight heater-rectangle turns relative to them (0, 30, 45, 60, "
          "90, 120, 135, 150 deg) and keeps the pair whose thinnest wall is thickest. The run logs both turns "
          "(cavity_rot, heater_cavity_rot). In the 1-D heater cell the two legs become one cylinder of radius "
          "D (1 - F_ll), their radiating area less the share they exchange with each other (F_ll: the view factor "
          "between two long parallel cylinders). The plan and profile figures, the 2-D checks and the reports draw "
          "the rectangle and the two legs. For a particulate storage bed (petcoke) the wall plate is sized with "
          "the rectangle's long side, as if it were a square of that side (conservative); the carbon block is not "
          "affected.")
    doc.review("Perimeter graphite and heaters. The graphite outside the stick cells (around the perimeter heaters, "
               "and the half-spacing ring at the edge) is costed and counted in the loads, but treated as held hot: "
               "it doesn't swing in temperature. The heater cell represents the average heater (N_ps / N_h of a "
               "stick cell's graphite). Perimeter heaters charge less graphite, so in practice they would run at "
               "lower power than interior ones. The analysis cells stay annular (ring-shaped) for every pattern. "
               "[confidence medium; matters most for small plants and hex6]")

    # ---------------- 5.2
    doc.h2('5.2 Tank geometry')
    doc.p("The tank is the hot zone plus the insulation, clearances and headroom stacked around it:")
    doc.eq(r'D_{tank} = D_{hot} + 2 t_{side} + 2 c_{shell},\qquad H_{tank} = L_{bot} + H + t_{top} + H_{wd} + H_{deck}')
    doc.eq(r'H_{wd} = L_{ps} + t_{top}\;\;(\mathrm{default}),\qquad r_i = D_{hot}/2,\quad r_o = r_i + t_{side},\qquad '
           r'p_{bear} = g\left(\frac{m_g}{A_{hot}} + \rho_{thx} t_{top}\right)',
           where='t_side, t_top: side and roof Thermax thickness; c_shell: gap from the side Thermax to the shell; '
                 'L_bot: bottom-stack height (columns and bottom Thermax); H: block height; H_wd: headspace for '
                 'pulling a stick out (default: stick length L_ps plus t_top); H_deck: deck structure; r_i, r_o: '
                 'inner and outer radius of the side Thermax; A_hot: hot-zone plan area; rho_thx: Thermax density; '
                 'lengths in m.')
    doc.p("p_bear is the load per m2 on the column grid: the storage carbon block plus the roof Thermax resting on it. "
          "Sticks, liners and heaters hang from the deck, so they don't load the columns. The shade vanes (~1 % of "
          "the block mass) are neglected. We assume the bottom Thermax carries no load. The model warns if H_tank "
          "is outside 10-30 m or D_tank outside 15-80 m (the usual API 650 range), or if p_bear > 225 kPa (a "
          "bearing pressure used before under hot tanks at concentrating solar power (CSP) plants). The optimizer "
          f"limits are D_tank <= {ctx['opt']['limits']['D_tank_max']:g} m and H_tank <= "
          f"{ctx['opt']['limits']['H_tank_max']:g} m.")
    doc.review("The default withdrawal headspace H_wd = L_ps + t_top (marked 'assumption' in the input file) counts t_top "
               "a second time: the roof Thermax is already in H_tank. It also has no allowance for hoist or crane "
               "clearance, or for liner and shade hardware above the stick. It feeds the H_tank <= 30 m constraint "
               "and the shell cost. [confidence medium] (tank.py:369)")

    # ---------------- 5.3
    doc.h2('5.3 Insulation and heat-loss paths')
    doc.p("Every loss path is modeled as steady 1-D conduction through insulation whose conductivity k changes "
          "with temperature. We handle that exactly with the Kirchhoff transform: instead of using an average k, "
          "we integrate k over temperature (Phi below), and the heat flux through a flat layer is then Phi "
          "divided by its thickness. The hot faces are at given temperatures, with no contact resistance or gap "
          "between the graphite and the insulation. For Thermax, k = k_0 exp(B T[C]) (section 7), so:")
    doc.eq(r'\Phi(T_c, T_h) = \int_{T_c}^{T_h} k_{thx}(T)\,dT = \frac{k_0}{B}\left(e^{B T_h} - e^{B T_c}\right)')
    fig = _fig_section()
    doc.fig(fig, "Schematic half section of the tank (not to scale) with the heat-flow paths. Red: insulation "
                 "losses; blue: floor-cooling air. The slab, cellular glass and mat below the floor channels are "
                 "costed, but no heat flow through them is modeled.", width=6.6, name='Figure 5.2')
    doc.fig(_fig_network(), "Heat-flow network. Each box is a 1-D element, solved in closed form or by a "
                            "one-variable root solve. The floor block is iterated on the floor temperature until "
                            "it stops changing (a fixed-point iteration).", width=6.6,
            name='Figure 5.3')
    doc.h3('Side wall (side_wall)')
    doc.p("The side is a cylindrical Thermax wall from r_i to r_o, over the block height H only. (The side "
          "insulation next to the bottom stack and the roof is covered by the edge term below.) We neglect the "
          "steel shell's own thermal resistance. The heat conducted through the Thermax must equal the heat the "
          "shell loses to ambient by convection and radiation. A root solve (brentq on [T_amb, T_hot], xtol 1e-6) "
          "finds the shell temperature T_s that balances the two:")
    doc.eq(r'Q_{side} = \frac{2\pi H\,\Phi(T_s, T_{side})}{\ln(r_o/r_i)} = 2\pi r_o H\left[h_{out}(T_s - T_{amb}) + '
           r'\varepsilon\sigma(T_s^4 - T_{amb}^4)\right]',
           where=f"T_side: hot-face temperature on the side; h_out = {sh['h_out']:g} W/m2K, a fixed convection "
                 f"coefficient (no wind model); eps = {sh['emissivity']:g}, the shell emissivity. The shell "
                 "radiates to T_amb (no sky temperature, no solar gain). Temperatures are in K in the T^4 terms.")
    doc.h3('Edges')
    doc.p("The 1-D side, roof and bottom paths miss the corners where the side wall meets the roof and the bottom "
          "stack. There heat flows out in two directions at once. We add the corner heat with a conduction shape "
          "factor (a tabulated 2-D conduction result):")
    doc.eq(r'Q_{edge} = 2 \times 0.54\,\pi D_{hot}\,\Phi(T_s, T_{side})',
           where='0.54 x edge length is the shape factor S of the edge where two walls meet. It is applied to the '
                 'top and the bottom edge (the factor 2). The edge length is the hot-face circumference, pi D_hot, '
                 'and the temperatures are T_side and the shell temperature T_s.')
    doc.review(f"The edge model uses the shape factor for two walls of equal thickness, but here the walls are "
               f"{c['t_side']:g} / {c['t_top']:g} / {c['L_bot']:g} m (side / top / bottom). Both edges run from "
               f"T_side to T_shell, but the bottom corner actually ends on the cooled floor. The edges are about "
               f"{ref.loss_peak['Q_edge'] / ref.loss_peak['Q_total'] * 100:.0f} % of the reference loss, so the error "
               "is limited, but we haven't checked the edge term against FEA. [confidence medium-low] (tank.py:591)")
    doc.h3('Roof (roof)')
    doc.p("Heat leaves the top through four steps in series: the flat roof Thermax (area A_hot), the argon "
          "headspace above it (natural convection plus radiation between the Thermax top face and the deck), the "
          "steel deck (area A_tank), and then ambient. Two nested root solves balance them. The inner one finds the "
          "Thermax top-face temperature T_c for a given deck temperature T_d. The outer one finds T_d in "
          "(T_amb, T_hot - 1).")
    doc.eq(r'\frac{\Phi(T_c, T_{top})}{t_{top}} = h_{hs}(T_c - T_d) + \varepsilon_{hs}\sigma(T_c^4 - T_d^4),\qquad '
           r'\varepsilon_{hs} = \left[\frac{1}{\varepsilon_{ins}} + \frac{A_{hot}}{A_{tank}}\left(\frac{1}{\varepsilon} '
           r'- 1\right)\right]^{-1}')
    doc.eq(r'Q_{top} = A_{hot}\,\frac{\Phi(T_c, T_{top})}{t_{top}} = A_{tank}\left[h_{out}(T_d - T_{amb}) + '
           r'\varepsilon\sigma(T_d^4 - T_{amb}^4)\right]',
           where=f"h_hs = {sh['h_headspace']:g} W/m2K (argon natural convection); eps_ins = "
                 f"{sh['emis_insulation']:g} (Thermax top face); eps_hs: the effective emissivity for radiation "
                 "between the Thermax top face and the larger deck, treated as two gray surfaces. The headspace "
                 "height doesn't enter, and the upper shell walls around the headspace aren't counted as a loss path.")
    doc.review("Losses through openings in the roof are not modeled: N_ps stick penetrations, N_h heater leads, 8 "
               "shade axles per stick through the roof Thermax, and the stick-hole doors during charge and hold. "
               "With hundreds of sticks these could be comparable to the 1-D roof loss. [confidence medium; effect "
               "unknown, possibly tens of % of Q_top] (tank.py:406-423)")
    doc.h3('Bottom stack')
    doc.p("Under the hot zone, heat flows down through the bottom stack: the support columns (section 5.4) and the "
          "bottom Thermax around them. We treat them as two parallel 1-D paths over the height L_bot, with no heat "
          "passing sideways between them. One factor, f_3D, corrects the column heat for 3-D effects (calibrated "
          "in section 5.4). The cold face is the average floor-plate temperature T_f from the floor model "
          "(section 5.5).")
    doc.eq(r'Q_{bot} = N_{col} f_{3D} Q_{1D}(T_{bot}, T_f) + (A_{hot} - N_{col}\bar A_{col})\,'
           r'\frac{\Phi(T_f, T_{bot})}{L_{bot}},\qquad \bar A_{col} = \frac{V_g + V_{ox}}{L_{bot}}',
           where='N_col: number of columns; Q_1D: 1-D heat through one column; T_bot: hot-face temperature at the '
                 'bottom of the block; A_col bar: a column\'s average cross-section, from the volumes of its '
                 'graphite and oxide parts, V_g and V_ox.')
    doc.p("Base RGF sheet (Nate, 2026-12-26). A sheet of rigid graphite felt, base_rgf.thickness (2 in = 50.8 mm), "
          "lies under the whole storage zone: between the block and the column tops, and between the block and the "
          "bottom Thermax. It sits on top of L_bot, so the tank is that much taller. The heat of each path crosses "
          "the sheet first, in series:")
    doc.bl([
        "Column path: the sheet over the column head, then the column. The sheet area that feeds one column is the "
        "head section widened by 45 deg spreading to the sheet's mid-thickness (a round head of diameter D: "
        "pi (D + t_rgf)^2 / 4), at most the area per column. The block above and the head below are graphite, so "
        "both faces are close to isothermal. The same heat crosses the sheet, the graphite and the oxide; one root "
        "find on that heat gives the column-top and joint temperatures (column_heat_rgf).",
        "Thermax path: the sheet and the Thermax in series over the Thermax area; one root find on the interface "
        "temperature (thermax_heat).",
        "RGF conductivity: properties.ins_tcx (carbon insulation in argon, about 0.94 W/mK at 2000 C), the same "
        "curve as the shade vanes.",
        "The columns are still sized at the block temperature (conservative). Under the sheet their tops run "
        "several hundred kelvin cooler, so their creep margin is larger than the design assumes.",
        "Load: the sheet's weight adds to the column load. The column heads bear on the sheet at F / A_top. "
        "That stress is checked against base_rgf.sigma_allow (a placeholder of 1 MPa, typical of RGF board) and "
        "warned when above. The fix (a graphite bearing cap on each head, or a stronger sheet) is not modeled.",
        "Cost: the sheet volume A_hot t_rgf at costs.base_rgf_per_m3 (placeholder, the shade vanes' RGF price), in "
        "the insulation group.",
    ])
    doc.eq(r'Q_{1D} = \frac{A_r\,\Psi_{RGF}(T_c, T_{bot})}{t_{rgf}} = \frac{\Psi_g(T_j, T_c)}{S_g} '
           r'= \frac{\Psi_{ox}(T_f, T_j)}{S_{ox}},\qquad '
           r'q_{thx} = \frac{\Psi_{RGF}(T_i, T_{bot})}{t_{rgf}} = \frac{\Phi(T_f, T_i)}{L_{bot}}',
           where='A_r: sheet area over one column head; Psi_RGF: Kirchhoff integral of the RGF conductivity; '
                 'T_c: column-top temperature; T_j: graphite / oxide joint temperature; T_i: sheet / Thermax '
                 'interface temperature; q_thx: Thermax heat flux.')
    doc.review("The 45 deg spreading area over each column head is an estimate; a 2-D or FEA check of the sheet "
               "over a head would pin it. RGF conducts better in-plane than through its thickness, which spreads "
               "the heat further (more column heat). [confidence medium; effect: the column heat under the sheet "
               "within about +/-10%]")
    doc.review("The column heads bear on the RGF sheet at the head stress F / A_top, about 2-3 MPa for creep-sized "
               "heads, above the crush strength of typical RGF board (~1 MPa at room temperature; no data at 2000 C "
               "for 30 years). The design needs a bearing cap or a load path through the sheet. [confidence high "
               "that this needs a design answer]")
    doc.h3('Loss evaluations kept on the result')
    doc.p("losses(T_side, T_top, T_bot, ..., T_air) adds up the four paths for given hot-face temperatures. T_air "
          "sets only the floor-air inlet (default T_amb); the shell and deck always see T_amb. tank_system keeps "
          "four loss evaluations:")
    doc.bl([
        "design: hot face uniformly at T_max, floor air at T_air_design (the hot design day). floor_design is the "
        "matching floor solution, and the optimizer's floor-temperature constraint uses it.",
        "loss_peak: uniform T_max, annual-mean air. The optimizer takes the floor fan power from it.",
        "loss_fn(T_hot, T_top=None, T_bot=None): total loss for a uniform (or split) hot face with annual-mean air. "
        "The optimizer uses it for the hold, evaluated at T_max for the whole hold. That is an upper bound, "
        "because the block is never hotter than T_max.",
        "loss_cycle: each path averaged over time through the discharge, with T_side = T_avg(t), T_top = top-ring "
        "mean and T_bot = bottom-ring mean. It uses up to 60 evenly spaced history points and the trapezoid rule. "
        "The time integrals over the discharge, E_loss (all paths) and E_side (side + edges), are kept for the "
        "stick correction below.",
    ])
    doc.fig(_fig_losses(ref, c), "Loss by path against a uniform hot-face temperature, reference plant (v3 point, "
                                 "input-file insulation), annual-mean air.", width=6.0, name='Figure 5.4')
    doc.review(f"'Design day' changes only the floor-air inlet temperature ({c['T_air_design']:g} C). The shell, deck "
               f"and roof still see T_amb = {c['T_amb']:g} C, with no solar gain or sky temperature, so the design "
               "shell and deck temperatures are optimistic (too low). The loss itself is hardly affected, because the "
               "insulation sets it. [confidence medium] (tank.py:589, 769)")
    from .properties import THERMAX_K0, THERMAX_B
    doc.review(f"Thermax conductivity is one exponential fit, k = {THERMAX_K0:g} exp({THERMAX_B:g} T[C]), used from "
               f"ambient to 2500 C. The code calls it 'measured', but the source and the gas filling the insulation's "
               f"pores aren't recorded. The side, roof and "
               f"bottom-Thermax paths "
               f"({(ref.loss_peak['Q_side'] + ref.loss_peak['Q_top'] + ref.loss_peak['Q_bot_thx']) / ref.loss_peak['Q_total'] * 100:.0f} % "
               "of the reference loss) scale directly with it. [confidence medium] (properties.py:427-440)")
    doc.h3('Side and edge loss correction of the stick (stick_correction)')
    doc.p("Roof and floor losses act on every cell. With block_axial_losses on, they are already a heat sink inside "
          "the cell runs (section 5.7). Side and edge losses reach only the cells at the perimeter, which the cell "
          "model doesn't represent. So after the run we spread them evenly over all sticks, and convert the lost "
          "heat to lost electricity at the stick's average conversion ratio eta_block (section 5.1):")
    doc.eq(r'e_{loss} = \frac{1}{N_{ps}}\int_0^{t_{dis}}(Q_{side} + Q_{edge})\,dt,\qquad \Delta E_e = '
           r'\eta_{block}\,e_{loss},\qquad f_{pen} = \Delta E_e / E_{stick,e}',
           where='e_loss: side + edge heat lost per stick over the discharge (t_dis: discharge time); Delta E_e: '
                 'the electricity that heat would have made; f_pen (penalty_frac): the fraction of the stick\'s '
                 'electrical energy lost. If the roof and floor weren\'t in the run (E_sink = 0), e_loss uses all '
                 'paths instead. Net stick power: P_stick,net = (E_stick,e - Delta E_e) / t_dis.')
    doc.review("The side and edge penalty is spread evenly over all sticks. In reality the perimeter cells lose this "
               "heat, cool to the shade-open T_min sooner, and change the plant's discharge profile. Converting with "
               "a constant eta_block is a first-order estimate. The optimizer also applies the pass-1 penalty to the "
               "pass-2 plant (larger N, so a slightly smaller true penalty), which is mildly conservative. "
               "[confidence medium-low; effect ~ penalty_frac, typically a few %] (tank.py:813-825; optimize._plant)")
    doc.review("loss_cycle and the tank report's annual economics cover the discharge only, and annualize it as if "
               "the discharge loss ran all year (a warning says so). The optimizer does its own charge and hold "
               "accounting, so this affects the report only. [confidence high; report only] (tank.py:784-794, 810-812, 843)")

    # ---------------- 5.4
    doc.h2('5.4 Support columns')
    doc.p("The columns stand on a square grid. Each is a graphite member at the hot top, standing on an oxide "
          "(ceramic) post at the cooler bottom, with a steel bearing plate on the floor. The cross-section has a "
          "constant thickness t_c, or is round where it would be narrower than t_c. Its width follows the creep allowable at the local temperature: the column is "
          "only as wide as creep requires at each height, which keeps its cross-section, and so the heat it "
          "conducts to the floor, small. The oxide post is never narrower than the graphite standing on it: its "
          "section is the larger of the oxide's stress area and the graphite section at the joint temperature T1. "
          "Where the post is wider than the graphite above it, the graphite flares out to meet it (below). The columns are sized for the peak hot-face temperature T_max with the "
          "design-day floor.")
    doc.p("Creep is slow, permanent deformation under a constant load at high temperature. The allowable stress "
          "for creep falls steeply as temperature rises, following an Arrhenius law (exponential in 1/T):")
    doc.eq(r'\sigma_{allow}(T) = \min\left\{\sigma_{ref}\exp\left[\frac{Q}{nR}\left(\frac{1}{T} - \frac{1}{T_{ref}}'
           r'\right)\right],\;\sigma_{cap}\right\}',
           where=f"sigma_ref = {col['sigma_ref'] / 1e6:g} MPa at T_ref = {col['T_ref']:g} C, the stress that gives "
                 f"1 % strain in 30 years (no further safety factor); Q = {col['Q_kcal']:g} kcal/mol, the creep "
                 f"activation energy; n = {col['n']:g}, the creep stress exponent; R: gas constant; so Q/(nR) = "
                 f"{col['Q_kcal'] * tk.KCAL / (col['n'] * tk.R_GAS):.0f} K. The allowable is capped at "
                 f"{col['sigma_cap'] / 1e6:g} MPa. T in K.")
    blk = (f"{col['block_length']:g} x {col['block_width']:g} m" if col.get('block_length') and col.get('block_width')
           else None)
    doc.p("Area per column (Nate 2026-12-23). The storage block is built of discrete bricks, and each brick must "
          "rest on its own supports: two columns per brick, so one column carries at most half a brick's footprint. "
          "The area per column is the smaller of that and the capacity area, where the widest allowed section, "
          "w_max at the hot face, carries exactly its creep allowable at T_max "
          + (f"(bricks {blk} in the input file, a placeholder size):" if blk else "(no brick size in the input file, "
             "so the capacity area applies):"))
    doc.eq(r'A_{col} = \min\left(\frac{\sigma_{allow}(T_{max})\,w_{max} t_c}{p_{bear}},\ \frac{L_b W_b}{2}\right),'
           r'\qquad p_{col} = \sqrt{A_{col}},\qquad N_{col} = A_{hot}/A_{col},\qquad F = p_{bear}\,A_{col}',
           where='A_col: load-bearing area per column [m2]; L_b, W_b: brick length and width (columns.block_length, '
                 'block_width); p_col: equivalent square-grid pitch [m]; p_bear: load per m2 on the grid (section '
                 '5.2); N_col: number of columns (not rounded); F: load per column [N]. Setting columns.pitch '
                 'overrides A_col = p_col^2.')
    doc.p("Every section is then just large enough for its load, so the column conducts as little heat as it can. "
          "Where the brick limit applies, the hot-face section is F / sigma_allow(T_max), smaller than w_max. "
          "A section narrower than the thickness t_c is round, with the same area (columns.round_below_thickness). "
          "The smallest graphite section, at the neck, is set by Euler buckling: the neck's critical load over the "
          "whole column height must be buckling_sf times the column load. Taking the neck's stiffness over the "
          "whole height is conservative, because the graded section above the neck is wider and stiffer.")
    doc.eq(r'A_g(T) = \max\left(F/\sigma_{allow}(T),\; A_{min}\right),\qquad '
           r'\frac{\pi^2 E\,I(A_{min})}{(K L_{bot})^2} = s_b F,\qquad A_{ox} = \max\left(F/\sigma_{ox},\; A_g(T_1)\right)',
           where="A_g(T): graphite cross-section at temperature T; A_min: the buckling section (or w_min's section if "
                 "that is larger and set); I(A): weakest-axis second moment of area, A^2 / (4 pi) for a round section "
                 f"and A t_c^2 / 12 for a rectangle at least t_c wide; E = {col.get('E_graphite', 10e9) / 1e9:g} GPa "
                 f"(columns.E_graphite); K = {col.get('buckling_K', 1.0):g} (buckling_K, 1 = pinned ends); s_b = "
                 f"{col.get('buckling_sf', 3.0):g} (buckling_sf); A_ox: oxide post section, the larger of the "
                 "section at the oxide allowable sigma_ox (the same at every temperature up to T1) and the graphite "
                 "section at T1, so the column base never overhangs the post (Nate 2026-12-31; before, a "
                 "buckling-sized neck stood on a post about half its section). Before 2026-12-23 the column was a rectangle "
                 "t_c thick at every size, with a fixed 135 mm minimum width (w_min) and no buckling check.")
    doc.p("The bearing plate under each column is columns.plate_area, but never more than the area per column. Many "
          "small columns therefore have small plates, which concentrates the column heat at the floor (the column "
          "hot spot, section 5.5).")
    doc.p(f"The oxide post is {cd_ox_name(col)}. Its allowable sigma_ox = {col['sigma_ox'] / 1e6:g} MPa is an "
          "estimate for 30 years at up to T1, not yet backed by creep data. Dense alumina conducts several times "
          "better than a high-alumina refractory (about 32 against 5.5 W/m-K at 100 C, 6.2 against 3.5 at 1200 C), "
          "so the post's insulating value comes mostly from being small: at 3 MPa a dense-alumina post would be "
          "about three times wider and the bottom loss about a quarter higher.")
    doc.p("The column's shape along its height then follows from 1-D heat conduction: the same heat Q flows "
          "through every cross-section. Fourier's law for a varying section, Q dz/A = -k dT, is exact, so each "
          "segment can be described by its shape integral S = int dz/A (length over area, for a uniform section):")
    doc.eq(r'Q_{1D} = \frac{\Psi_g(T_j, T_h)}{S_g} = \frac{\Psi_{ox}(T_f, T_j)}{S_{ox}},\qquad '
           r'\Psi(a, b) = \int_a^b k\,dT',
           where='T_h, T_j, T_f: temperatures at the hot top, at the graphite-oxide joint, and at the floor; '
                 'Psi: the Kirchhoff integral of k for graphite (g) or oxide (ox), as Phi in section 5.3.')
    doc.p("By default the joint is placed at temperature T1 (columns.L_graphite = null). The integrals use the "
          "trapezoid rule on 4001 points from T_f to T_h:")
    doc.eq(r'Q_{1D} = \frac{I(T_1) + A_{ox}\Psi_{ox}(T_f, T_1)}{L_{bot}},\quad L_g = \frac{I(T_1)}{Q_{1D}},\quad '
           r'V_g = \frac{J(T_1)}{Q_{1D}},\quad I = \int_{T_1}^{T_h} k A_g\,dT,\quad J = \int_{T_1}^{T_h} k A_g^2\,dT',
           where='L_g, V_g: length and volume of the graphite segment; L_bot: total column height (graphite + '
                 'oxide).')
    fa = col.get('flare_angle')
    doc.p("Flared foot (columns.flare_angle = " + (f"{fa:g} deg" if fa else "null: off") + "). Where the oxide "
          "post is wider than the graphite neck (the graded section's width where it meets the flare), the graphite "
          "widens linearly to the post's width, each side at flare_angle from vertical, so the graphite end bears on "
          "the whole post. The flare has a fixed shape, so it enters as its own shape integral S_f, and the "
          "temperature at its top, the neck temperature T_n, is solved together with the heat (root solve on T_n "
          "between T1 and T_h). Without a flare, T_n = T1 and the equations above apply as written:")
    doc.eq(r'L_f = \frac{w_{ox} - w_n}{2\tan\theta},\quad S_f = \frac{L_f \ln(A_{ox}/A_n)}{A_{ox} - A_n},\quad '
           r'Q_{1D} = \frac{I(T_n) + A_{ox}\Psi_{ox}(T_f, T_1)}{L_{bot} - L_f},\quad Q_{1D} S_f = \Psi_g(T_1, T_n)',
           where='w_n, A_n = A_g(T_n): neck width and area; w_ox = A_ox / t_c: oxide post width; theta: flare angle '
                 'from vertical; L_f, S_f: flare length and shape integral. Then L_g = I(T_n)/Q_1D + L_f and V_g = '
                 'J(T_n)/Q_1D + L_f (A_n + A_ox)/2, with I and J now taken from T_n. These are for a rectangular '
                 'flare. A round flare is a cone: its diameter D grows at 2 tan(theta) per m, so L_f = (D_ox - D_n) / '
                 '(2 tan theta), S_f = 4 (1/D_n - 1/D_ox) / (2 pi tan theta) and V_f = pi (D_ox^3 - D_n^3) / '
                 '(24 tan theta). A round neck under a rectangular post flares round up to the t_c-square area, then '
                 'as a rectangle (flare_geometry).')
    doc.p("Then L_ox = L_bot - L_g, V_ox = A_ox L_ox, S_g = Psi_g(T1, T_h)/Q_1D (graded section and flare together) "
          "and S_ox = L_ox/A_ox, and the geometry is frozen. For any other hot and cold face temperatures (the cycle "
          "history, the sink table), column_heat finds the joint temperature from the equation above with a root "
          "solve (brentq). The design stops with an error if T_max <= T1 or the flare does not fit, and warns if "
          "L_ox <= 0. Graphite k(T) is the Mersen 2020 table; oxide k(T) depends on columns.oxide (both in the "
          "constants table at the start of section 5).")
    figc, pr = _fig_columns(ref, c, T_ref_max)
    doc.fig(figc, f"Left: creep allowable against temperature, with the section stresses. The graphite section shrinks "
                  f"from its hot-face size (F / sigma_allow(T_max)) until it reaches the smallest section A_min "
                  f"(set by {cd_neck_name(ref.cols)}, where sigma_allow = F/A_min). Right: the "
                  f"reference-case column ({ref.cols.N_col:.0f} columns at {ref.cols.pitch:.2f} m, F = "
                  f"{ref.cols.F / 1e3:.0f} kN), with its width drawn to scale and its 1-D temperature profile at the "
                  f"design point.", width=6.6, name='Figure 5.5')
    cal = tk.calibrate_f3d(copy.deepcopy(c))
    doc.p("f_3D calibration (calibrate_f3d). The 1-D bottom-stack model misses 3-D heat flow around the columns, so "
          "we scale the column heat by one factor fitted to a 3-D FEA (finite-element analysis) of the v3 design. "
          "The FEA gave 774 kW through 982 m2 (pitch 1.70 m, L_bot 2.0 m, 2400 C hot face, joint at 1100 C, floor "
          "held at 85 C). f_3D is the value that makes N_col f_3D Q_1D + Q_thx match it (root solve on [0.1, 20]). "
          "Re-run with the current input file: ",
          (f"f_3D = {cal['f_3D']:.3f}", {'bold': True}),
          f" (1-D columns {cal['Q_col_1D'] / 1e3:.0f} kW + Thermax {cal['Q_thx'] / 1e3:.0f} kW = "
          f"{cal['Q_1D'] / 1e3:.0f} kW uncorrected). The input file uses f_3D = {col['f_3D']:g}.")
    doc.review(f"f_3D: the input file uses {col['f_3D']:g} (calibrated; re-run gives {cal['f_3D']:.3f}), the code default "
               f"is {tk.TANK_DEFAULTS['columns']['f_3D']:g}, tests/test_tank.py pins 0.54, and earlier project notes "
               "quote 0.88 for sigma_ref 2.81 MPa. The calibration point uses T1 = 1100 C, a fixed 1.70 m pitch and "
               f"an 85 C floor, but the design uses T1 = {col['T1']:.0f} C, a computed pitch and the model's own floor "
               "temperature. It is one number fitted to one FEA point, so it is only valid near the v3 column "
               "geometry. [confidence medium; the column path is ~2/3 of the bottom loss] (input file tank.columns.f_3D; "
               "tank.py:935-954)")
    doc.review("Creep at every height and Euler buckling of the neck are checked. The buckling check uses an assumed "
               f"modulus ({col.get('E_graphite', 10e9) / 1e9:g} GPa), pinned ends and a margin of "
               f"{col.get('buckling_sf', 3.0):g}, all placeholders; creep buckling over 30 years at temperature "
               "(the modulus falls in effect as the graphite creeps) and lateral support from the Thermax and the tie "
               "grid are not modeled. The brick size is a placeholder, and the bricks' own seating on two columns "
               "(alignment with the column grid, the cavities above) is not checked. f_3D was fitted to the v3 "
               "column (about 250 large columns); hundreds or thousands of small round columns lose heat in a "
               "different 3-D pattern. Not checked: oxide creep, and "
               f"oxide strength against temperature (sigma_ox is a constant {col['sigma_ox'] / 1e6:g} MPa up to T1, "
               f"an estimate for {cd_ox_name(col)} with no creep data behind it); "
               "contact stress at the bearing plate (the flare spreads the graphite load over the oxide post, but "
               "the post's own allowable is the estimate above); lateral and seismic loads; the tie grid (costed "
               "only); and differential thermal expansion of the ~35 m hot zone (graphite grows ~0.3 m in diameter "
               "at 2400 C). Creep is designed for T_max held for 30 years, which is conservative because the "
               "columns are at T_max for only part of each cycle. [confidence medium] (tank.py:449-507)")

    # ---------------- 5.5
    doc.h2('5.5 Floor cooling')
    doc.p("Steel fins hang under the floor plate. Fans blow air once across the full tank diameter, through the "
          "channels between the fins (channel height fin_h + clearance). All the heat coming down the bottom "
          "stack, Q_bot, goes into this air. We don't model any heat going down into the slab, and we ignore "
          "conduction and spreading within the plate (floor.plate_t doesn't enter the heat calculation). Air "
          "properties are fixed at ~60 C.")
    doc.p("The equations are the standard set for forced flow in a finned duct, in this order: the channel "
          "geometry and Reynolds number; the friction factor and convection coefficient; the fin efficiency; then "
          "the airflow, air temperature rise, pressure drop and fan power; and last the floor temperatures.")
    doc.eq(r's = p_f - t_f,\quad H_{ch} = h_f + c,\quad D_h = \frac{4 s H_{ch}}{2(s + H_{ch})},\quad '
           r'Re = \frac{\rho v D_h}{\mu}',
           where='p_f, t_f, h_f: fin pitch, thickness and height; s: gap between fins; c: clearance below the fins; '
                 'H_ch: channel height; D_h: hydraulic diameter of one channel; v: air velocity (v_air).')
    doc.eq(r'f = (0.79\ln Re - 1.64)^{-2},\qquad Nu = \frac{(f/8)(Re - 1000)Pr}{1 + 12.7\sqrt{f/8}\,(Pr^{2/3} - 1)},'
           r'\qquad h = Nu\,k/D_h',
           where='f: Petukhov friction factor; Nu: Gnielinski Nusselt number (valid for 3e3 < Re < 5e6); h: '
                 'convection coefficient on the channel walls.')
    doc.eq(r'\eta_{fin} = \frac{\tanh(m h_f)}{m h_f},\quad m = \sqrt{\frac{2h}{k_s t_f}},\qquad '
           r'h_{eff} = h\,\frac{(p_f - t_f) + 2\eta_{fin} h_f}{p_f}',
           where='eta_fin: fin efficiency (how much of the fin surface works at the plate temperature); k_s: steel '
                 'conductivity. h_eff is per m2 of plate: the bare plate between fins plus both faces of each fin, '
                 'with no heat lost from the fin tip (adiabatic tip).')
    doc.eq(r'\dot V = v\,D_{tank}\,\frac{s H_{ch}}{p_f},\qquad \Delta T_{air} = \frac{Q_{bot}}{\rho \dot V c_p},\qquad '
           r'\Delta p = \left(f\frac{D_{tank}}{D_h} + K\right)\frac{\rho v^2}{2},\qquad P_{fan} = \Delta p\,\dot V/\eta_{fan}',
           where='V_dot: air volume flow [m3/s]; Delta T_air: air temperature rise; K: minor-loss coefficient '
                 '(inlet, outlet, louvers); eta_fan: fan efficiency.')
    doc.eq(r'T_{f,avg} = T_{in} + \frac{\Delta T_{air}}{2} + \frac{q_{bot}}{h_{eff}},\quad T_{f,max} = T_{in} + '
           r'\Delta T_{air} + \frac{q_{bot}}{h_{eff}},\quad T_{f,col} = T_{f,max} + \frac{Q_{col}/A_{plate} - q_{bot}}{h_{eff}}',
           where='T_in: air inlet temperature; q_bot = Q_bot / A_hot: average heat flux into the floor; Q_col: heat '
                 'arriving at one column\'s foot, f_foot Q_1D; A_plate: its bearing-plate area.')
    doc.p("T_f,avg is the average floor temperature, and is the cold face of the bottom stack. T_f,max is at the "
          "outlet end, where the air is hottest, with the average flux. T_f,col is the hot spot under the column at "
          "the outlet end: it puts the heat at one column's foot through its bearing-plate area, with no spreading "
          f"in the plate. That heat is f_foot Q_1D (f_foot = {col['f_foot']:g}), not f_3D Q_1D. A column picks up "
          "heat sideways from the Thermax around it on the way down, so its foot carries more than its top; f_3D "
          "only matches the total bottom heat (section 5.4). V_dot "
          "and P_fan depend only on the geometry and v_air. The fan runs at constant speed all cycle.")
    doc.p("Air speed sizing (floor.v_air_auto, default true since 2026-12-10). The pressure drop goes as v^2 and "
          "the air volume as v, so the fan power goes roughly as v^3, and any speed above what the floor needs is "
          f"wasted. size_floor_air ({_code_ref('tank.py', 'def size_floor_air')}) therefore picks, for each design, the "
          "lowest v_air between floor.v_air_min and floor.v_air_max that keeps max(T_f,max, T_f,col) at or below "
          "the floor design limit on the design day (T_air_design). It bisects on log(v_air) to 0.5% in speed, "
          "re-designing the columns (_design_bottom) at every trial speed, and keeps the feasible side. If even "
          "v_air_max is too hot it is used, and the floor constraint below flags the design; if v_air_min already "
          "meets the limit, v_air_min is used. The sized speed then sets the fan power used everywhere (peak and "
          "cycle losses, the RTE and standing-loss fan terms, the fan capex on V_dot). With v_air_auto false the "
          "input-file v_air is used as a fixed value.")
    doc.p("Iterations. The bottom heat depends on the floor temperature, and the floor temperature depends on the "
          "bottom heat, so bottom_and_floor iterates (a fixed point on T_f). It starts at T_f = T_in + 30 K, then "
          "sets T_f to T_f,avg(Q_bot(T_f)) until T_f changes by less than 1e-3 K (at most 60 iterations, with a "
          "warning if it doesn't converge). _design_bottom wraps this in an outer loop that re-designs the columns "
          f"for the new T_f: it starts at T_air_design + 40 = {c['T_air_design'] + 40:g} C, with tolerance 1e-3 K "
          "and at most 30 passes. The column pitch doesn't change in this loop, because the section that sets it "
          "is at the hot face.")
    T_des = fl_c.get('T_limit_design')
    des_txt = 'not set' if T_des is None else f"{T_des:g} C"
    doc.p(f"Limits: a warning, and an optimizer constraint, if T_f,max or T_f,col is above the floor design limit "
          f"floor_limit(c) = {tk.floor_limit(c):g} C. That limit is floor.T_limit_design if it is set (here "
          f"{des_txt}), otherwise T_limit_annexM = {fl_c['T_limit_annexM']:g} C. T_limit_annexM is the floor "
          "limit in API 650 Annex M, the part of the standard for tanks at elevated temperature. The design limit "
          "sits below it to leave headroom if a cooling fan fails (tank.py:61-63). T_limit_normal = "
          f"{fl_c['T_limit_normal']:g} C, the limit without Annex M, is only reported as a margin.")
    doc.fig(_fig_floor(ref, c, T_ref_max), "Floor temperatures (design-day air, hot face at T_max) and fan power "
                                           "against channel air velocity for the reference plant, with the columns "
                                           "held at their design geometry. Dashed line: the Annex M limit "
                                           "(T_limit_annexM); the design limit is given in the text. Dotted line: "
                                           "the sized (or fixed) v_air.", width=6.0,
            name='Figure 5.6')
    fd_ = ref.floor_design
    Q_foot_now = col['f_foot'] * tk.column_heat(ref.cols, T_ref_max, ref.cols.T_floor_design)[0]
    doc.review(f"The column hot spot uses f_foot = {col['f_foot']:g}, a single ratio from the v3 FEA: there a column "
               "carries ~1.2 kW at its top and ~2.1 kW at its foot, against 1.73 kW from the 1-D model. Like f_3D, "
               "it is one number from one FEA point, so it is only valid near the v3 column geometry. In the "
               f"reference plant the foot heat is {Q_foot_now / 1e3:.2f} kW, and the spot under the outlet-end "
               f"column is {fd_['T_floor_col']:.0f} C, {fd_['T_floor_col'] - fd_['T_floor_max']:.0f} K above the "
               "floor maximum. Ignoring heat spreading in the plate overstates the spot. The model's warning "
               "suggests concentrating fins under the column lines as a fix; that isn't modeled. [confidence "
               "medium] (tank.py:523-528, 560-564; input file tank.columns.f_foot)")
    doc.review("Floor-air simplifications. Air properties are fixed at 60 C for both the 15 C and 40 C inlets (~5-10 % "
               "error in density, which affects dT_air and fan power). D_h treats the fin gap plus the clearance as a "
               "closed duct. Every channel is taken as D_tank long; the chords off the centerline are shorter, so "
               "the pressure drop is conservative. Manifolds and louvers are only in K_minor. There is no conduction "
               "into the slab, and the plate thickness floor.plate_t doesn't enter the heat calculation (it only "
               "adds foundation mass). [confidence medium-low; effect a few K / %] (tank.py:541-565)")
    doc.review("If the outer column/floor loop (_design_bottom, 30 passes) doesn't converge, there is no warning; "
               "only the inner loop's flag is reported. [confidence high; low impact, it converges in a few passes "
               "in practice] (tank.py:749-760)")

    # ---------------- 5.6
    doc.h2('5.6 Foundation')
    fdn, cst = c['foundation'], c['costs']
    m_fl = (fdn['rho_concrete'] * (cst['mat_thickness'] + fdn['slab_t'])
            + fdn['rho_cellular_glass'] * fdn['cellular_glass_t']
            + tk.RHO_STEEL * (max(fl_c['plate_t'] - cst['t_bottom'], 0.0)
                              + fl_c['fin_h'] * fl_c['fin_t'] / fl_c['fin_pitch']))
    doc.p("The foundation pressure is the weight of everything over the tank footprint, divided by the footprint "
          "area. It includes the floor build-up under the tank (mat, slab, cellular glass, the extra floor plate "
          "and the fins) and the equipment hung from the deck:")
    doc.eq(r'p_{found} = g\,\frac{m_g + m_{hung} + m_{thx} + m_{col,g} + m_{ox} + m_{steel} + m_{deck}}{A_{tank}} '
           r'+ g\,m^{\prime\prime}_{floor}',
           where='p_found: average pressure on the soil; m_g: storage carbon block; m_hung = '
                 f"foundation.hung_kg_per_pair ({fdn['hung_kg_per_pair']:g} kg) x (N_ps + N_h) / 2; m_thx: all "
                 "Thermax; m_col,g, m_ox: column graphite and oxide; m_steel = shell + bottom + roof; m_deck: deck "
                 "trusses, at its central value.")
    doc.eq(r'm^{\prime\prime}_{floor} = \rho_c\,(t_{mat} + t_{slab}) + \rho_{cg}\,t_{cg} + \rho_{st}\left['
           r'\max(t_{plate} - t_{bottom}, 0) + h_f t_f / p_f\right]',
           where=f"floor build-up mass per m2 of footprint [kg/m2]: concrete (rho_c = {fdn['rho_concrete']:g} kg/m3) "
                 f"mat t_mat = {cst['mat_thickness']:g} m plus high-temperature slab t_slab = {fdn['slab_t']:g} m; "
                 f"cellular glass t_cg = {fdn['cellular_glass_t']:g} m at {fdn['rho_cellular_glass']:g} kg/m3; the "
                 "floor plate's thickness beyond the tank bottom already counted in m_steel; and the fins (height "
                 f"x thickness / pitch). Here that is {m_fl:,.0f} kg/m2, or {tk.G * m_fl / 1e3:.0f} kPa.")
    doc.p(f"The result is compared with soil_allowable ({c['soil_allowable'] / 1e3:g} kPa): a warning, and a "
          "constraint in the optimizer. We take the load as spread evenly over the footprint. The pressure under "
          "the column grid, p_bear (section 5.2), is checked separately against 225 kPa.")
    doc.review("Still left out of the foundation pressure: the bearing plates and the column tie grid (costed, but "
               "not weighed); the deck's low/high mass range (central value only); and the extra load concentrated "
               "under the shell wall (the ring wall), since the load is spread evenly. The slab and cellular glass "
               "thicknesses and hung_kg_per_pair are placeholders. The reference case has no sticks, so its hung "
               f"mass is zero. Reference: {ref.foundation_pressure / 1e3:.0f} kPa computed. [confidence medium] "
               "(tank.py:796-809)")

    # ---------------- 5.7
    doc.h2('5.7 Per-cell roof and floor loss sink')
    doc.p("Every cell loses heat straight up through the roof and straight down through the bottom stack. So we "
          "apply these two paths inside the cell simulations, as a heat sink (Q_sink_fn) on the top and bottom "
          "block rings of every stick and heater cell. Section 6 describes how the transient solver applies it. "
          "CellLossSink.from_system tabulates the plant's roof and floor heat flux, per m2 of hot-zone plan area, "
          "against a uniform hot-face temperature, with annual-mean air:")
    doc.eq(r'q_{top}(T) = Q_{top}(T)/A_{hot},\qquad q_{bot}(T) = Q_{bot}(T)/A_{hot}\quad '
           r'(T \in [T_{lo} - 150,\; T_{hi} + 100],\;40\ \mathrm{points,\ clamped\ outside})',
           where='T_lo, T_hi: the bottom and top of the cell\'s temperature swing (T_min, T_max). Outside the '
                 'table range the end values are used (clamped).')
    doc.p("The cell's block is split into radial nodes with edges r_0 = r_in ... r_n = r_out. The sink on radial "
          "node j of the top ring (index -1; rings are numbered from the bottom up) and of the bottom ring (index 0) "
          "uses that node's own temperature:")
    doc.eq(r'Q^{top}_j = q_{top}(T_{top,j})\,\pi(r_{j+1}^2 - r_j^2) f_{open},\qquad Q^{bot}_j = q_{bot}(T_{bot,j})\,'
           r'\pi(r_{j+1}^2 - r_j^2) f_{open},\qquad f_{open} = 1/\phi_{fill}',
           where='f_open scales each node\'s area up from graphite area to plan area, so that summed over all '
                 'cells the sink covers the whole hot-zone plan area (next equation).')
    doc.eq(r'\sum_j \pi(r_{j+1}^2 - r_j^2) f_{open} = \frac{\pi(r_{out}^2 - r_{in}^2)}{\phi_{fill}} = '
           r'\frac{A_{hot}}{N_{ps}}',
           where="each cell carries its full share of the plant's roof and floor area, including the cavities and "
                 "the perimeter ring. (The cavity ceilings and floors re-radiate their heat to the graphite, so the "
                 "graphite still loses it.) The heater cell holds N_ps / N_h of a stick cell's graphite, at the same "
                 "height (section 5.1), and the sink uses the same f_open on it. So each heater cell carries "
                 "A_hot/N_h, and the N_h heater cells together also cover the whole plan area. The optimizer's "
                 "charge energy counts the sink of all N_h heater cells (optimize.evaluate_design).")
    doc.p("The cell runs happen before the plant is known, so cell_loss_sink builds a provisional plant: "
          "N_prov = ceil(P_rated t_dur / (0.45 E_stick,th)) sticks, where 0.45 is an assumed heat-to-electricity "
          "ratio; P_stick = P_rated/N_prov; the model's geometry and heater cavity; and columns designed at T_max. "
          "Its sink is tabulated over [T_min, T_max]. The per-area fluxes barely depend on plant size: the "
          "floor-air temperature rise moves q_bot by ~1 %. The final plant's sink is kept as TankResult.cell_sink "
          "for comparison. The sink is used by sizing.run_discharge (if block_axial_losses is true) and always by "
          "optimize._charge and cycle.py. Nothing is counted twice, because the cell model has no block loss of "
          "its own (its outer radius is adiabatic).")
    doc.fig(_fig_sink(ref.cell_sink, T_ref_max, 1900.0), "Roof and floor heat flux per m2 of hot-zone plan area for "
                                                         "the reference plant (CellLossSink table). Shaded: the "
                                                         "reference temperature swing.",
            width=5.6, name='Figure 5.7')
    doc.review("The cell runs use the provisional plant's sink (N from an assumed 0.45 conversion ratio, not the final "
               "N). The docstring estimates the error at ~1 % on q_bot. The final plant's sink is computed but not "
               "fed back into the runs. [confidence high; effect ~1 % of the roof + floor loss] (tank.py:910-929)")

    # ---------------- 5.8
    doc.h2('5.8 Tank cost model')
    doc.p("Each cost line is quantity x rate. Both are [low, central, high] triples, multiplied element by element "
          "(low quantity x low rate, and so on), so the low-high band is wider than if only the rate varied. All "
          "rates are placeholders. The lines fall into four groups: containment (shell, bottom, roof, deck, gas "
          "tightness), insulation (the three Thermax lines), supports (column graphite, oxide, bearing plates, tie "
          "grid), and floor and foundation (floor, slab, cellular glass, mat, fans). The storage carbon block is reported "
          "separately, as a pass-through cost.")
    doc.p(f"Steel parameters: t_shell {c['costs']['t_shell']:g} m (average), t_bottom {c['costs']['t_bottom']:g} m "
          f"+ {c['costs']['bottom_annular_frac'] * 100:.0f} % for the annular ring (the thicker outer ring of the "
          f"tank bottom), roof {c['costs']['roof_kg_m2']:g} kg/m2, mat thickness {c['costs']['mat_thickness']:g} m, "
          f"steel {tk.RHO_STEEL:.0f} kg/m3. The reference case gives the hot zone directly, with no sticks, so its "
          "gas-tightness line only has the fixed part.")
    _cost_table(doc, c, ref, plant)
    doc.p("The optimizer uses only the central values (index [1]): tank.cost['total'][1] and "
          "tank.cost['storage_graphite'][1]. It then multiplies all capex by (1 + soft_cost_frac = "
          f"{ctx['opt']['economics']['soft_cost_frac']:g}).")
    doc.p("The tank report also prices the lost heat, at economics.elec_price = "
          f"{c['economics']['elec_price']:g} $/MWh divided by heater_eff. That number is for the report only. The "
          "optimizer counts lost energy in its own cycle accounting, and only one of its modes puts a price on it "
          "(section 9.1). In the lifetime_cost mode, the energy lost over the plant's life is priced at the "
          f"optimizer's electricity price ({ctx['opt']['economics']['elec_price']:g} $/MWh) as electricity opex. "
          "The main mode, min_capex (lowest capex + O&M opex at a target RTE), and the max_rte mode use no "
          "electricity price. The insulation losses (charge, hold and discharge) are not in the round-trip "
          "efficiency (RTE): they are part of the standing loss (section 9.4), which those modes can cap "
          "(objective.standing_max) and the lifetime_cost mode prices with the rest of the electricity.")
    doc.review("All tank cost rates are placeholders (tank.py:38, input file). Not costed here: penetrations for shade axles "
               "(8 per stick), withdrawal doors or hatches, the stick-handling crane, the argon system, support for "
               "the side insulation, and instrumentation. [confidence high that they are placeholders] "
               "(tank.py:604-659)")

    # ---------------- 5.9
    doc.h2('5.9 Calculation order and worked example')
    doc.p("tank_system(stick, cfg) runs its steps in a fixed order (Figure 5.8). There is no iteration between the "
          "hot zone and the tank; the only loops are the two floor/column loops of section 5.5. The side wall and "
          "roof are solved directly on every call.")
    doc.fig(_fig_order(), "tank_system calculation order (tank.py:763-847).", width=5.6, name='Figure 5.8')
    doc.p("How the optimizer uses it (optimize.evaluate_design):")
    doc.nl([
        "stick_from_run on the clean, shade-open-sized discharge run. Then cavity_webs (square cavities, or a "
        "rectangular heater cavity for the hairpin, turned for the thickest thinnest wall) gives the minimum-wall constraint.",
        "Pass 1: tank_system with the heater cavity from the heater search gives the penalty f_pen (penalty_frac, "
        "section 5.3).",
        "AC energy per stick: E_ac = E_stick,e (1 - f_pen) eta_out, where eta_out is the DC-to-AC inverter "
        "efficiency, and P_stick = E_ac / t_dis. Pass 2: tank_system with this stick. This plant (N, geometry, "
        "columns, floor, costs, loss_fn) is the one used from here on.",
        "Constraints (each is violated if true): energy mismatch < -tol; D_tank or H_tank above its limit; "
        "max(T_f,max, T_f,col) > floor_limit(c) (floor.T_limit_design, else T_limit_annexM; section 5.5); "
        "p_found > soil_allowable.",
        "Energy losses: side + edge at the mid temperature during the charge; loss_fn(T_max) during the hold; "
        "all of them standing loss, not in the RTE (section 9.4). The loss_peak fan power P_fan while charging "
        "and discharging is a parasitic load in the RTE, during the hold part of the standing loss.",
        "Capex: total tank cost plus the storage carbon block, central values.",
    ])
    doc.p("Worked reference case: tank_system_reference with the input file tank block, at the v3 design point (D_hot "
          "35.4 m, H 10 m, 10,490 t graphite, 3.0 GWh_th). For the cycle average the hot face sweeps uniformly from "
          "2400 to 1900 C"
          + ("; the right column is the example design's plant (section 8)." if plant is not None else "."))
    rv = _summary_vals(ref)
    if plant is not None:
        pv = _summary_vals(plant)
        rows = [[a, u, b, pv[i][2]] for i, (a, u, b) in enumerate(rv)]
        doc.table(['quantity', 'unit', 'reference (v3)', 'example design'], rows, widths=[2.6, 1.1, 1.7, 1.7],
                  size=8)
    else:
        doc.table(['quantity', 'unit', 'reference (v3)'], [list(r) for r in rv], widths=[3.0, 1.3, 2.8], size=8)
    if ref.warnings:
        doc.p(('Reference warnings: ', {'bold': True}), '; '.join(ref.warnings))
    if plant is not None and plant.warnings:
        doc.p(('Example design warnings: ', {'bold': True}), '; '.join(plant.warnings))

    return [
        ['tank', 'side-wall shell temperature', 'brentq on [T_amb, T_hot], xtol 1e-6 K', 'tank.side_wall'],
        ['tank', 'roof: Thermax top face / deck', 'nested brentq, xtol 1e-6 K', 'tank.roof'],
        ['tank', 'column design T grid', '4001 points T_f..T_max, trapezoid', 'tank.design_columns'],
        ['tank', 'column joint temperature', 'brentq on [T_f, T_hot], xtol 1e-6 K', 'tank.column_heat'],
        ['tank', 'floor / bottom-stack fixed point', 'start T_in + 30 K, tol 1e-3 K, max 60', 'tank.bottom_and_floor'],
        ['tank', 'column re-design / floor fixed point',
         f"start T_air_design + 40 = {c['T_air_design'] + 40:g} C, tol 1e-3 K, max 30 (unwarned)",
         'tank._design_bottom'],
        ['tank', 'cycle-average losses', '<= 60 evenly spaced history points, trapezoid', 'tank._system'],
        ['tank', 'cell sink table', '40 points on [T_lo - 150, T_hi + 100] C, clamped', 'CellLossSink.from_system'],
        ['tank', 'provisional sink plant', 'eta_e = 0.45 (N from energy)', 'tank.cell_loss_sink'],
        ['tank', 'f_3D calibration', 'brentq on [0.1, 20], xtol 1e-6', 'tank.calibrate_f3d'],
        ['tank', 'floor air properties', 'fixed at ~60 C', 'tank.AIR'],
        ['tank', 'f_3D (in use)', f"{col['f_3D']:g}", 'input file tank.columns.f_3D'],
        ['tank', 'f_foot (in use, floor hot spot)', f"{col['f_foot']:g}", 'input file tank.columns.f_foot'],
        ['tank', 'floor design limit', f"{tk.floor_limit(c):g} C", 'tank.floor_limit'],
    ]


def alternatives(doc, ctx):
    c = _cfg(ctx)
    doc.h2('Tank and plant (section 5)')
    doc.bl([
        "block_axial_losses: false. sizing.run_discharge then runs the stick with no roof or floor sink (E_sink = 0), "
        "and tank_system's stick correction applies all loss paths after the run (e_loss from E_loss instead of "
        "E_side). The optimizer always sets it true, and optimize._charge and cycle.py attach the sink whatever "
        "the flag says.",
        "columns.L_graphite = x (m): fixes the length of the graphite segment (e.g. to match an as-built design). "
        "The joint temperature becomes an output (a root solve on the heat-continuity equation of section 5.4), "
        "and T1 is then the oxide's maximum service temperature, with a warning if the joint is hotter.",
        "columns.pitch = x (m): fixes the column spacing instead of deriving it from w_max and the creep allowable. "
        "The hot-face section is then F/sigma_allow(T_max), which may be wider than w_max with no warning.",
        f"H_wd = x (m): sets the stick-withdrawal headspace directly (default L_ps + t_top; current input file "
        f"{'null' if c['H_wd'] is None else c['H_wd']}).",
        "bottom_and_floor(..., T_floor=x) holds the floor at a fixed temperature (used for calibration, and for "
        "comparison with FEA that has a fixed floor).",
        "losses(..., T_air=x) evaluates any loss state with a different floor-air inlet temperature; the design-day "
        "call uses T_air_design. The shell and roof always use T_amb.",
        "cavity_webs(..., rot=angle): the wall thicknesses with both squares turned by a fixed angle. The optimizer "
        "and cycle use rot=None: 0 or 45 deg, whichever gives the thicker thinnest wall. With hcav_ab=(a, b) "
        "(hairpin) the heater cavity is that rectangle and its turn is searched too (layout.webs_rect).",
        "tank_system_reference(cfg, D_hot, H_block, m_graphite, E_th, T_min, T_max): the plant with the hot zone "
        "given directly; for the cycle average the hot face sweeps linearly and uniformly from T_max to T_min.",
        "calibrate_f3d(...): re-fits f_3D to an FEA bottom heat (default: the v3 point).",
    ])
