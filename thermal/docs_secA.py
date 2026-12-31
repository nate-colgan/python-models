"""Model documentation, part A: inputs (2), geometry and discretization (3), storage block
conduction (4.1), powerstick and cells (4.5), material properties (7) and the matching
alternative options (appendix A).

Numbers are computed live from the input file / code where practical (a geometry-only build of the
example case, property functions evaluated on grids) and file:line references are found by
searching the source, so the text follows the code. Each sec_* function returns rows
[area, setting, value, where] for the numerical-settings summary (section 10).
"""
import inspect
import os
import re

import numpy as np

C2K = 273.15
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = {}
DIM = '777777'


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _src(fname):
    if fname not in _SRC:
        try:
            _SRC[fname] = open(os.path.join(_HERE, fname), encoding='utf-8').read().splitlines()
        except OSError:
            _SRC[fname] = []
    return _SRC[fname]


from .heater import describe as _heater_describe

def ref(fname, pattern, nth=1, span=0):
    """'file.py:N' (or 'file.py:N-M' with span) for the nth source line containing `pattern`."""
    n = 0
    for i, ln in enumerate(_src(fname)):
        if pattern in ln:
            n += 1
            if n == nth:
                return f"{fname}:{i + 1}" + (f"-{i + 1 + span}" if span else '')
    print(f"[docs_secA] reference not found: {fname!r} {pattern!r}")
    return fname


def _f(x, nd=3):
    """Compact number."""
    if x is None:
        return '-'
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    x = float(x)
    if x == 0:
        return '0'
    a = abs(x)
    if a >= 1e5 or a < 1e-3:
        return f"{x:.{nd}g}"
    if a >= 100:
        return f"{x:,.1f}" if a < 1e4 else f"{x:,.0f}"
    return f"{x:.{nd}g}" if a < 1 else f"{x:.{nd + 1}g}"


def _cache(ctx):
    """Geometry-only build of the example case + its heater cell (cached in ctx)."""
    if '_secA' in ctx:
        return ctx['_secA']
    from .build import build_tinless, build_heater
    m = build_tinless(ctx['base_cfg'], geometry_only=True)
    hm = build_heater(m)
    ctx['_secA'] = (m, hm)
    return m, hm


def _plt():
    import sys
    import matplotlib
    if 'ipykernel' not in sys.modules:     # scripts: no GUI needed. Never in a notebook: switching the
        matplotlib.use('Agg', force=False)  # kernel to Agg stops every later inline figure from showing
    import matplotlib.pyplot as plt
    return plt


def _nsub(storage, dt, sub_steps):
    T = storage.block.temp_dist.copy()
    storage.update_temps(T, np.zeros(storage.num_ax_segments), dt, sub_steps, 300.0, False)
    return storage.last_n_sub


def _dt_crit(storage):
    """min C/sum(G) of the explicit update, as in update_temps (start-of-step properties)."""
    from .properties import storage_tcx, storage_cp, storage_rho
    from .components import _vprop
    T = storage.block.temp_dist
    nA, nR = storage.num_ax_segments, storage.num_rad_segments
    ri, ro = storage.block.rad_in, storage.block.rad_out
    dr = (ro - ri) / nR
    dz = storage.axial_dz()
    dzc = 0.5 * (dz[1:] + dz[:-1])
    r_lo = ri + np.arange(nR) * dr
    ring = np.pi * ((r_lo + dr) ** 2 - r_lo ** 2)
    ln_out = np.log((r_lo + 1.5 * dr) / (r_lo + 0.5 * dr))
    ln_in = np.log((r_lo + 0.5 * dr) / (r_lo - 0.5 * dr))
    k = _vprop(storage_tcx, T)
    C = _vprop(storage_cp, T) * _vprop(storage_rho, T) * ring[None, :] * dz[:, None]
    G = np.zeros_like(T)
    G[:, :-1] += k[:, :-1] * 2 * np.pi * dz[:, None] / ln_out[None, :-1]
    G[:, 1:] += k[:, 1:] * 2 * np.pi * dz[:, None] / ln_in[None, 1:]
    if nA > 1:
        G[:-1] += k[:-1] / dzc[:, None] * ring[None, :]
        G[1:] += k[1:] / dzc[:, None] * ring[None, :]
    return float(np.min(C / G))


def _refcount(word):
    """Number of non-docs source files in thermal/ that mention `word`."""
    n = 0
    for fn in os.listdir(_HERE):
        if fn.endswith('.py') and not fn.startswith('docs'):
            if word in open(os.path.join(_HERE, fn), encoding='utf-8').read():
                n += 1
    return n


# ==========================================================================
# 2. Inputs, 3. Geometry, 4.1 Block conduction
# ==========================================================================
def sec_inputs_geometry(doc, ctx):
    from .docs import yaml_table
    from .properties import storage_rho, storage_cp, storage_tcx
    cfg = ctx['base_cfg']
    m, hm = _cache(ctx)
    s, p, sh, h = cfg['storage'], cfg['powerstick'], cfg.get('shade', {}), cfg['heater']
    rows = []

    # ---------------------------------------------------------------- 2
    doc.h1('2. Inputs')
    doc.p("All model inputs come from one input file (a plain-text settings file in YAML format), ",
          (ctx['yaml_path'], {'mono': True}), ". ",
          ("build.load_config", {'mono': True}), f" ({ref('build.py', 'def load_config')}) reads it. It tries the "
          "UTF-8 text encoding first, then cp1252, then latin-1, because the notebook cell that writes the file "
          "uses the computer's default encoding. To run a variant without editing the file, ",
          ("build.build_tinless(cfg, overrides)", {'mono': True}),
          " takes overrides written as dotted keys: for example {'storage.L': 4.0} sets L in the storage group "
          f"({ref('build.py', 'def _apply_overrides')}). They are applied to a copy, so the original settings are "
          f"never changed. The optimizer overwrites some keys for every design it tries "
          f"({ref('optimize.py', 'def design_cfg')}; section 9). Those keys are flagged in the table below. Their "
          "input-file values only matter when the model is run on its own from the notebook.")
    doc.h2('2.1 Input file')
    doc.p("Every individual setting in the input file is listed below with its value and the comment from the file. "
          "Temperatures in the storage, powerstick and heater groups are in K; tank temperatures are in C. "
          "Lengths are in m.")
    yaml_table(doc, ctx['yaml_path'])
    T_min, T_max = float(s['T_min']), float(s['T_min']) + float(s['block_temp_range'])
    doc.p(f"Two temperatures are computed from these when the model is built: the block's top temperature "
          f"T_max = T_min + block_temp_range = {T_max:.0f} K "
          f"({T_max - C2K:.0f} C), and the mean T_avg = {T_min + s['block_temp_range'] / 2:.0f} K "
          f"({ref('build.py', 'T_max = T_min + block_temp_range')}).")

    doc.h2('2.2 Inputs that are ignored, overridden or unused')
    doc.p("Some keys are only for other model options, or are left over from older versions. In the "
          "configuration this document describes (axial radiation, vane shades, graphite liner, liner bottom "
          "enabled, block taller than the stick), they have no effect. The line numbers in the last column are "
          "looked up in the code each time the document is generated.")
    unused = [
        ['powerstick.area_ratio', 'ignored', 'With shades and a liner, the cavity is the smallest that fits the '
         'vanes, and area_ratio (cavity radius / stick radius) is recomputed as r_in / r_ps (section 3.3).',
         ref('build.py', 'area_ratio = r_in / r_ps_eff')],
        ['powerstick.f_bare', 'replaced when the gas director is on', 'gas_curtain.f_bare takes its place, and the '
         'curtain gap gas_curtain.f_gap is taken out of the cell-covered area (section 4.5). Used as given with the '
         'gas director off (the default).', ref('gas_curtain.py', "f_bare, f_gap, eps_gap = float(g['f_bare'])")],
        ['shade.liner_to_shade_perimeter_ratio', 'overridden',
         'Sized the old porous shade. For vanes the size comes from the vane length l: shade_side_len = '
         'l(1+sqrt2), a quarter of the closed-vane octagon perimeter.',
         ref('build.py', "shade_side_len = vane_lay['l']")],
        ['cavity_ends.emissivity', 'unused', 'Only copied into the build result. The floor and ceiling are '
         'reradiating (they re-emit all they absorb, with no net heat flow), so their emissivity has no effect.',
         ref('build.py', "ce_cfg = cfg.get('cavity_ends'")],
        ['cavity_ends.ceiling_gap', 'unused', 'Not read anywhere (the gap is treated as closed). Mentioned in '
         f"{_refcount('ceiling_gap')} source files.", 'viewfactors.py (comment)'],
        ['radiation.vf_method, vf_rays', 'unused here', 'Only for the cavity without shades or with the porous '
         'shade. The vane view factors (the fraction of radiation leaving one surface that reaches another) use '
         'vane_rays.', ref('build.py', "n_rays = int(rad_cfg.get('vf_rays'")],
        ['emissivity_tables[0].range', 'ignored', "The input file reads 'end_time-1' as text. Only the first table is "
         "used, so tables that change with time are not supported.", ref('build.py', "raw_emis = cfg['emissivity_tables']")],
        ['print_outputs_bool', 'unused', 'Read only by the older tin-loop model (simulation.py).', 'simulation.py'],
        ['powerstick.cooling_temp', 'partly used', 'Sets the cell side of the deposition gas-film temperature (section 4.7) and, plus powerstick.bare_temp_rise (25 K), the default bottom-cap temperature. It does not enter the cell efficiency (the 2J_SS cells use '
         'their own 25 C sink; the fit has no cell temperature) or the stick emission (section 4.5).',
         ref('build.py', 'dep_kwargs = dict(T_ps=T_ps')],
        ['heater.charge_hr', 'notebook only', 'Read by the cycle cell of the model notebook. The optimizer has its '
         'own charge_hr (section 9).', 'notebook'],
        ['tank.block_axial_losses', 'discharge only', 'Turns the roof and floor heat losses on or off in the '
         'discharge only. The charge always includes them.', ref('sizing.py', "t_cfg.get('block_axial_losses'")],
    ]
    doc.table(['key', 'status', 'why', 'where'], unused, widths=[1.7, 0.8, 3.3, 1.3], size=8)
    doc.h3('input-file comments that disagree with the code')
    end_h = float(cfg['end_time']) / 3600
    doc.table(['key', 'input-file comment says', 'code does', 'where'], [
        ['end_time', '"(50 hr discharge)"', f"{cfg['end_time']} s = {end_h:.1f} h. The run normally stops "
         "earlier, at the T_min cutoff (when the block's average temperature falls to T_min). The optimizer uses "
         "max(end_time, 4 x duration).", ref('optimize.py', "cfg['end_time'] = max(")],
        ['dt_long', '"used when shade is clamped at f_shade_max"', 'dt_long is used when the shades are fully open '
         '(shade fraction f = f_min) or there are no shades, and after the stick is removed (conduction only). '
         'When the shades are fully closed (f_max) the step is dt_short, or dt_at_shade_limit if given (the '
         'optimizer sets it to dt_long).', ref('tinless.py', 'if t < dt_short_duration:', span=7)],
        ['storage.avg_flux', '"average power density to extract"', 'The heat flux absorbed by the active cells, per '
         'unit of active-cell area. The block is sized for it and the shades hold it as their target. It is not '
         'electric output.', ref('build.py', 'E_req = avg_flux')],
        ['emissivity_tables.range', '"time-varying tables"', 'Ignored (see above).', ref('build.py', "raw_emis = cfg['emissivity_tables']")],
    ], widths=[1.2, 1.7, 3.0, 1.2], size=8)
    doc.review(f"The input-file comments for end_time (says 50 h, is {end_h:.1f} h) and dt_long (the code uses it when "
               "the shades are fully open, not when they are clamped closed) disagree with the code, and several "
               "keys are unused or ignored (table in 2.2). We're confident of this. It doesn't change results, but "
               f"it misleads users ({ref('tinless.py', 'if t < dt_short_duration:')}).")
    doc.h2('2.3 Defaults used when a key is missing')
    doc.p("If a key is missing from the input file, build_tinless (the function that builds the model from the input file) "
          "uses the default below. With the current input file only one default is in effect: storage.volume_factor is "
          "absent, so it is 1.0 unless the sizing loop sets it.")
    dflt = [
        ['liner_material', "'tac'", ref('build.py', "liner_material = cfg.get('liner_material'")],
        ['powerstick.liner_thickness', '0.0 m', ref('build.py', "liner_thickness = p.get('liner_thickness'")],
        ['powerstick.tungsten_foil', 'False', ref('build.py', "p.get('tungsten_foil', False)")],
        ['shade_bool', 'False', ref('build.py', "shade_bool = sh.get('shade_bool'")],
        ['shade.thickness', '0.05 m', ref('build.py', "shade_thickness = sh.get('thickness'")],
        ['shade.surface_emissivity', '0.8', ref('build.py', "shade_eps = sh.get('surface_emissivity'")],
        ['shade.corner_gap', '0.003175 m', ref('build.py', "corner_gap = sh.get('corner_gap'")],
        ['shade.model', "'vanes'", ref('build.py', "shade_model = str(sh.get('model'")],
        ['shade.vane_clearance', '0.005 m', ref('build.py', "vane_clear = float(sh.get('vane_clearance'")],
        ['storage.block_height', 'L', ref('build.py', "H_block = s.get('block_height'")],
        ['storage.volume_factor', '1.0', ref('build.py', 'V_block = E_req / e_dens')],
        ['radiation.axial', 'False', ref('build.py', "axial = bool(rad_cfg.get('axial'")],
        ['radiation.vane_rays', '2^14', ref('build.py', "rad_cfg.get('vane_rays'")],
        ['liner_bottom.enabled', 'False', ref('build.py', "lb_enabled = bool(lb_cfg.get('enabled'")],
        ['liner_bottom.rgf_thickness', '0.025 m (input file 0.05)', ref('build.py', "t_rgf = float(lb_cfg.get('rgf_thickness'")],
        ['liner_bottom.rgf_outer_emissivity', 'shade.surface_emissivity', ref('build.py', "eps_R = lb_cfg.get('rgf_outer_emissivity'")],
        ['bottom_cap.temperature', 'powerstick.cooling_temp + bare_temp_rise', ref('build.py', "T_cap = (cfg.get('bottom_cap'")],
        ['powerstick.bare_temp_rise', '25 K', ref('build.py', "T_bare = T_ps + float(p.get('bare_temp_rise'")],
        ['dt_short_duration', '3600 s', ref('build.py', "dt_short_duration=cfg.get('dt_short_duration'")],
        ['degradation.emis_end (linear model only)', '0.7', ref('build.py', "e_end = float(deg.get('emis_end'")],
        ['degradation.tandem_factor', '1.1 (2J / 3J cells)', ref('build.py', "deg.get('tandem_factor', 1.1)")],
        ['powerstick.tungsten_foil_thickness', '25 um (deposition only)', ref('build.py', "tungsten_foil_thickness")],
        ['heater.max_power', 'max_power_per_m x H (KeyError if both missing)', ref('heater.py', 'def heater_max_power')],
    ]
    doc.table(['key', 'default', 'where'], dflt, widths=[2.4, 2.8, 1.9], size=8)

    # ---------------------------------------------------------------- 3
    lay = m.vane_lay
    me = m.mesh
    st = m.storage
    nR = st.num_rad_segments
    dr = (m.r_out - m.r_in) / nR
    dr_h = (hm.r_out - hm.r_in) / nR
    doc.h1('3. Geometry and discretization')
    doc.p("The model doesn't simulate the whole plant. It simulates two representative cells: a stick cell (one "
          "powerstick and the graphite around it, for the discharge) and a heater cell (one heater and its "
          "graphite, for the charge). build.build_tinless builds the stick cell and build.build_heater the heater "
          "cell. All numbers in this section are for the example case and are computed when the document is "
          "generated. The optimizer's designs change the stick length L, the block height H, the liner and stick "
          "sides, the vane thickness, the flux and the temperatures (section 9). The example design is in "
          "section 8.")
    fig = _build_flowchart()
    doc.fig(fig, 'Steps in building the stick cell (build.build_tinless) and the heater cell (build.build_heater).',
            width=4.8, name='Figure 3.1')

    doc.h2('3.1 The stick cell')
    doc.p("The stick cell is one powerstick and its share of the graphite. It is modeled as axisymmetric: the same "
          f"at every angle around the stick's axis. A square, water-cooled stick of side s_ps = "
          f"{p['side_len'] * 1e3:.0f} mm and length L = {s['L']} m hangs inside a square graphite liner, with their "
          f"tops level. The liner, of side s_l = {p['liner_side_len'] * 1e3:.0f} mm and wall "
          f"{p['liner_thickness'] * 1e3:.1f} mm, is the hot surface the cells see. A ring of eight rotating vanes "
          "made of RGF (rigid graphite felt) surrounds the liner; these are the shades that throttle the heat. All "
          f"of it sits in a square cavity in a carbon block of height H = {m.H_block:g} m. The cell's outer "
          "radius is the symmetry line between it and its neighbors, so no heat crosses it (adiabatic). The region "
          "below the stick (the lower zone) is part of the same cavity: its walls radiate to everything in the "
          "cavity. A liner-bottom plate with an RGF pad closes the liner at its lower end.")
    fig = _plan_figure(m)
    if fig is not None:
        doc.fig(fig, 'Horizontal section of the stick cell (example case) to scale: square cavity, vanes closed '
                     '(solid) and open (dashed), liner, stick, and the equal-perimeter circles the model uses in '
                     'place of the squares (dotted; section 3.2). The outer dashed circle is the adiabatic cell '
                     'boundary r_out.',
                width=4.6, name='Figure 3.2')

    doc.h2('3.2 Equivalent circles')
    doc.p("An axisymmetric model needs circles, not squares. So each square cross-section (stick, liner, cavity, "
          "heater) is replaced by the circle with the same perimeter. That keeps the surface areas, and so the "
          "areas that radiate and absorb, exactly right:")
    doc.eq(r'r = \frac{2s}{\pi}\qquad (2\pi r = 4s)',
           where='s: side of the square (stick, liner, cavity, heater; the vane octagon uses its perimeter / 4).')
    doc.table(['surface', 'square side', 'equivalent radius', 'where'], [
        ['powerstick', f"{p['side_len'] * 1e3:.0f} mm", f"r_ps = {m.r_ps_eff * 1e3:.1f} mm", ref('build.py', 'r_ps_eff = 2 * side_len / np.pi')],
        ['liner', f"{p['liner_side_len'] * 1e3:.0f} mm", f"r_l = {m.r_liner_eff * 1e3:.1f} mm", ref('build.py', 'r_liner_eff = 2 * liner_side_len / np.pi')],
        ['vane octagon (closed)', f"perimeter/4 = {m.shade_side_len * 1e3:.0f} mm",
         f"r_sh = {2 * m.shade_side_len / np.pi * 1e3:.1f} mm", ref('build.py', "shade_side_len = vane_lay['l']")],
        ['cavity', f"S = {np.pi * m.r_in / 2 * 1e3:.0f} mm", f"r_in = {m.r_in * 1e3:.1f} mm", ref('build.py', 'r_in = 2.0 * S_min / np.pi')],
        ['heater element', _heater_describe(hm.element), f"r_h = {hm.r_heater * 1e3:.1f} mm", ref('heater.py', 'def element')],
    ], widths=[1.5, 1.7, 1.8, 2.1], size=8.5)
    doc.p("Cross-section areas are not kept: a circle with the same perimeter as a square has 4/pi = 1.27 times "
          "the square's area. This doesn't affect the graphite mass, because the block volume is set directly "
          "from the energy it must store (section 3.4). It does change the conduction path: in the model, heat "
          "flows out through a round annulus (a thick ring), not from a square bore to the edges of the square or "
          "hexagonal patch of block that each stick gets in the plant layout.")
    doc.review(f"The equal-perimeter circles keep surface areas but not the shape the heat conducts through. The "
               f"{np.pi * m.r_in / 2:.2f} m square cavity becomes a circle of radius r_in = {m.r_in:.3f} m inside a "
               f"{m.r_out - m.r_in:.2f} m thick annulus whose outer edge is adiabatic. The real cell has a square "
               "bore, and its symmetry boundaries are straight lines with corners. We haven't estimated how much "
               "this changes the block temperatures late in the discharge; we think it could matter at the percent "
               "level (medium confidence). A 2-D conduction check of one horizontal section would bound it.")

    doc.h2('3.3 Cavity sizing for the vanes')
    doc.p("With shades (vanes) and a liner, the vanes set the cavity size and powerstick.area_ratio is ignored. "
          "The cavity is the smallest square in which the eight vanes can rotate fully open without touching the "
          f"liner or the cavity wall ({ref('correlations.py', 'def vane_layout_for_liner')}; layout in "
          f"{ref('correlations.py', 'def _vane_boxes')}). There are two kinds of vane:")
    doc.bl(["Face vanes (one facing each flat side of the liner) have length l. Each pivots on the x or y axis, "
            "1.5 l from the center.",
            "Corner vanes (one at each liner corner) have length l sqrt2. Each pivots on a diagonal, l sqrt2 from "
            "the center."])
    doc.p("Closed, the eight vanes form an octagon: a 3l square with each corner cut back by l along both edges. "
          "Fully open (90 deg), a face vane reaches from l to 2l from the center, and a corner vane from "
          "l sqrt2/2 to 3l sqrt2/2 along its diagonal. With a clearance c between parts:")
    doc.eq(r'l = s_l + \sqrt{2}\,c,\qquad S_{min} = 4\,l + 2\,c,\qquad r_{in} = \frac{2\,S_{min}}{\pi},\qquad '
           r'AR = \frac{r_{in}}{r_{ps}}',
           where='l: vane length, set so the open corner vanes clear the liner corners by c; S_min: cavity side, '
                 'set so the open face vanes clear the cavity wall by c; r_in: equal-perimeter cavity radius; AR: '
                 'cavity-to-stick radius ratio (input-file name area_ratio).')
    doc.p(f"For the base case: c = {cfg['shade'].get('vane_clearance', 0.005) * 1e3:.0f} mm, l = {lay['l'] * 1e3:.1f} mm, "
          f"S_min = {2 * lay['A'] * 1e3:.0f} mm, r_in = {m.r_in * 1e3:.1f} mm, so AR = {m.area_ratio:.2f} "
          f"(the input file area_ratio of {p['area_ratio']} is ignored). The vanes are t = {lay['t'] * 1e3:.1f} mm thick. "
          "Closed vanes meet at an angle, so to keep thick neighbors from overlapping, each vane end is shortened "
          "by t tan(pi/8)/2 + gap/2. That leaves a gap of "
          f"{lay['gap'] * 1e3:.3f} mm between the inner corners of neighboring vanes "
          f"({ref('correlations.py', 'shorten = 0.5 * t * np.tan')}). How the vanes affect radiation is in "
          "section 4.3.")
    doc.p(f"build.py checks the cavity against S_min again after laying out the vanes, and would enlarge it if "
          f"it were too small ({ref('build.py', 'if S_cav < S_min - 1e-9:')}). It never is, because the cavity was "
          "set to S_min in the first place. The older checks for the porous shade, in TinlessSimulation.__init__ "
          f"({ref('tinless.py', 'shade geometry infeasible: r_shade=')}), also still run, using r_sh (the "
          "equal-perimeter radius of the closed-vane octagon). They always pass for vanes.")
    rows += [['geometry', 'vane clearance c', f"{cfg['shade'].get('vane_clearance', 0.005) * 1e3:.0f} mm",
              ref('build.py', "vane_clear = float(sh.get('vane_clearance'")],
             ['geometry', 'cavity side', 'S = 4 l + 2c (minimum), l = s_l + sqrt2 c', ref('correlations.py', 'S_min = 4.0 * l + 2.0 * clearance')]]

    doc.h2('3.4 Block volume and radii from the energy requirement')
    doc.p("The block must store the heat the stick absorbs over one design discharge at the target cell flux. "
          "That sets the block volume. The first step is to split the stick surface into its three parts "
          "(section 4.5): bare, active cells and inactive:")
    doc.eq(r'f_{cell} = (1-f_{bare})\,f_{active},\qquad f_{inact} = (1-f_{bare})\,(1-f_{active})',
           where=f"f_bare: fraction of the stick not covered by cells = {p['f_bare']}; f_active: fraction of the "
                 f"covered area that is active cells = {p['f_active']}. So f_cell = "
                 f"{(1 - p['f_bare']) * p['f_active']:.3f} and "
                 f"f_inact = {(1 - p['f_bare']) * (1 - p['f_active']):.3f}")
    doc.p("The target is a flux on the active cells, but the block heats the whole stick, including the bare and "
          "inactive parts. f_Q is the fraction of the heat the stick absorbs that lands on active cells "
          f"({ref('build.py', 'f_Q = sum(')}). In each wavelength band b of the emissivity table, the active cells "
          "take their area-weighted share of the absorbed power. The bands are then averaged, weighted by the heat "
          "q_b each band carries into the stick:")
    doc.eq(r'f_Q = \sum_b w_b\,\frac{f_{cell}\,\varepsilon_{a,b}}{f_{bare}\,\varepsilon_{bare,b} + f_{cell}\,'
           r'\varepsilon_{a,b} + f_{inact}\,\varepsilon_{in,b}},\qquad w_b = q_b \,/\, \sum q_b')
    doc.eq(r'q_b = \int_b \frac{E_{b\lambda}(T_e)}{R_\lambda}\,d\lambda,\qquad R_\lambda = \frac{r_{ps}}{r_{in}}\,'
           r'\frac{1-\varepsilon_e}{\varepsilon_e} + 1 + \frac{1-\bar{\varepsilon}_{ps,b}}{\bar{\varepsilon}_{ps,b}},'
           r'\qquad T_e = T_{min} - 100\,\mathrm{K},\quad \varepsilon_e = \varepsilon_{TaC}(T_e)',
           where="q_b: net radiation into the stick in band b, from the formula for two surfaces facing each other "
                 "(emitter and stick); E_b,lambda: blackbody spectrum; R_lambda: radiation resistance at "
                 "wavelength lambda; eps_a, eps_bare, eps_in: absorptance of the active, bare and inactive parts; "
                 "eps_ps,b: their area average; T_e: an assumed emitter temperature; eps_e: emitter emissivity, the "
                 "TaC (tantalum carbide) total emissivity tac_emis_temp whenever a liner is present. Computed by "
                 f"PowerStick.incident_energy ({ref('components.py', 'def incident_energy')}) on 300 wavelength "
                 "points spaced evenly in log(lambda) over the table range.")
    doc.eq(r'E_{req} = q_{set}\,A_{ps}\,f_{cell}\,\frac{t_{dis}}{f_Q},\qquad A_{ps} = 4\,s_{ps}\,L',
           where='E_req: heat the block must deliver [J]; q_set: target cell flux, storage.avg_flux converted from '
                 'W_t/cm2 to W/m2 (x 1e4); A_ps: stick surface area; t_dis: design discharge time, '
                 'storage.duration_hr x 3600 [s].')
    doc.eq(r'V_{block} = \phi_V\,\frac{E_{req}}{\rho(\bar{T})\,c_p(\bar{T})\,\Delta T},\qquad '
           r'r_{out} = \sqrt{\frac{V_{block}}{\pi H} + r_{in}^2}',
           where='V_block: block volume; phi_V = storage.volume_factor, a correction set by the sizing loop '
                 '(default 1); rho, c_p: density and specific heat at the mean temperature T-bar = T_min + '
                 'Delta T / 2; Delta T: block_temp_range; r_out: outer radius of the annulus that holds V_block.')
    rho_, cp_ = float(storage_rho(T_min + s['block_temp_range'] / 2)), float(storage_cp(T_min + s['block_temp_range'] / 2))
    doc.table(['quantity', 'value', 'where'], [
        ['A_ps (stick area)', f"{m.A_ps:.3f} m2", ref('build.py', 'A_ps = 4 * side_len * L')],
        ['f_Q', f"{m.f_Q:.4f}", ref('build.py', 'f_Q = sum(')],
        ['cell power at target flux', f"{s['avg_flux'] * 1e4 * m.A_ps * (1 - p['f_bare']) * p['f_active'] / 1e3:.1f} kW", ''],
        ['E_req', f"{m.E_req / 3.6e9:.3f} MWh(th)", ref('build.py', 'E_req = avg_flux')],
        ['rho c_p Delta T', f"{rho_:.0f} x {cp_:.0f} x {s['block_temp_range']} = {rho_ * cp_ * s['block_temp_range'] / 1e9:.3f} GJ/m3",
         ref('build.py', 'e_dens = mat.rho(T_avg_)')],
        ['V_block (volume_factor 1)', f"{m.V_block:.3f} m3 ({m.V_block * rho_ / 1e3:.1f} t)", ref('build.py', 'V_block = E_req / e_dens')],
        ['r_in / r_out', f"{m.r_in:.4f} / {m.r_out:.4f} m", ref('build.py', 'r_out = np.sqrt(V_block / (np.pi * H_block)')],
    ], widths=[2.2, 3.0, 1.9], size=8.5)
    doc.p("The graphite annulus runs the full block height H, including the lower zone below the stick. The "
          "volume assumes the whole block cools evenly through Delta T; in the simulation the stick is withdrawn "
          "when the volume-averaged block temperature reaches T_min. E_req leaves out two things: the heat lost "
          "through the roof and floor, and the end of the discharge, when the shades are fully open and the flux "
          "has fallen below target. The sizing loop (sizing.py, section 6) corrects for both by adjusting "
          "volume_factor and T_min.")
    doc.review(f"f_Q feeds straight into E_req and V_block, but it is computed with a different spectral model from "
               f"the one the time-stepping simulation uses ({ref('build.py', 'inc_bins, _, _ = ps_tmp.incident_energy')}). "
               "It uses the older 300-point wavelength grid (tinless.py notes about 2 % error for it), the TaC "
               "emissivity for any liner (here graphite), the view factor from the cavity wall (r_ps / r_in) "
               "instead of from the liner, and an assumed emitter temperature of T_min - 100 K. "
               f"f_Q = {m.f_Q:.3f} is a ratio between bands, so errors common to all bands cancel; our guess is "
               "about 1 % error in V_block (medium confidence, not checked). The error disappears if the sizing "
               "loop always runs, but build_tinless on its own is biased.")
    doc.review("build_tinless alone makes the block too small, because E_req leaves out the roof and floor losses "
               "and the shortfall while the shades are fully open. Reported designs must come from the sizing loop "
               "that adjusts volume_factor and T_min (sizing.py). We're confident this is intended. To check: that "
               "no reported output uses a build that skipped the loop.")
    rows += [['sizing', 'f_Q emitter temperature', 'T_min - 100 K, TaC emissivity', ref('build.py', 'inc_bins, _, _ = ps_tmp.incident_energy')],
             ['sizing', 'f_Q spectral grid', '300 log-spaced points, 0.1-20 um', ref('components.py', 'n_bins = 300')],
             ['sizing', 'volume_factor', '1.0 unless set by sizing loop', ref('build.py', 'V_block = E_req / e_dens')]]

    doc.h2('3.5 Lower zone, liner bottom and RGF pad')
    doc.p(f"Heights z are measured from the cavity floor (z = 0). The stick and liner (length L) hang with their "
          f"tops level with the top of the block, so their lower ends are at "
          f"z_act0 = H - L = {me.z_act0:.3f} m. The liner bottom is a graphite plate of thickness "
          f"t_lb = liner_thickness = {me.t_lb * 1e3:.1f} mm ({ref('build.py', 't_lb = liner_thickness')}). Under it is "
          f"an RGF pad of thickness t_RGF = {me.t_rgf * 1e3:.0f} mm. The pad underside is at")
    doc.eq(r'H_{low} = H - L - t_{lb} - t_{RGF}', where=f"= {me.H_low:.3f} m ({ref('build.py', 'H_low = H_block - L - t_lb - t_rgf')}); "
                                                         "an error is raised if negative.")
    doc.p("The space below H_low is the lower zone. Its surfaces (the block wall, the cavity floor and the "
          "underside of the pad) are in the same radiation enclosure as the active zone beside the stick "
          "(section 4.2): all of them exchange radiation with each other. The plate and pad are treated as cavity "
          "surfaces, not as part of the block's conduction mesh. The pad underside emissivity defaults to the "
          f"vane emissivity ({_f(m.liner_bottom.get('rgf_outer_emissivity') or sh.get('surface_emissivity', 0.8))}), "
          "and the bottom-cap temperature defaults to the stick cooling temperature. The liner-bottom physics is "
          "in section 4.4. If block_height == L there is no lower zone, and the liner-bottom model is switched off "
          f"with a message ({ref('build.py', 'block_height == L: no space below the liner')}). A block taller than "
          f"the stick (block_height > L) needs the axial radiation model, radiation.axial: true "
          f"({ref('build.py', 'needs radiation.axial: true')}).")

    doc.h2('3.6 Axial and radial mesh')
    doc.p(f"The block is divided vertically into n_ax rings (storage.num_ax_segments). n_ax counts the whole "
          f"height H, not just the part beside the stick ({ref('viewfactors.py', 'def axial_mesh')}). The rings "
          "are split between the lower zone and the active zone (beside the stick) in proportion to height, with "
          "a ring boundary exactly at the bottom of the stick, z_act0:")
    doc.eq(r'n_{act} = \min\left(\max\left(\mathrm{round}\left(n_{ax}\,\frac{L}{H}\right),\,1\right),\,n_{ax}-1\right),'
           r'\qquad n_{low} = n_{ax} - n_{act}')
    doc.eq(r'\Delta z_{low} = \frac{z_{act0}}{n_{low}},\qquad \Delta z_{act} = \frac{L}{n_{act}}',
           where='n_low, n_act: rings in the lower and active zones; Delta z: ring height. The ring heights in '
                 'the two zones differ slightly unless the split comes out exact.')
    doc.p(f"Base case: n_ax = {s['num_ax_segments']} gives {me.n_low} lower + {me.n_act} active rings, "
          f"dz_low = {me.z_act0 / max(me.n_low, 1):.3f} m and dz_act = {s['L'] / me.n_act:.3f} m. The powerstick is "
          "split along its length into one step per active ring "
          f"(A_step = 4 s_ps dz_act = {m.powerstick.A_step:.3f} m2). The optimizer instead sets "
          f"n_ax = max(10, round(H / dz)), with dz = {ctx['opt']['fidelity']['dz']} m, for its screening runs "
          "(" + ref('optimize.py', "s['num_ax_segments'] = max(10") + "). If H > L, n_ax must be at least 2 (one "
          "ring in each zone).")
    doc.p(f"Radially, the annulus from r_in to r_out is cut into n_R = {nR} rings of equal thickness "
          f"dr = (r_out - r_in)/n_R = {dr * 1e3:.1f} mm, not equal area ({ref('components.py', 'dr = (r_outer - r_inner) / nR')}). "
          "Each ring's temperature is held at a node at its mid-radius, r_c,j = r_in + (j + 1/2) dr. Ring "
          "volumes are the exact annulus volumes, so the outer rings hold more graphite. Because ring heights can "
          "differ, the list of ring boundary heights is passed in through StorageModule.set_axial_mesh "
          f"({ref('components.py', 'def set_axial_mesh')}). It must have n_ax + 1 entries, in increasing order.")
    fig = _rz_figure(m, hm)
    if fig is not None:
        doc.fig(fig, 'Vertical (r-z) sections with the conduction mesh, stick cell (left) and heater cell (right), '
                     'example case, radial scale exaggerated. Gray lines: ring boundaries; dots: nodes. Blue: '
                     'stick; black: liner, liner-bottom plate; orange: RGF pad; green dashed: vane ring (octagon '
                     'equivalent); red: heater element.', name='Figure 3.3')
    rows += [['block mesh', 'axial rings (total over H)', f"{s['num_ax_segments']} (input file); optimizer max(10, round(H/dz))",
              ref('viewfactors.py', 'def axial_mesh')],
             ['block mesh', 'lower / active split', f"{me.n_low} / {me.n_act}, edge at z = H - L",
              ref('viewfactors.py', 'n_act = min(max(int(round(')],
             ['block mesh', 'radial rings', f"{nR}, uniform in r (dr = {dr * 1e3:.1f} mm stick, {dr_h * 1e3:.1f} mm heater)",
              ref('components.py', 'dr = (r_outer - r_inner) / nR')],
             ['block mesh', 'node position', 'ring mid-radius r_lo + dr/2; ring mid-height', ref('components.py', 'ln_out = np.log')]]

    doc.h2('3.7 Heater cell')
    doc.p(f"The plant has N_h heaters and N_ps sticks. Their ratio depends on the layout (section 5.1). Away from "
          f"the plant's edges, N_h / N_ps is 1 (checkerboard, honeycomb), 2 (hex6) or 0.5 (hex3). Heaters around "
          f"the perimeter add to this, so in small plants N_h / N_ps is well above the interior ratio. The charge "
          f"is modeled in a separate heater cell ({ref('build.py', 'def build_heater')}). It has the same height, "
          "axial ring boundaries and number of radial rings as the stick cell. The heater cavity is square, and the model treats it as the round cavity with the same "
          "perimeter (as for the stick, section 3.2). It "
          "holds N_ps / N_h of a stick cell's graphite (heater.cell_graphite_ratio; 1 if absent), because the "
          "heaters together charge all the sticks' graphite:")
    doc.eq(r'r_h = \frac{2\,s_h}{\pi},\qquad r_{hc} = AR_h\,r_h,\qquad r_{out,h} = '
           r'\sqrt{\frac{V_{block}\,N_{ps}/N_h}{\pi H} + r_{hc}^2},\qquad P_{max} = p^\prime_{max}\,H',
           where="s_h: heater side; r_h: equal-perimeter heater radius; r_hc: heater cavity radius; AR_h = "
                 "heater.area_ratio (cavity diameter / heater diameter); r_out,h: outer radius of the heater cell; "
                 "P_max: heater power cap; p'_max = heater.max_power_per_m (W per m of height), unless "
                 "heater.max_power gives the cap directly (the optimizer sizes it).")
    doc.table(['quantity', 'value', 'where'], [
        ['heater radiating radius r_h', f"{hm.r_heater * 1e3:.1f} mm", ref('heater.py', 'def element')],
        ['cavity radius r_hc', f"{hm.r_in * 1e3:.1f} mm (AR {hm.area_ratio:g})", ref('build.py', 'r_in = ar * r_h')],
        ['outer radius r_out,h', f"{hm.r_out * 1e3:.1f} mm", ref('build.py', 'r_out = float(np.sqrt(V / (np.pi * H)')],
        ['graphite volume', f"{hm.V:.3f} m3 (stick cell x {float(h.get('cell_graphite_ratio') or 1.0):.2f})", ref('build.py', 'V = np.pi * (st.block.rad_out')],
        ['heater power cap', f"{hm.heater.max_power / 1e6:.3f} MW", ref('heater.py', 'def heater_max_power')],
        ['heater max surface T / emissivity', f"{h['max_temperature']} K / {h['emissivity']}", ref('build.py', 'heater = HeatingElement(')],
        ['initial block T', f"uniform T_min = {hm.T_min:.0f} K", ref('build.py', 'initial_temp_distribution=np.full((nA, nR), float(m.T_min))')],
        ['charge stops at', f"volume-average T >= T_max = {hm.T_max:.0f} K", ref('build.py', 'kw = dict(T_block_max')],
        ['time step', f"dt_short = {cfg['dt_short']} s (x dt_scale in the optimizer)", ref('build.py', 'kw = dict(T_block_max')],
    ], widths=[2.6, 2.6, 1.9], size=8.5)
    doc.p("The build stops with an error (ValueError) if the heater doesn't fit in its cavity (r_h >= r_hc). The "
          "heater cell has no liner, stick or vanes. The simulation code still expects a powerstick object, so a "
          "placeholder one with no liner (liner_bool = False) is passed in. How the heater radiates and how its "
          "power and temperature are controlled is in section 4.6.")
    doc.review(f"The charge and the discharge are modeled in two separate cells with adiabatic outer edges, each "
               f"starting at a uniform temperature: T_min for the heater cell "
               f"({ref('build.py', 'initial_temp_distribution=np.full((nA, nR), float(m.T_min))')}) "
               f"and T_max for the stick cell ({ref('build.py', 'initial_temp_distribution=np.full((n_ax_tot')}). In "
               "the real plant, heat from a heater has to conduct across the spacing d between cavities to reach a "
               "stick, and the discharge starts from whatever temperature field the charge left behind. The model "
               "represents neither. Our guess (medium confidence) is that this changes the cycle efficiency by a "
               "few percent and the peak graphite temperature by tens of K.")
    rows += [['initial conditions', 'discharge block T', 'uniform T_max', ref('build.py', 'initial_temp_distribution=np.full((n_ax_tot')],
             ['initial conditions', 'charge block T', 'uniform T_min', ref('build.py', 'initial_temp_distribution=np.full((nA, nR), float(m.T_min))')]]

    doc.h2('3.8 Derived geometry summary')
    cy = ctx.get('cy')
    cols = [('example case', m, hm)]
    if cy is not None and getattr(cy, 'm', None) is not None:
        cols.append(('example design (sec. 8)', cy.m, getattr(cy, 'hm', None)))
    names = ['stick length L', 'block height H', 'rings lower + active', 'r_ps / r_liner', 'vane length l / thickness t',
             'cavity side S / r_in', 'r_out', 'block volume', 'E_req (thermal)', 'f_Q', 'heater r_hc / r_out,h',
             'heater power cap']

    def _col(mm, hh):
        try:
            lv = mm.vane_lay or {}
            out = [f"{mm.L:.2f} m", f"{mm.H_block:.2f} m", f"{mm.mesh.n_low} + {mm.mesh.n_act}",
                   f"{mm.r_ps_eff * 1e3:.1f} / {mm.r_liner_eff * 1e3:.1f} mm",
                   f"{lv.get('l', np.nan) * 1e3:.1f} / {lv.get('t', np.nan) * 1e3:.1f} mm",
                   f"{np.pi * mm.r_in / 2 * 1e3:.0f} / {mm.r_in * 1e3:.1f} mm", f"{mm.r_out * 1e3:.1f} mm",
                   f"{mm.V_block:.2f} m3", f"{mm.E_req / 3.6e9:.2f} MWh", f"{mm.f_Q:.4f}"]
            out += ([f"{hh.r_in * 1e3:.0f} / {hh.r_out * 1e3:.0f} mm", f"{hh.heater.max_power / 1e3:,.0f} kW"]
                    if hh is not None else ['-', '-'])
            return out
        except Exception as e:                      # example object without the expected fields
            return [f'({type(e).__name__})'] * len(names)
    data = [_col(mm, hh) for _, mm, hh in cols]
    doc.table(['quantity'] + [c[0] for c in cols], [[n] + [d[i] for d in data] for i, n in enumerate(names)],
              widths=[2.3] + [4.8 / len(cols)] * len(cols), size=8.5)

    # ---------------------------------------------------------------- 4 / 4.1
    rows += _sec_block(doc, ctx, m, hm)
    return rows


def _sec_block(doc, ctx, m, hm):
    from .properties import storage_rho, storage_cp, storage_tcx
    from .components import StorageModule
    cfg = ctx['base_cfg']
    rows = []
    st = m.storage
    nR, nA = st.num_rad_segments, st.num_ax_segments
    dr = (m.r_out - m.r_in) / nR
    Tm = float(m.T_max)
    k0, cp0, rho0 = float(storage_tcx(Tm)), float(storage_cp(Tm)), float(storage_rho(Tm))
    alpha = k0 / (rho0 * cp0)
    sig = inspect.signature(StorageModule.update_temps).parameters
    safety = sig['safety'].default
    dtc_s, dtc_h = _dt_crit(st), _dt_crit(hm.storage)
    ns = {dt: _nsub(st, dt, cfg['sub_steps']) for dt in (cfg['dt_short'], cfg['dt_medium'], cfg['dt_long'])}
    ns_h = _nsub(hm.storage, cfg['dt_short'], cfg['sub_steps'])

    doc.h1('4. Component physics')
    doc.p("This section covers the physics of each part of the model. 4.1 is conduction in the carbon block, "
          "shared by the stick and heater cells. 4.2-4.4 cover radiation in the cavity, the vanes and the liner; "
          "4.5 the stick and cells; 4.6 the heater; 4.7 carbon deposition. Time stepping and the overall "
          "simulation loop are in section 6.")
    doc.h2('4.1 Storage block and conduction')
    doc.p(f"The block temperatures are stored as T[i, j]: axial ring i (i = 0 at the bottom) and radial ring j "
          f"(j = 0 at the cavity wall). StorageModule.update_temps ({ref('components.py', 'def update_temps')}) moves "
          "them forward one time step and is called once per step. Its inputs are the heat into the inner wall "
          "(from the radiation model in the discharge, or from the heater in the charge) and, optionally, a heat "
          "sink: heat removed from given nodes at a set rate, used for the roof and floor losses.")
    doc.h3('Governing equation')
    doc.eq(r'\rho c_p\,\frac{\partial T}{\partial t} = \frac{1}{r}\,\frac{\partial}{\partial r}\left(k\,r\,'
           r'\frac{\partial T}{\partial r}\right) + \frac{\partial}{\partial z}\left(k\,\frac{\partial T}{\partial z}\right),'
           r'\qquad r_{in} \leq r \leq r_{out},\;\; 0 \leq z \leq H',
           where='heat conduction in a cylinder, the same at every angle (axisymmetric), with no heat generated '
                 'inside the graphite. rho: density, c_p: specific heat, k: thermal conductivity. Each can depend '
                 'on T through the property functions, but all three are constants at present (section 7.1).')
    doc.h3('Finite-volume discretization')
    doc.p("The block is split into rings (finite volumes). Each ring has a rectangular cross-section in r and z "
          "and one temperature, held at its center (the node). Each node has a heat capacity C (J/K: the energy "
          "to raise it by 1 K) and a thermal conductance G (W/K) to each neighbor:")
    doc.eq(r'C_{ij} = \rho(T_{ij})\,c_p(T_{ij})\,\pi\,(r_{hi,j}^2 - r_{lo,j}^2)\,\Delta z_i,\qquad '
           r'r_{lo,j} = r_{in} + j\,\Delta r,\;\; r_{hi,j} = r_{lo,j} + \Delta r',
           where=f"r_lo,j and r_hi,j: inner and outer radii of ring j; Delta z_i: height of ring i "
                 f"({ref('components.py', 'C = _vprop(mat.cp, T)')})")
    doc.eq(r'G^{r}_{i,j\rightarrow j+1} = \frac{2\pi\,k\,\Delta z_i}{\ln(r_{c,j+1}/r_{c,j})},\qquad '
           r'G^{z}_{i\rightarrow i+1,\,j} = \frac{k\,\pi\,(r_{hi,j}^2 - r_{lo,j}^2)}{(\Delta z_i + \Delta z_{i+1})/2}',
           where=f"radial (G^r): the exact steady-state conductance of a cylindrical shell between the two node "
                 f"radii r_c ({ref('components.py', 'hout_r[:, :-1] =')}); axial (G^z): conduction over the distance "
                 f"between the two node centers, which handles rings of different heights "
                 f"({ref('components.py', 'hout_a[:-1] =')}).")
    doc.p("Each node uses its own k(T) for every flux: the flux leaving node j uses k_j, and the same flux "
          "arriving at node j+1 uses k_(j+1). Axially it is the same. The two only agree when both nodes have the "
          "same k. The net heat into a node is:")
    doc.eq(r'N_{ij} = \sum_{nb} G_{ij,nb}\,(T_{nb} - T_{ij}) + Q_{w,i}\,\delta_{j0} - Q_{sink,ij}',
           where='sum over the neighbors nb; Q_w,i: heat into the wall node of ring i (only for j = 0); Q_sink: '
                 'heat removed by the sink.')
    doc.review(f"The conduction scheme doesn't conserve energy when k varies with T. Each node uses its own k for "
               f"both the heat it receives and the heat it sends ({ref('components.py', 'hout_r[:, :-1] =')}, "
               f"{ref('components.py', 'hin_r[:, 1:] =')}), so the heat leaving one node isn't the heat arriving "
               "at its neighbor. This has no effect for the carbon block, because its storage_tcx is a constant. It does "
               "create or destroy energy with a storage medium whose k depends on T (the iso-graphite block and the "
               "petcoke beds), and would with the carbon block's k(T) table switched back on. Fix: use one conductivity per face (the mean "
               "of the two nodes, or k at the face temperature), as _axial_diag already does "
               f"({ref('tinless.py', 'k = np.asarray(st.mat.k(0.5')}). Confidence high.")
    doc.h3('Explicit sub-stepping and stability')
    doc.p("Conduction is stepped forward explicitly (forward Euler: each new temperature is computed from the "
          "old temperatures only). Each time step dt is split into n_sub sub-steps of dt_s = dt / n_sub, and the "
          "properties are evaluated at the start of each sub-step:")
    doc.eq(r'T^{m+1}_{ij} = T^{m}_{ij} + \frac{\Delta t_s}{C_{ij}(T^m)}\;N_{ij}(T^m)',
           where=f"m: sub-step number ({ref('components.py', 'T = T + net * sub_dt / C')})")
    doc.p("An explicit scheme is only stable if the sub-step is short enough. Each new node temperature should "
          "be a weighted average of the old temperatures around it. If the sub-step is longer than the node's "
          "time constant C / sum G, the node overshoots, and the solution can oscillate or blow up. So n_sub "
          "starts from the input-file sub_steps and is raised (never lowered) until every node meets this limit, with a "
          "safety factor. The limit is computed once per call, with start-of-step properties. The wall radiation "
          "is left out of it because it is handled implicitly (below):")
    doc.eq(r'n_{sub} = \max\left(n_{sub,input},\;\left\lceil \frac{\Delta t}{s\,\Delta t_{crit}} \right\rceil\right),'
           r'\qquad \Delta t_{crit} = \min_{ij}\,\frac{C_{ij}}{\sum_{nb} G_{ij,nb}}',
           where=f"s: safety factor = {safety} ({ref('components.py', 'n_sub = max(n_sub')}); dt_crit: the "
                 "shortest node time constant. The count used is stored in last_n_sub.")
    doc.table(['', 'stick cell', 'heater cell'], [
        ['dr / dz', f"{dr * 1e3:.1f} mm / {st.axial_dz().min():.3f} m",
         f"{(hm.r_out - hm.r_in) / nR * 1e3:.1f} mm / {hm.storage.axial_dz().min():.3f} m"],
        ['thermal diffusivity alpha = k / (rho c_p)', f"{alpha:.3g} m2/s", f"{alpha:.3g} m2/s"],
        ['dt_crit', f"{dtc_s:.0f} s", f"{dtc_h:.0f} s"],
        ['n_sub used', ', '.join(f"{ns[d]} at {d} s" for d in ns), f"{ns_h} at {cfg['dt_short']} s"],
        ['radial diffusion time (r_out - r_in)^2 / alpha', f"{(m.r_out - m.r_in) ** 2 / alpha / 3600:.1f} h",
         f"{(hm.r_out - hm.r_in) ** 2 / alpha / 3600:.1f} h"],
        ['axial diffusion time H^2 / alpha', f"{m.H_block ** 2 / alpha / 86400:.0f} days", ''],
    ], widths=[2.6, 2.4, 2.1], size=8.5)
    doc.p("The axial diffusion time in the table (how long heat takes to conduct the height of the block) is far "
          "longer than a discharge. So heat moves up and down the block almost entirely by radiation across the "
          "cavity (section 4.2), not by conduction through the graphite.")
    rows += [['block conduction', 'time integration', 'forward Euler (explicit), properties at sub-step start',
              ref('components.py', 'T = T + net * sub_dt / C')],
             ['block conduction', 'minimum sub-steps', f"{cfg['sub_steps']} (input-file sub_steps)", ref('build.py', "sub_steps=cfg['sub_steps']")],
             ['block conduction', 'stability safety factor', f"{safety}; dt_crit = min C/sum G (stick {dtc_s:.0f} s)",
              ref('components.py', 'dt_crit = float(np.min')],
             ['block conduction', 'sub-steps used (base case)', ', '.join(f"{ns[d]} @ {d} s" for d in ns),
              ref('components.py', 'n_sub = max(n_sub')]]

    doc.h3('Implicit inner-wall radiation (discharge)')
    doc.p("Radiation across the cavity moves heat between block rings very effectively: it acts like a "
          "conductivity of order 1e3 W/m-K. Treated explicitly, it would need very short sub-steps to stay "
          "stable (the problem is 'stiff'). So the wall radiation is treated implicitly instead. The radiation "
          "model is solved once per step, at the start-of-step wall temperatures T_w0. It returns the heat leaving "
          "each block ring, Q_rad (n_ax values), and how that heat changes with the wall temperatures, "
          "D = dQ_in/dT_w (an n_ax x n_ax matrix, from the Newton solve in section 4.2). In each sub-step the wall "
          "column (j = 0) uses this straight-line (linearized) estimate of the wall heat input, evaluated at the "
          "end of the sub-step (implicit), while conduction stays explicit. This mix is called IMEX "
          "(implicit-explicit):")
    doc.eq(r'\left(\frac{C_w}{\Delta t_s}\,I - D\right)\,T_w^{m+1} = \frac{C_w}{\Delta t_s}\,T_w^m + N^{cond}_w + Q_0 '
           r'- D\,T_{w0},\qquad Q_w = Q_0 + D\,(T_w^{m+1} - T_{w0})',
           where=f"Q_0 = -Q_rad: heat into the block at T_w0; D = -dQ_rad/dT_w ({ref('tinless.py', 'dQ_dTw=-_D_eff')}); "
                 "C_w: heat capacity of the wall nodes; N^cond_w: net conduction into them; I: identity matrix. "
                 f"Solved as a linear system ({ref('components.py', 'Tw_new = np.linalg.solve')}). Q_w is then added "
                 "to the wall node's net heat, so the explicit update gives the same T_w^(m+1).")
    doc.p("The radiation solution, the vane angle and the sink are computed once per time step "
          f"(dt = {cfg['dt_short']}-{cfg['dt_long']} s; doubled in the optimizer's screening runs) and then held "
          "fixed, or linearized as above, over the sub-steps. In the charge, the heater's heat input to each ring "
          "is computed once per step from the start-of-step wall temperatures and held fixed (explicit; "
          "section 4.6).")
    rows += [['block conduction', 'wall radiation coupling', 'linearized, backward Euler per sub-step (IMEX); '
              'radiation evaluated once per macro step', ref('components.py', 'Tw_new = np.linalg.solve')]]

    doc.h3('Boundary conditions')
    doc.table(['boundary', 'condition', 'where'], [
        ['inner wall r = r_in', 'Heat input Q_w,i [W] per ring, added to the wall node (i, 0). The radiation and '
         'heater models take the node-center temperature T[i, 0] as the wall surface temperature.',
         ref('components.py', 'hin_r[:, 0] = 0.0 if implicit else Q_rad')],
        ['outer wall r = r_out', 'Adiabatic (the symmetry line between cells). Options: a loss through insulation '
         '(off; see below) or a set heat removal from each outer node.', ref('components.py', 'Q_node[:, -1] = Q_out')],
        ['top z = H and bottom z = 0', 'Adiabatic, except for the sink Q_sink: the heat lost through the roof and '
         'floor insulation, q(T)·A_ring·f_open, taken from every node of the top and bottom rings '
         '(tank.CellLossSink, section 5). q(T): loss per unit plan area; A_ring: the ring\'s plan area; f_open: '
         'hot-zone plan area / graphite plan area, so the graphite also carries the loss above and below the '
         'cavities. Computed at the start of each step.', ref('tank.py', 'def for_storage')],
        ['after stick removal', 'Q_rad = 0 for every ring and no implicit radiation coupling: conduction only.',
         ref('tinless.py', 'Q_rad   = np.zeros(n_ax)')],
    ], widths=[1.4, 4.3, 1.4], size=8.5)
    fac_s = m.r_in * np.log((m.r_in + dr / 2) / m.r_in) / k0
    drh = (hm.r_out - hm.r_in) / nR
    fac_h = hm.r_in * np.log((hm.r_in + drh / 2) / hm.r_in) / k0
    q_hmax = hm.heater.max_power / (2 * np.pi * hm.r_in * hm.H)
    ch_hr = cfg['heater'].get('charge_hr') or 30
    q_h30 = m.E_req / (ch_hr * 3600) / (2 * np.pi * hm.r_in * hm.H)
    doc.p("The wall node's temperature is at its center, half a ring (dr/2) inside the graphite, but the model "
          "uses it as the wall surface temperature. That leaves out the conduction resistance of the half ring "
          "between them. For a roughly steady wall heat flux q_s, the surface differs from the node by about:")
    doc.eq(r'\Delta T_s \approx \frac{q_s\,r_{in}}{k}\,\ln\frac{r_{in} + \Delta r/2}{r_{in}}',
           where=f"q_s: wall heat flux. Stick cell: {fac_s * 1e3:.2f} K per kW/m2; heater cell: "
                 f"{fac_h * 1e3:.2f} K per kW/m2 (k = {k0:g} W/m-K)")
    doc.review(f"Missing half-cell at the inner wall: the radiation and heater models use the node-center "
               f"temperature (dr/2 = {dr / 2 * 1e3:.0f} mm into the graphite in the stick cell, "
               f"{drh / 2 * 1e3:.0f} mm in the heater cell) as the wall surface temperature "
               f"({ref('components.py', 'hin_r[:, 0] = 0.0 if implicit else Q_rad')}; "
               f"{ref('tinless.py', 'T_h, Q_segs = _solve_T_heater(T[:, 0])')}). Estimated difference between "
               f"surface and node: {fac_h * q_hmax:.0f} K in the heater cell at the example-case heater power cap "
               f"({q_hmax / 1e3:.0f} kW/m2) and {fac_h * q_h30:.0f} K at the power of a {ch_hr:g} h charge "
               f"({q_h30 / 1e3:.1f} kW/m2); about {fac_s * 5e3:.0f}-{fac_s * 15e3:.0f} K in the discharge "
               "(5-15 kW/m2). In the charge, heat flows into the graphite, so the real surface is hotter than the "
               "node. As a result, while the heater is at its power limit the model under-predicts the heater "
               "temperature; while it is at its temperature limit the model over-predicts the heat delivered; and "
               "it under-reports the peak graphite surface temperature. Confidence high. The error shrinks in "
               "proportion to dr, so a study varying num_rad_segments would show it. A surface node, or adding the "
               "half-ring resistance, would fix it.")
    doc.p("The outer radius is adiabatic because it is the symmetry line between a stick cell and its neighbors. "
          "Heat lost through the plant's side walls, roof and floor comes from the tank model (sections 5 and "
          "6.8).")
    doc.review(f"After the stick is removed, run_simulation sets Q_rad = 0 for every ring "
               f"({ref('tinless.py', 'Q_rad   = np.zeros(n_ax)')}). That also switches off radiation between rings "
               "across the cavity, which is the main way heat moves up and down the block (axial conduction is far "
               "slower; see the diffusion times above). This only affects the tail of the run after the cutoff, and "
               "the optimizer stops at the cutoff. Medium confidence.")
    doc.h3('Material properties in the conduction')
    doc.p(f"k = storage_tcx(T), c_p = storage_cp(T), rho = storage_rho(T) (section 7.1). At present they are the "
          f"constants {k0:g} W/m-K, {cp0:g} J/kg-K and {rho0:g} kg/m3. They are evaluated for every node through "
          f"_vprop ({ref('components.py', 'def _vprop')}). If a property function returns a single number, _vprop "
          "copies it to every node; if the function only accepts one temperature at a time, _vprop calls it node "
          "by node. With constant rho, mass is conserved exactly. With rho(T) it would not be, because the ring "
          "volumes stay fixed while the density changes.")
    doc.h3('Energy tally, averages and initial conditions')
    doc.eq(r'E_{step} = \sum_{subs}\sum_{ij} N_{ij}\,\Delta t_s,\qquad '
           r'\bar{T} = \frac{\sum_{ij}(r_{hi,j}^2 - r_{lo,j}^2)\,\Delta z_i\,T_{ij}}{\sum_{ij}(r_{hi,j}^2 - r_{lo,j}^2)\,\Delta z_i}',
           where=f"E_step: energy added in one step ({ref('components.py', 'int_energy_tot += float')}); T-bar: "
                 "volume-averaged block temperature, used to decide when to withdraw the stick and when to end the "
                 f"charge ({ref('tinless.py', '_W = np.diff(_r ** 2)')})")
    doc.p("update_temps returns the energy added in the step (including the wall input and the sink) and the "
          "outer-wall loss. It also stores the mean wall input it actually applied in last_Q_wall. Neither the "
          "discharge loop nor the charge loop uses these values. Instead the results record the start-of-step "
          "radiation output Q_rad (discharge) or the heater input (charge), plus the sink. The reported T_inner "
          "and T_outer are height-weighted means of the innermost and outermost node columns (node centers, not "
          f"surfaces). Initial conditions: the discharge starts uniform at T_max = {m.T_max:.0f} K; the charge "
          f"starts uniform at T_min = {m.T_min:.0f} K (section 3.7).")
    doc.review(f"The discharge records Q_rad at the start-of-step wall temperatures "
               f"({ref('tinless.py', 'Q_arr.append(Q_rad.sum())')}). But the heat the block actually loses is the "
               f"linearized implicit flux. Its mean is stored in last_Q_wall "
               f"({ref('components.py', 'self.last_Q_wall =')}) and never read, and the update's own energy total "
               "is discarded too. With 1800-3600 s steps, the time integral of Q_rad can drift away from the "
               "change in the block's stored heat (enthalpy). To do: check that the cycle energy accounting uses "
               "the temperature field, and add an energy balance check (sum of rho c_p V dT versus the integral "
               "of Q_rad + Q_sink). Confidence high that the two differ; we haven't measured by how much.")
    doc.p("components.py has three other conduction routines that are never called: _update_temps_reference (the "
          "original loop version with uniform ring heights, kept to check the faster vectorized one against), "
          "update_temps_matrix (an unfinished implicit version: its axial off-diagonal terms have no matching "
          "diagonal terms) and radial_conduction (it refers to an attribute that doesn't exist).")
    fig = _update_flowchart()
    doc.fig(fig, 'One call of StorageModule.update_temps (one transient time step).', width=4.6, name='Figure 4.1')
    rows += [['block conduction', 'outer-wall h (option, off)', '100 W/m2K', ref('components.py', 'R_conv = 1 / (100 * np.pi')],
             ['block conduction', 'conductance floor in dt_crit', '1e-300', ref('components.py', 'np.maximum(G, 1e-300)')]]
    return rows


# --------------------------------------------------------------------------
# figures for sections 3 / 4.1
# --------------------------------------------------------------------------
def _build_flowchart():
    from .docs_base import flowchart
    d = 1.4
    y = [9.0 - k * d for k in range(7)]
    return flowchart({
        'y': (3.4, y[0], 'input-file dict + dotted overrides\n(load_config, _apply_overrides)', 'io'),
        'c': (3.4, y[1], 'Cavity and vanes around the liner: l = s_l + sqrt2 c,\nS = 4l + 2c, r_in = 2S/pi; '
                         'octagon r_sh; legacy shade checks', 'proc'),
        'e': (3.4, y[2], 'Energy: f_cell, f_Q (incident_energy at T_min - 100 K)\nE_req = q A f_cell t / f_Q', 'proc'),
        'v': (3.4, y[3], 'Block: V = phi_V E_req / (rho c_p dT)\nr_out = sqrt(V / (pi H) + r_in^2)', 'proc'),
        'm': (3.4, y[4], 'Axial mesh: n_low + n_act rings,\nedge at H - L; H_low = H - L - t_lb - t_RGF', 'proc'),
        'k': (3.4, y[5], 'Components: GraphiteBlock (uniform T_max), StorageModule,\nPowerStick, TinlessSimulation, '
                         'VaneHybridRadiation', 'proc'),
        'o': (3.4, y[6], 'Model namespace m: sim, run_kwargs,\nmesh, r_in, r_out, E_req, V_block, ...', 'out'),
        'h': (6.55, y[6], 'build_heater(m):\nsame V, H, mesh;\nr_hc = AR_h r_h;\nuniform T_min', 'proc'),
        'x': (0.65, y[4], 'errors:\nH < L,\nH_low < 0,\nH > L w/o\naxial', 'dec'),
    }, [('y', 'c'), ('c', 'e'), ('e', 'v'), ('v', 'm'), ('m', 'k'), ('k', 'o'), ('o', 'h'), ('m', 'x')],
        size=(7.4, 9.8))


def _update_flowchart():
    from .docs_base import flowchart
    d = 1.4
    y = [9.0 - k * d for k in range(7)]
    return flowchart({
        'i': (3.2, y[0], 'T (nA x nR), Q_w (+ dQ/dT_w), dt, Q_sink', 'io'),
        'n': (3.2, y[1], 'dt_crit = min C / sum G at start-of-step k, rho c_p\nn_sub = max(sub_steps, '
                         'ceil(dt / (0.9 dt_crit)))', 'proc'),
        'l': (3.2, y[2], 'sub-step: k(T), radial + axial fluxes\n(each node with its own k), net N', 'loop'),
        's': (3.2, y[3], 'N -= Q_sink (top / bottom rings)', 'proc'),
        'w': (3.2, y[4], 'wall column: (C/dt_s - D) T_w = C/dt_s T_w + N_w + Q_0 - D T_w0\n'
                         '(discharge) or N_w += Q_w (charge)', 'proc'),
        'u': (3.2, y[5], 'T += N dt_s / C ;  E += sum N dt_s', 'proc'),
        'o': (3.2, y[6], 'T_new, E (discarded by callers), last_Q_wall', 'out'),
        'rp': (6.4, y[3], 'repeat\nn_sub\ntimes', 'loop'),
    }, [('i', 'n'), ('n', 'l'), ('l', 's'), ('s', 'w'), ('w', 'u'), ('u', 'o'),
        ('u', 'rp'), ('rp', 'l')], size=(7.0, 9.8))


def _plan_figure(m):
    try:
        from .correlations import _vane_boxes, _vane_box_corners
    except Exception:
        return None
    plt = _plt()
    from matplotlib.patches import Rectangle, Circle, Polygon
    lay = m.vane_lay
    if not lay:
        return None
    A = lay['A']
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.add_patch(Circle((0, 0), m.r_out, fc='#EDE7DD', ec='#888888', ls='--', lw=1))
    ax.add_patch(Rectangle((-A, -A), 2 * A, 2 * A, fc='white', ec='#444444', lw=1.4))
    sl = m.liner_side_len / 2
    tl = max(m.liner_thickness, 0.003)
    ax.add_patch(Rectangle((-sl, -sl), 2 * sl, 2 * sl, fc='#555555', ec='#222222', lw=1))
    ax.add_patch(Rectangle((-sl + tl, -sl + tl), 2 * (sl - tl), 2 * (sl - tl), fc='white', ec='none'))
    sp = m.powerstick.width / 2
    ax.add_patch(Rectangle((-sp, -sp), 2 * sp, 2 * sp, fc='#3B6FB6', ec='#1F3F7A'))
    for th, ls, a in ((0, '-', 1.0), (90, '--', 0.55)):
        for bx in _vane_boxes(lay, th):
            P = _vane_box_corners(bx, lay['t'])
            ax.add_patch(Polygon([P[0], P[1], P[3], P[2]], closed=True, fc='#7FB77E' if th == 0 else 'none',
                                 ec='#2E7D32', ls=ls, lw=1, alpha=a))
    for r, lab in ((m.r_in, 'r_in'), (m.r_liner_eff, 'r_l'), (m.r_ps_eff, 'r_ps'),
                   (2 * m.shade_side_len / np.pi, 'r_sh')):
        ax.add_patch(Circle((0, 0), r, fc='none', ec='#B5520A', ls=':', lw=1))
    ax.annotate('', xy=(m.r_out, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='#666666', lw=0.8))
    ax.text(m.r_out * 0.72, 0.02, f"r_out = {m.r_out:.3f} m", fontsize=7.5, color='#444444')
    ax.text(-A + 0.02, A - 0.06, f"cavity S = {2 * A:.3f} m", fontsize=7.5)
    ax.text(0.03, -m.r_in - 0.06, f"r_in = {m.r_in:.3f} m (dotted circles: r_ps, r_l, r_sh, r_in)", fontsize=7,
            color='#B5520A', ha='center')
    R = m.r_out * 1.04
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.tick_params(labelsize=7)
    return fig


def _rz_figure(m, hm):
    plt = _plt()
    from matplotlib.patches import Rectangle
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 6.0), gridspec_kw=dict(width_ratios=[1.1, 1]))
    me = m.mesh
    H = m.H_block
    for ax, (ri, ro, edges, title) in zip(axs, ((m.r_in, m.r_out, m.storage.axial_dz(), 'stick cell'),
                                                 (hm.r_in, hm.r_out, hm.storage.axial_dz(), 'heater cell'))):
        nR = m.storage.num_rad_segments
        z = np.concatenate([[0], np.cumsum(edges)])
        r = ri + np.arange(nR + 1) * (ro - ri) / nR
        ax.add_patch(Rectangle((ri, 0), ro - ri, H, fc='#EDE7DD', ec='none'))
        for zz in z:
            ax.plot([ri, ro], [zz, zz], color='#999999', lw=0.5)
        for rr in r:
            ax.plot([rr, rr], [0, H], color='#999999', lw=0.5)
        rc, zc = 0.5 * (r[1:] + r[:-1]), 0.5 * (z[1:] + z[:-1])
        RC, ZC = np.meshgrid(rc, zc)
        ax.plot(RC.ravel(), ZC.ravel(), '.', ms=2.5, color='#555555')
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, ro * 1.03)
        ax.set_ylim(-0.2, H + 0.2)
        ax.set_xlabel('r [m]', fontsize=8)
        ax.tick_params(labelsize=7)
    ax = axs[0]
    z0 = me.z_act0
    ax.add_patch(Rectangle((0, z0), m.r_ps_eff, m.L, fc='#3B6FB6', ec='none'))
    ax.plot([m.r_liner_eff] * 2, [z0, H], color='k', lw=1.6)
    ax.add_patch(Rectangle((0, z0 - me.t_lb), m.r_liner_eff, me.t_lb, fc='k', ec='none'))
    ax.add_patch(Rectangle((0, me.H_low), m.r_liner_eff, me.t_rgf, fc='#E39B3A', ec='none'))
    if m.shade_bool:
        rsh = 2 * m.shade_side_len / np.pi
        ax.plot([rsh] * 2, [0, H], color='#2E7D32', ls='--', lw=1.2)
    ax.axhline(z0, color='#B5520A', ls=':', lw=0.8)
    ax.text(0.02, z0 - 0.35, f"z = H - L = {z0:.2f} m\n(liner bottom)", fontsize=7, color='#B5520A')
    ax.text(m.r_liner_eff + 0.02, z0 + m.L * 0.75, 'stick (blue)\n+ liner', fontsize=7)
    ax.text(m.r_in + 0.01, H * 0.25, f"{me.n_low} lower\nrings", fontsize=7)
    ax.text(m.r_in + 0.01, z0 + m.L * 0.5, f"{me.n_act} active\nrings", fontsize=7)
    ax.set_ylabel('z [m] (0 = cavity floor)', fontsize=8)
    ax = axs[1]
    ax.add_patch(Rectangle((0, 0), hm.r_heater, H, fc='#C0392B', ec='none'))
    ax.text(hm.r_heater + 0.02, H * 0.5, 'heater', fontsize=7, color='#C0392B')
    fig.tight_layout()
    return fig


# ==========================================================================
# 4.5 Powerstick and cells
# ==========================================================================
def sec_stick(doc, ctx):
    cfg = ctx['base_cfg']
    m, _ = _cache(ctx)
    p = cfg['powerstick']
    ps = m.powerstick
    tab = m.emissivity_table
    bg = tab[0][0][1]
    f_b, f_a = p['f_bare'], p['f_active']
    f_c, f_i = (1 - f_b) * f_a, (1 - f_b) * (1 - f_a)
    rows = []
    doc.h2('4.5 Powerstick and cells')
    doc.p(f"The powerstick is a square, water-cooled tube of side s_ps = {ps.width * 1e3:.0f} mm and length "
          f"L = {ps.height} m, covered with PV (photovoltaic) cells. Not all of its surface makes electricity, so the model splits "
          "it into three parts that absorb light differently (four with the gas director option, below):")
    doc.table(['part', 'area fraction', 'value', 'meaning'], [
        ['bare', 'f_bare', f"{f_b:g}", 'not covered by the cell assembly (SNGC); absorbs heat only'],
        ['active cells', '(1 - f_bare) f_active', f"{f_c:.3f}", 'covered and generating'],
        ['inactive', '(1 - f_bare)(1 - f_active)', f"{f_i:.3f}", 'covered but not generating (gaps, busbars); heat only'],
    ], widths=[1.1, 1.7, 0.6, 3.7], size=8.5)
    doc.p(f"Along its length the stick is cut into n_act = {ps.num_ax_steps} steps, one per block ring it faces, "
          f"each of area A_step = 4 s_ps dz = {ps.A_step:.3f} m2 "
          f"({ref('components.py', 'self.A_step = 4 * self.height_step')}). The heat exchange between the liner and "
          f"the stick is computed in axial.LinerTable ({ref('axial.py', 'class LinerTable')}; section 4.4); the "
          "PowerStick object only carries the geometry, the area fractions and the emissivity table.")
    doc.h3('Spectral emissivity table')
    doc.p("How much light each part absorbs depends on the wavelength, so the input file gives a table "
          "(emissivity_tables[0].value): for each wavelength band, the absorptance of the active, bare and inactive "
          "parts. (For an opaque surface absorptance equals emissivity, so the table is labeled emissivity.) The "
          "first band edge is the cells' bandgap wavelength: shorter wavelengths can be converted to electricity, "
          f"longer ones can't. For the example-case cells lambda_g = {bg} um "
          f"({ref('axial.py', 'self.band_gap = tab[0][0][1]')}). The bandgap-optimized cells of the FOAK and NOAK "
          "cost scenarios (first-of-a-kind and nth-of-a-kind plants, section 9.6) replace the cell columns of this "
          "table with their own (option 3 below).")
    doc.table(['band [um]', 'eps active', 'eps bare', 'eps inactive', 'area-average eps_ps', 'active share a'],
              [[f"{b[0]:g} - {b[1]:g}", f"{ea:g}", f"{eb:g}", f"{ei:g}",
                f"{f_b * eb + f_c * ea + f_i * ei:.4f}", f"{f_c * ea / (f_b * eb + f_c * ea + f_i * ei):.3f}"]
               for b, ea, eb, ei in tab], widths=[1.1, 0.9, 0.9, 1.0, 1.5, 1.2], size=8.5)
    doc.eq(r'\bar{\varepsilon}_{ps}(\lambda) = f_{bare}\,\varepsilon_{bare} + f_{cell}\,\varepsilon_{a} + '
           r'f_{inact}\,\varepsilon_{in},\qquad a(\lambda) = \frac{f_{cell}\,\varepsilon_a}{\bar{\varepsilon}_{ps}}',
           where=f"{ref('cells.py', 'def stick_bands')}; eps_bar is the area-averaged absorptance of the whole "
                 "stick and a the share of the stick's absorbed power that the active cells take, at that wavelength.")
    doc.p("The integrals over wavelength use 10 points per band (Gauss-Legendre points, spaced in log(lambda); "
          f"{ref('cells.py', 'def spectral_grid')}). No band is split across the integration points, and the "
          "absorptance is constant within a band, so the integration is exact for the table. Radiation outside "
          f"the table's range ({tab[0][0][0]:g}-{tab[-1][0][1]:g} um) is not counted.")
    fig = _emis_table_figure(m)
    doc.fig(fig, 'Stick emissivity table (area fractions applied) with the blackbody spectrum at the block T_max and '
                 'T_min for scale.', name='Figure 4.5.1')
    doc.review(f"The spectral integration covers only {tab[0][0][0]:g}-{tab[-1][0][1]:g} um. About "
               f"{_planck_tail(tab[-1][0][1], m.T_max) * 100:.1f} % of blackbody power at T_max lies beyond "
               f"{tab[-1][0][1]:g} um and is dropped from the liner-to-stick exchange. Low priority: this light is "
               "far below the bandgap, so it would only add waste heat, not electricity.")
    from .docs_secF import sec_cell_models
    rows += sec_cell_models(doc, ctx, m) or []
    doc.h3('Cooling temperature')
    _rise = float(p.get('bare_temp_rise', 25.0))
    doc.p(f"powerstick.cooling_temp = {p['cooling_temp']:.2f} K ({p['cooling_temp'] - 273.15:.0f} C) is the stick "
          f"coolant temperature, the same 25 C as the 2J_SS cells' sink. The cells are taken to sit at it. The bare "
          f"stick areas and the bottom cap run a fixed powerstick.bare_temp_rise = {_rise:.0f} K hotter (a thermal "
          "resistance from the coolant could replace this offset later). The coolant temperature enters in two "
          "places: as the cell-side temperature T_ps in the deposition model, where the carbon diffusivity is taken "
          "at the gas-film mean (T_emitter + T_ps) / 2 (section 4.7; 25 K on T_ps moves the deposit rate by about "
          "2%), and, plus the offset, as the default temperature of the bottom cap under the liner bottom (section "
          f"4.4, {ref('build.py', 'T_cap=float(T_bare if T_cap')}). The bare-area temperature is not used anywhere "
          "else yet, because the stick's own emission is neglected: it is water-cooled and much colder than the "
          "liner. The cell efficiency does not use cooling_temp: the quadratic fit has no cell temperature, and the "
          "2J_SS cells (FOAK, NOAK) sit at their own 25 C sink + R_th x the heat they don't convert (section 4.5).")
    doc.h3('Degradation')
    doc.p(f"For lifetime studies, wear on the stick surfaces is set by cfg['degradation'] = "
          "{cell_nm: d_c, bare_nm: d_b} "
          "(" + ref('build.py', "deg = cfg.get('degradation')") + "): the carbon deposit in nm on the cell-covered "
          "area and on the bare area. The thin-film fits (" + ref('deposit_optics.py', 'def degrade_table') + ") "
          "raise the active cells' below-gap absorptance, take part of the above-gap light before the cells can "
          "use it (sim.cell_eff_factor), and raise the gold emissivity of the inactive and bare areas:")
    doc.eq(r'a_{below} \rightarrow a_{below} + \Delta A_{below}(d_c),\qquad '
           r'\eta \rightarrow (1 - f_{dep}(d_c))\,\eta,\qquad '
           r'\varepsilon_{in} \rightarrow \varepsilon_{in} + \Delta\varepsilon_{gold}(d_c),\qquad '
           r'\varepsilon_{bare} \rightarrow \varepsilon_{bare} + \Delta\varepsilon_{gold}(d_b)',
           where='the above-gap absorptance is unchanged; the fits and their constants are in section 4.7. Sizing '
                 '(f_Q, E_req) always uses the clean table, so the geometry is the same. The linear model before '
                 '2026-12-30 ({cell: D_c, bare: D_b, emis_end}: bare and inactive emissivity moving linearly to '
                 'emis_end, efficiency x (1 - D_c)) is still accepted. How the deposit is found and averaged: '
                 'sections 4.7 and 9.4.')
    rows += _sec_gas_director(doc, ctx, m) or []
    doc.h3('Legacy cell routines')
    doc.p(f"PowerStick.generate_electricity_step ({ref('components.py', 'def generate_electricity_step')}) belongs to "
          "the older tin-loop model and isn't used here. It assumes exactly two wavelength bands, uses the same "
          "panel_efficiency, and computes a photon-current estimate that nothing uses, with placeholder constants "
          "(V_panel = 1, P_collect = 1). PowerStick.incident_energy is still used once, by the block sizing "
          "(f_Q, section 3.4).")
    rows += [['stick / cells', 'spectral quadrature', '10 Gauss-Legendre nodes per band in log(lambda)', ref('tinless.py', "n_gauss_per_band', 10")],
             ['stick / cells', 'wavelength range', f"{tab[0][0][0]:g}-{tab[-1][0][1]:g} um ({len(tab)} bands)", ref('build.py', "raw_emis = cfg['emissivity_tables']")],
             ['stick / cells', 'bandgap', f"{bg} um (must be 1.24 / 1.38 / 1.55)", ref('properties.py', '_PANEL_EFF_COEFFS = {')],
             ['stick / cells', 'flux degradation base', '0.998 per (2 flux (1 - eta_0))', ref('properties.py', 'return eta_0 * (0.998')],
             ['stick / cells', 'liner table grid', 'T_Li 350-3600 K, 2 K steps', ref('axial.py', 'T = np.arange(350.0, 3600.0, 2.0)')],
             ['stick / cells', 'liner wall fixed point', '50 iterations, tol 1e-9 K', ref('axial.py', 'T_new = T + q_out * t / liner_k')],
             ['stick / cells', 'emissivity floor', '1e-9', ref('properties.py', 'return np.maximum(e, 1e-9)')]]
    return rows


def _sec_gas_director(doc, ctx, m):
    """4.5 Gas director (gas curtain) option: stick areas, curtain gap, blower, what is left out. -> numerics rows"""
    from . import gas_curtain as GC
    cfg = ctx['base_cfg']
    p = cfg['powerstick']
    ps = m.powerstick
    tab = m.emissivity_table
    g = GC.settings(cfg)
    on = GC.fractions(dict(cfg, gas_curtain=dict(g, enabled=True)))
    off = GC.fractions(dict(cfg, gas_curtain=dict(g, enabled=False)))
    b = GC.blower(ps.width, ps.height, on['f_gap'], g['supply_fraction'], g['velocity'], g['dp'], g['eta_blower'])
    doc.h3('Gas director option (gas curtain)')
    doc.p("A gas director blows argon across the face of the cells, a thin curtain from a supply slot to a return "
          "slot on each of the four faces, to keep carbon vapor off the cells (section 4.7). How well it does that is "
          "not modeled yet. The option is in the model so we can see how the plant optimum moves for an assumed "
          "reduction in the deposit on the cells. It is off by default (input-file section gas_curtain, enabled "
          f"false; {ref('gas_curtain.py', 'def curtain_state')}). The batch turns it on with the deposition setting "
          "'gas_director:<factor>' (section 9.8). It changes three things:")
    doc.bl([
        "Stick area: the gas directors and slots take face area. The bare fraction rises to gas_curtain.f_bare "
        "(replacing powerstick.f_bare) and the slots add a fourth area type, the curtain gap f_gap. The cells cover "
        "what is left, f_cov = 1 - f_bare - f_gap, of which powerstick.f_active is active as before.",
        "A blower per stick that runs while the stick discharges: an electric parasitic in the RTE.",
        "The deposit on the cell-covered area is multiplied by gas_curtain.cell_deposition_factor (section 4.7). "
        "The bare area gets the same deposit as without the gas director.",
    ])
    doc.table(['part', 'area fraction', 'off', 'on', 'emissivity'], [
        ['bare', 'f_bare', f"{off['f_bare']:g}", f"{on['f_bare']:g}", 'eps_bare (table)'],
        ['curtain gap', 'f_gap', '0', f"{on['f_gap']:g}", f"{on['eps_gap']:g} in every band, never darkens"],
        ['active cells', 'f_cov f_active', f"{off['f_cell']:.3f}", f"{on['f_cell']:.3f}", 'eps_active (table)'],
        ['inactive', 'f_cov (1 - f_active)', f"{off['f_inact']:.3f}", f"{on['f_inact']:.3f}", 'eps_inactive (table)'],
    ], widths=[1.1, 1.5, 0.6, 0.6, 3.3], size=8.5)
    doc.p("The curtain gap is the open slot: light that enters it is taken as fully absorbed (a black surface) on "
          "the cold, water-cooled parts behind it. It makes no electricity and doesn't darken, so it is kept as a "
          "constant on the PowerStick object (f_gap, eps_gap) and not as a column of the emissivity table, which the "
          "degradation code edits. Its heat goes to the stick cooling water with the bare and inactive areas, and "
          "so into the heat rejection. In the radiation (section 4.4) it is one more term in the stick's lumped "
          f"emissivity ({ref('components.py', 'def band_emissivity')}):")
    doc.eq(r'\bar{\varepsilon}_{ps} = f_{bare}\,\varepsilon_{bare} + f_{gap}\,\varepsilon_{gap} + f_{cell}\,'
           r'\varepsilon_a + f_{inact}\,\varepsilon_{in},\qquad a = \frac{f_{cell}\,\varepsilon_a}{\bar{\varepsilon}_{ps}},'
           r'\qquad a_{gap} = \frac{f_{gap}\,\varepsilon_{gap}}{\bar{\varepsilon}_{ps}}',
           where='a_gap: the share of the stick\'s absorbed power that lands in the curtain gap. With the gas director '
                 'off f_gap = 0 and the equation is the one above.')
    rows_t = []
    for bnd, ea, eb, ei in tab:
        e0 = off['f_bare'] * eb + off['f_cell'] * ea + off['f_inact'] * ei
        e1 = on['f_bare'] * eb + on['f_gap'] * on['eps_gap'] + on['f_cell'] * ea + on['f_inact'] * ei
        rows_t.append([f"{bnd[0]:g} - {bnd[1]:g}", f"{e0:.4f} / {off['f_cell'] * ea / e0:.3f}",
                       f"{e1:.4f} / {on['f_cell'] * ea / e1:.3f} / {on['f_gap'] * on['eps_gap'] / e1:.3f}"])
    doc.table(['band [um]', 'off: eps_ps / a', 'on: eps_ps / a / a_gap'], rows_t, widths=[1.3, 2.2, 3.0], size=8.5)
    doc.p("Example-case table. In the band below the bandgap the cells absorb little, so the black gap takes a "
          "large share there even though it is only 1% of the face. Over a whole discharge the gap absorbs roughly "
          "9% as much heat as the active cells (Dec 11 NOAK weekly design: 42.7 kW per stick, 9.1 % of the cell "
          "heat), which matches the hand estimate in the gas director spec (docs/gas_director_implementation.md).")
    doc.p(("Blower. ", {'bold': True}),
          "Per stick, the gap area is split into supply and return slots, one of each per face. The argon leaves the "
          "supply slot at the curtain velocity v, and the blower lifts it by the whole loop pressure drop "
          f"({ref('gas_curtain.py', 'def blower')}):")
    doc.eq(r'A_{gap} = f_{gap}\,4\,s_{ps}\,L,\qquad A_{flow} = f_{sup}\,A_{gap},\qquad \dot{V} = A_{flow}\,v,\qquad '
           r'P_{blower} = \frac{\dot{V}\,\Delta p}{\eta_{blower}},\qquad w_{slot} = \frac{A_{flow}}{4L}',
           where=f"s_ps, L: stick side and length; f_sup = supply_fraction = {g['supply_fraction']:g}; v = "
                 f"{g['velocity']:g} m/s; Delta p = {g['dp']:g} Pa (slots, ducts, cooler and filter; an assumption); "
                 f"eta_blower = {g['eta_blower']:g}; w_slot: the supply slot width this implies.")
    doc.p(f"For the example-case stick (s_ps = {ps.width * 1e3:.0f} mm, L = {ps.height:g} m): A_gap = "
          f"{b['A_gap']:.4f} m2, V_dot = {b['V_dot'] * 1e3:.1f} L/s, P_blower = {b['P_W'] / 1e3:.2f} kW per stick, "
          f"w_slot = {b['w_slot'] * 1e3:.2f} mm. The blowers run only during the discharge (the sticks are out "
          "during the charge and the hold), so the plant uses N P_blower t_dis per cycle (section 9.4). Like the "
          "heat-rejection fans, they are a parasitic in the net RTE but are not added to the stick count sizing.")
    doc.p(("Not modeled yet. ", {'bold': True}),
          "The heat the curtain argon picks up from the liner and the cavity, the blower's own heat in the argon, "
          "the extra carbon deposit on the gas directors themselves (CFD suggests 1.2-1.4x at 5 m/s), any cost for "
          "the curtain hardware, and any link between the blower settings and the deposit factor. "
          "gas_curtain.curtain_state() is the one place a later model (velocity and slot width as design "
          "variables, a CFD table for the cell factor, a bare-area factor above 1, argon heat pickup) would go. "
          "The gas director needs the full-height radiation model (radiation.axial true); the local model stops "
          "with an error if it is on.")
    doc.review(f"Gas director: the cell-deposit factor (default {g['cell_deposition_factor']:g}, swept at 0.1 and 0.01 "
               "in the deposition batch) is an assumption, not a modeled result, and the blower power is not tied to "
               "it. The curtain gap is taken as black and its heat as lost to the cooling water. Argon heat pickup, "
               "blower heat, the extra deposit on the gas directors and the hardware cost are left out, all of which "
               "would make the option look better than it is. On the Dec 11 NOAK weekly design it costs about 4.5 "
               "points of RTE (43.75 % to 39.2 %, 103 to 116 sticks) and saves nothing, because that design never "
               "replaces cells.")
    return [['gas director', 'stick area (on)', f"bare {on['f_bare']:g}, gap {on['f_gap']:g}, cells "
             f"{on['f_cov']:.2f} of the face", ref('gas_curtain.py', 'def fractions')],
            ['gas director', 'blower', f"v {g['velocity']:g} m/s, dp {g['dp']:g} Pa, eta {g['eta_blower']:g}; "
             "discharge only", ref('gas_curtain.py', 'def blower')]]


def _planck_tail(lam_um, T):
    """Fraction of blackbody power beyond lam_um at T."""
    from scipy.integrate import quad
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    x0 = h * c / (lam_um * 1e-6 * k * T)
    val, _ = quad(lambda x: x ** 3 / np.expm1(x), 1e-9, x0)
    return val * 15 / np.pi ** 4


def _dfac(bg, T, q):
    """Percent difference in eta between the docstring (eta_0) and code (1 - eta_0) flux exponents."""
    from .properties import panel_efficiency
    e0 = panel_efficiency(bg, float(T))
    return (1 - 0.998 ** (2 * q * (1 - 2 * e0))) * 100


def _eta_root(a, b, c):
    d = np.sqrt(max(b * b - 4 * a * c, 0))
    r = sorted([(-b + d) / (2 * a), (-b - d) / (2 * a)])
    return r


def _emis_table_figure(m):
    plt = _plt()
    tab = m.emissivity_table
    p = m.cfg['powerstick']
    f_b, f_a = p['f_bare'], p['f_active']
    f_c, f_i = (1 - f_b) * f_a, (1 - f_b) * (1 - f_a)
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for key, idx, col in (('active', 1, '#2F5F9E'), ('bare', 2, '#B5520A'), ('inactive', 3, '#777777')):
        xs, ys = [], []
        for r in tab:
            xs += [r[0][0], r[0][1]]
            ys += [r[idx], r[idx]]
        ax.step(xs, ys, where='post', color=col, lw=1.6, label=f"eps {key}")
    xs, ys = [], []
    for b, ea, eb, ei in tab:
        xs += [b[0], b[1]]
        e = f_b * eb + f_c * ea + f_i * ei
        ys += [e, e]
    ax.plot(xs, ys, color='k', ls='--', lw=1, label='area average')
    ax.set_xscale('log')
    ax.set_xlabel('wavelength [um]')
    ax.set_ylabel('emissivity / absorptance')
    ax.set_ylim(0, 1.0)
    ax2 = ax.twinx()
    lam = np.logspace(np.log10(tab[0][0][0]), np.log10(tab[-1][0][1]), 400)
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    for T, ls in ((m.T_max, '-'), (m.T_min, ':')):
        E = 2 * np.pi * h * c ** 2 / (lam * 1e-6) ** 5 / np.expm1(h * c / (lam * 1e-6 * k * T)) * 1e-6
        ax2.plot(lam, E / 1e6, color='#C0392B', ls=ls, lw=0.9, alpha=0.7, label=f"E_b,lambda at {T:.0f} K")
    ax2.set_ylabel('E_b,lambda [MW/m2/um]', color='#C0392B')
    ax2.tick_params(colors='#C0392B', labelsize=7)
    ax.axvline(tab[0][0][1], color='#999999', lw=0.7)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc='upper right')
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


# ==========================================================================
# 7. Material properties
# ==========================================================================
def sec_properties(doc, ctx):
    from . import properties as P
    plt = _plt()
    m, _ = _cache(ctx)
    rows = []
    T_lo, T_hi = float(m.T_min), float(m.T_max)
    doc.h1('7. Material properties')
    doc.p(f"The material properties are in thermal/properties.py (the optimized-cell fits are in cells.py). The "
          f"table below lists each property function, its form (constant, table or fit), and whether the "
          f"configuration this document describes (axial radiation, vanes, graphite liner) uses it. Values are "
          f"computed at the block's lowest and highest operating temperatures, T_min = {T_lo:.0f} K and "
          f"T_max = {T_hi:.0f} K, when the document is generated. 'No source' means the code gives no reference "
          "for the data.")
    use = 'IN USE'

    def v(fn, *a):
        try:
            return _f(float(np.asarray(fn(*a)).ravel()[0]))
        except Exception as e:
            return f'({type(e).__name__})'
    inv = [
        ['storage_rho', 'block density', 'constant', f"{v(P.storage_rho, T_lo)} kg/m3", use + ' (block)', ref('properties.py', 'def storage_rho')],
        ['storage_cp', 'block specific heat', 'constant (table unused)', f"{v(P.storage_cp, T_lo)} J/kg-K", use + ' (block)', ref('properties.py', 'def storage_cp')],
        ['storage_tcx', 'block conductivity', 'constant (table unused)', f"{v(P.storage_tcx, T_lo)} W/m-K", use + ' (block)', ref('properties.py', 'def storage_tcx')],
        ['eps_graphite_IG210', 'graphite spectral emissivity (IG210, measured)', 'table in wavelength, T-independent', '0.948 at 1 um ... 0.526 at 20 um', use + ' (liner inner face)', ref('properties.py', 'def eps_graphite_IG210')],
        ['gr_emis_IG210', 'graphite gray emissivity (Planck mean of IG210)', 'quadratic in 1000/T', f"{v(P.gr_emis_IG210, T_lo)} / {v(P.gr_emis_IG210, T_hi)}", use + ' (block wall, liner outer face, heater, heater cavity)', ref('properties.py', 'def gr_emis_IG210')],
        ['gr_emis', 'graphite emissivity, old', 'linear in T', f"{v(P.gr_emis, T_lo)} / {v(P.gr_emis, T_hi)}", "option ('linear')", ref('properties.py', 'def gr_emis')],
        ['gr_tcx', 'graphite conductivity', 'table, np.interp', f"{v(P.gr_tcx, T_lo)} / {v(P.gr_tcx, T_hi)} W/m-K", use + ' (liner wall, liner-bottom plate)', ref('properties.py', 'def gr_tcx')],
        ['gr_cp', 'graphite c_p (Entegris)', 'polynomial', f"{v(P.gr_cp, T_lo)} / {v(P.gr_cp, T_hi)} J/kg-K", 'not used', ref('properties.py', 'def gr_cp')],
        ['gr_rho', 'graphite density', 'constant', f"{v(P.gr_rho, T_lo)} kg/m3", 'not used', ref('properties.py', 'def gr_rho')],
        ['liner_eps_out / liner_k', 'liner selector', 'grafoil constants, else graphite', '-', use, ref('properties.py', 'def liner_eps_out')],
        ['ins_tcx', 'RGF / carbon felt in argon', 'table (C), np.interp', f"{v(P.ins_tcx, T_lo)} / {v(P.ins_tcx, T_hi)} W/m-K", use + ' (vanes, RGF pad)', ref('properties.py', 'def ins_tcx')],
        ['thermax_tcx (+ integral)', 'Thermax board', 'exponential in T(C)', f"{v(P.thermax_tcx, T_lo)} / {v(P.thermax_tcx, T_hi)} W/m-K", use + ' (tank insulation, sec. 5)', ref('properties.py', 'def thermax_tcx')],
        ['cells.OPT_CASES', 'TPV efficiency, optimized 2J / 3J cells', 'fits in T_emitter and T_design', 'section 4.5', use + ' (FOAK, NOAK)', ref('cells.py', 'OPT_CASES = {')],
        ['panel_efficiency', 'TPV efficiency (fit)', 'quadratic in T_emitter x flux factor', f"{v(lambda T: P.panel_efficiency(1.24, T), T_lo)} / {v(lambda T: P.panel_efficiency(1.24, T), T_hi)} (1.24 um, no flux)", use, ref('properties.py', 'def panel_efficiency')],
        ['tac_emis_temp', 'TaC total emissivity', 'linear', f"{v(P.tac_emis_temp, T_lo)} / {v(P.tac_emis_temp, T_hi)}", 'sizing only (f_Q)', ref('properties.py', 'def tac_emis_temp')],
        ['tac_emis_wavelength_temp', 'TaC spectral', 'linear + 1/lambda', '-', 'not called (inlined for tac liner)', ref('properties.py', 'def tac_emis_wavelength_temp')],
        ['tac_emis_binned_1eV', 'TaC 2-band', 'linear', '-', 'not used', ref('properties.py', 'def tac_emis_binned_1eV')],
        ['zrc_emis_temp', 'ZrC total', 'linear, clipped', f"{v(P.zrc_emis_temp, T_lo)} / {v(P.zrc_emis_temp, T_hi)}", 'not used', ref('properties.py', 'def zrc_emis_temp')],
        ['zrc_emis_wavelength_temp', 'ZrC spectral', 'linear, clipped', '-', 'zrc liner option (inlined)', ref('properties.py', 'def zrc_emis_wavelength_temp')],
        ['wc_emis_gray', '"tungsten" gray', 'constant', v(P.wc_emis_gray, T_lo), 'not used', ref('properties.py', 'def wc_emis_gray')],
        ['w_emis_total', 'W total hemispherical', 'degree-5 polynomial', f"{v(P.w_emis_total, T_lo)} / {v(P.w_emis_total, T_hi)}", 'W-foil options only', ref('properties.py', 'def w_emis_total')],
        ['w_emis_spectral(_vec)', 'W spectral', '2-D table, bilinear', '-', 'W-foil options only', ref('properties.py', 'def w_emis_spectral_vec')],
        ['w_tcx', 'W conductivity', 'piecewise linear', f"{v(P.w_tcx, T_lo)} / {v(P.w_tcx, T_hi)} W/m-K", 'not used', ref('properties.py', 'def w_tcx')],
        ['Sn_rho, Sn_tcx, Sn_mu, Sn_cp, Sn_Pr', 'liquid tin', 'correlations', '-', 'legacy tin model only', ref('properties.py', 'def Sn_rho')],
    ]
    doc.table(['function', 'property', 'form', f"value at {T_lo:.0f} / {T_hi:.0f} K", 'use', 'where'], inv,
              widths=[1.3, 1.15, 1.05, 1.3, 1.15, 1.15], size=7.5)

    # 7.1 storage graphite
    doc.h2('7.1 Storage carbon block')
    tC = np.array([300, 750, 1200, 1995, 2400.])
    cp_tab = np.array([1.27, 1.92, 1.99, 2.13, 2.13]) * 1e3
    k_tab = np.array([31.5, 28.7, 24.8, 23.1, 23.1 + (23.1 - 24.8) / (1995 - 1200) * (2400 - 1995)])
    Tavg_C = (T_lo + T_hi) / 2 - C2K
    doc.p(f"The carbon block uses three constant properties: density rho = {_f(P.storage_rho(T_lo))} kg/m3, "
          f"specific heat c_p = {_f(P.storage_cp(T_lo))} J/kg-K and conductivity k = {_f(P.storage_tcx(T_lo))} "
          f"W/m-K ({ref('properties.py', 'def storage_rho')}, "
          f"{ref('properties.py', 'def storage_cp')}, {ref('properties.py', 'def storage_tcx')}). The c_p and k "
          "functions each build a temperature table and then return the constant without using it. A code "
          "comment says c_p was 'replaced with fixed cp until better enthalpy handling implemented'. A density "
          "of 1743 kg/m3 is in the code but commented out. None of these values has a source. The unused tables "
          "are:")
    doc.table(['T [C]'] + [f"{t:.0f}" for t in tC], [
        ['c_p [J/kg-K]'] + [f"{x:.0f}" for x in cp_tab],
        ['k [W/m-K]'] + [f"{x:.2f}" for x in k_tab],
    ], widths=[1.3] + [1.1] * 5, size=8.5)
    doc.p(f"The 2400 C entries are extrapolated: c_p held flat, k continued with the 1200-1995 C slope. At the "
          f"mean operating temperature ({Tavg_C:.0f} C) the tables give c_p = {np.interp(Tavg_C, tC, cp_tab):.0f} "
          f"J/kg-K and k = {np.interp(Tavg_C, tC, k_tab):.1f} W/m-K. For comparison, the graphite density for the "
          f"tank columns in the input file (tank.columns.rho_graphite) is "
          f"{_f(ctx['base_cfg'].get('tank', {}).get('columns', {}).get('rho_graphite', np.nan))} kg/m3.")
    doc.review(f"The block properties are constants with no source, and they disagree with the tables in the same "
               f"functions: rho = {_f(P.storage_rho(T_lo))} kg/m3 (1743 commented out), c_p = {_f(P.storage_cp(T_lo))} "
               f"(table {np.interp(Tavg_C, tC, cp_tab):.0f} at {Tavg_C:.0f} C, "
               f"{(np.interp(Tavg_C, tC, cp_tab) / P.storage_cp(T_lo) - 1) * 100:+.0f} %), k = {_f(P.storage_tcx(T_lo))} "
               f"(table {np.interp(Tavg_C, tC, k_tab):.1f}). The block volume, and so the graphite cost, is "
               f"inversely proportional to rho c_p: 1450 vs 1743 kg/m3 is a 20 % difference in volume "
               f"({ref('build.py', 'e_dens = mat.rho(T_avg_)')}). k = 20 is below the table, which is conservative for "
               "the discharge (a lower k makes it harder to draw heat out of the block). A graphite grade and a "
               "source for its properties should be chosen. Confidence high.")

    # 7.2 graphite
    doc.h2('7.2 Graphite (cavity surfaces, liner, liner-bottom plate, heater)')
    from .docs_secF import sec_graphite_emissivity
    rows += sec_graphite_emissivity(doc, ctx, T_lo, T_hi) or []
    doc.h3('Conductivity and specific heat')
    Tg = np.array([20, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400.])
    doc.p(f"gr_tcx ({ref('properties.py', 'def gr_tcx')}) interpolates linearly in the table below and holds the "
          "end values constant outside it. It is used for the graphite liner wall and the liner-bottom plate.")
    doc.table(['T (as coded)'] + [f"{t:.0f}" for t in Tg], [['k [W/m-K]'] + [f"{float(P.gr_tcx(t)):.0f}" for t in Tg]],
              widths=[1.0] + [0.47] * 13, size=7.5)
    doc.review(f"gr_tcx's docstring says T is in K, but the table starts at 20 (room temperature in C?). If the "
               f"table is in C, the liner conductivity at T_max is about "
               f"{float(P.gr_tcx(T_hi - C2K)):.1f} rather than {float(P.gr_tcx(T_hi)):.1f} W/m-K. Small effect: it "
               f"only changes the temperature drop across the liner wall ({ref('properties.py', 'def gr_tcx')}). "
               "Also note that the liner graphite (k about 34-40) and the carbon block (k = 20) are different "
               "materials in the model. Medium confidence.")
    doc.eq(r'c_{p,gr} = 4184\,\left(0.44391 + 3.0795\times10^{-5}\,T - \frac{6.1257\times10^{4}}{T^2} + '
           r'\frac{1.0795\times10^{7}}{T^3}\right)\;\;[\mathrm{J/kg\,K}]',
           where=f"gr_cp, marked 'from Entegris' in the code ({ref('properties.py', 'def gr_cp')}). This model "
                 f"doesn't use it. gr_rho = {_f(P.gr_rho(T_lo))} kg/m3 (code comment 'fix') isn't used either.")

    # 7.3 liner selector
    doc.h2('7.3 Liner material selector')
    doc.p(f"Two functions give the liner's outer-face emissivity and wall conductivity: liner_eps_out(material, T) "
          f"and liner_k(material, T) ({ref('properties.py', 'def liner_eps_out')}). For the materials listed in "
          f"LINER_GRAY = {P.LINER_GRAY} ({ref('properties.py', 'LINER_GRAY = {')}) they return constants. For any "
          "other material they return graphite values. So the TaC (tantalum carbide) and ZrC (zirconium carbide) "
          "liners have a graphite outer face and graphite wall conductivity; only their inner-face spectral "
          "emissivity differs (7.6). For the graphite liner used here: the inner face uses the selected emitter "
          "model (IG210 spectral by default), the outer face uses the gray graphite model (gray: the same "
          "emissivity at every wavelength; IG210 gray by default), and the wall conductivity is k = gr_tcx(T) "
          f"({ref('properties.py', 'def liner_eps_in')}; section 7.2).")

    # 7.4 insulation
    doc.h2('7.4 Insulation: RGF (carbon felt) and Thermax')
    tI = np.array([0, 400, 800, 1000, 2000, 2500.])
    doc.p(f"ins_tcx ({ref('properties.py', 'def ins_tcx')}) gives the conductivity of the carbon felt insulation "
          "(RGF) in argon. It converts T to C and interpolates in this table, holding the end values constant "
          "outside it. No source is given.")
    doc.table(['T [C]'] + [f"{t:.0f}" for t in tI], [['k [W/m-K]'] + [f"{float(P.ins_tcx(t + C2K)):.3f}" for t in tI]],
              widths=[1.3] + [0.95] * 6, size=8.5)
    doc.p("The 2500 C point extends the 1000-2000 C slope (0.94 + 0.59 x 0.5). Because k depends on temperature, "
          "conduction through the RGF vanes and pad uses the Kirchhoff integral I(T), the integral of k dT. With "
          "it, steady 1-D conduction through a layer of thickness t with faces at T1 and T2 is exactly "
          "q = (I(T1) - I(T2)) / t, with no need to pick an average k. I(T) is tabulated from 150 to 6000 K in "
          f"0.25 K steps ({ref('axial.py', 'def __init__(self, k_fn=ins_tcx, T_lo=150.0')}).")
    doc.eq(r'k_{Thermax} = %.5f\;\exp(%.4f\;T_C)\;\;[\mathrm{W/m\,K}],\qquad \int k\,dT = \frac{%.5f}{%.4f}\,'
           r'\left(e^{%.4f\,T_{C,hi}} - e^{%.4f\,T_{C,lo}}\right)'
           % (P.THERMAX_K0, P.THERMAX_B, P.THERMAX_K0, P.THERMAX_B, P.THERMAX_B, P.THERMAX_B),
           where=f"Thermax insulation board, 640 kg/m3: thermax_tcx, labeled 'measured' in the code "
                 f"({ref('properties.py', 'THERMAX_K0 =')}). T_C: temperature in C. The temperature range of the "
                 "measurement isn't stated. Used by the tank model (section 5).")
    doc.review(f"The RGF conductivity ins_tcx has no source. Above 2000 C it is a straight-line extrapolation, "
               f"held constant above 2500 C ({ref('properties.py', 'def ins_tcx')}). The vanes' hot face runs at "
               "about the block temperature (1600-2100 C), and conduction through the vanes sets how much heat "
               "leaks through closed shades, as well as the loss through the pad. The thermax_tcx fit grows "
               "without limit with T and has no stated range of validity. Medium confidence that the results are "
               "sensitive to this.")

    # 7.5 panel efficiency
    doc.h2('7.5 TPV panel efficiency')
    doc.p(f"panel_efficiency(bandgap, T_emitter, flux) ({ref('properties.py', 'def panel_efficiency')}) is a quadratic "
          "fit of efficiency against the emitter temperature, for cells with one of three bandgap wavelengths, "
          "with an optional factor for the cell flux:")
    doc.eq(r'\eta_0 = a\,T^2 + b\,T + c,\qquad \eta = \eta_0\;0.998^{\,2\,q\,(1-\eta_0)}\;\;(q\ \mathrm{in\ W_t/cm^2})',
           where='T: emitter (liner inner face) temperature [K]; q: absorbed cell flux; eta_0: efficiency with no '
                 'flux factor.')
    doc.table(['bandgap [um]', 'a [1/K2]', 'b [1/K]', 'c', 'peak eta_0', 'at T [K]', 'eta_0 < 0 outside [K]'],
              [[f"{k:g}", f"{a:.4e}", f"{b:.4e}", f"{c:.5f}", f"{c - b * b / (4 * a):.3f}", f"{-b / (2 * a):.0f}",
                f"{_eta_root(a, b, c)[0]:.0f} - {_eta_root(a, b, c)[1]:.0f}"]
               for k, (a, b, c) in sorted(P._PANEL_EFF_COEFFS.items())], widths=[0.9, 1.0, 1.0, 0.8, 0.9, 0.8, 1.7], size=8.5)
    doc.p("No source is given. The result isn't clamped, so it goes negative outside the range in the last column. "
          "Any bandgap other than the three listed raises an error (ValueError), because the lookup needs an "
          "exact match of the number. The docstring writes the exponent as 2 flux eta_0, but the code uses "
          "2 flux (1 - eta_0) (review item in 4.5). This fit is option 1 in section 4.5, used by the Pilot cost "
          "scenario; the FOAK and NOAK scenarios use the optimized cells described there.")

    # 7.6 TaC, ZrC, W
    doc.h2('7.6 TaC, ZrC and tungsten (other liner / foil options)')
    doc.table(['function', 'formula / data', 'range, clamp', 'source', 'where'], [
        ['tac_emis_temp', 'eps = 0.0238 + 1.084e-4 T', 'none', 'no source', ref('properties.py', 'def tac_emis_temp')],
        ['tac spectral (inlined)', 'eps = -0.0351 + 8.15e-5 T + (0.3008 - 4.46e-5 T) / lambda[um]', 'clip [0, 1]', 'no source',
         ref('properties.py', 'e = np.clip(-0.0351')],
        ['tac_emis_wavelength_temp', 'same, with lambda in m (1e6 lambda)', 'none', 'no source', ref('properties.py', 'def tac_emis_wavelength_temp')],
        ['tac_emis_binned_1eV', '[0.204 + 7.18e-5 T, 0.0685 + 7.58e-5 T] (below / above 1.24 um)', 'none', 'no source', ref('properties.py', 'def tac_emis_binned_1eV')],
        ['zrc_emis_temp', 'eps = 0.77 - 9e-5 T', 'clip [0.35, 1]', 'Shabalin, UHT Materials II, Table A.6', ref('properties.py', 'def zrc_emis_temp')],
        ['zrc spectral', 'eps = 0.70 - 1e-4 T + 0.02 (lambda[um] - 0.665)', 'clip [0, 1]', 'same', ref('properties.py', 'def zrc_emis_wavelength_temp')],
        ['wc_emis_gray', 'eps = 0.4 (docstring: tungsten)', '-', 'no source', ref('properties.py', 'def wc_emis_gray')],
        ['w_emis_total', 'degree-5 polynomial in T/1000, Planck-weighted fit to the spectral table, +-0.004', 'clip 200-3100 K', 'from table', ref('properties.py', 'def w_emis_total')],
        ['w_emis_spectral(_vec)', 'table: T in {0, 700, 1600, 2600, 3100} K x 25 wavelengths 0-1000 um; bilinear', 'vec: clamp; scalar: ValueError', 'no source', ref('properties.py', 'def w_emis_spectral_vec')],
        ['w_tcx', '173 (T<300); 173 - 0.03(T-300) (T<1000); 152 - 0.01(T-1000)', 'none', 'no source', ref('properties.py', 'def w_tcx')],
    ], widths=[1.3, 2.6, 0.9, 1.2, 1.1], size=7.5)
    doc.p("Liquid-tin correlations (Sn_rho from Stankus, Sn_tcx, Sn_mu, Sn_cp = 300 constant, Sn_Pr) are used only by "
          f"the older tin-loop model ({ref('properties.py', 'def Sn_rho')}).")

    # 7.7 plots
    doc.h2('7.7 Property plots')
    T = np.linspace(300, 3200, 400)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axs[0]
    ax.plot(T, P.gr_tcx(T), label='gr_tcx (liner, plate)', color='#2F5F9E')
    ax.plot(T, np.full_like(T, float(P.storage_tcx(T_lo))), label='storage_tcx (block, used)', color='k')
    ax.plot(tC + C2K, k_tab, 'o--', ms=3, color='#999999', label='storage table (unused)')
    ax.set_xlabel('T [K]'); ax.set_ylabel('k [W/m-K]'); ax.set_title('graphite conductivity', fontsize=9)
    ax.legend(fontsize=6.5)
    ax = axs[1]
    ax.plot(T, np.full_like(T, float(P.storage_cp(T_lo))), color='k', label='storage_cp (block, used)')
    ax.plot(tC + C2K, cp_tab, 'o--', ms=3, color='#999999', label='storage table (unused)')
    ax.plot(T, P.gr_cp(T), color='#B5520A', label='gr_cp Entegris (unused)')
    ax.set_xlabel('T [K]'); ax.set_ylabel('c_p [J/kg-K]'); ax.set_title('graphite specific heat', fontsize=9)
    ax.legend(fontsize=6.5)
    for a in axs:
        a.axvspan(T_lo, T_hi, color='#F3E0C8', alpha=0.5, lw=0)
        a.tick_params(labelsize=7)
    fig.tight_layout()
    doc.fig(fig, 'Graphite conductivity and specific heat. Shaded: block operating range of the example case.', name='Figure 7.1')

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axs[0]
    ax.plot(T, P.gr_emis_IG210(T), label='graphite IG210 gray', color='k')
    ax.plot(T, P.gr_emis(T), label='graphite, old linear', color='k', ls='--', lw=0.8)
    ax.plot(T, P.tac_emis_temp(T), label='TaC total', color='#2F5F9E')
    ax.plot(T, [P.zrc_emis_temp(t) for t in T], label='ZrC total', color='#2E7D32')
    ax.plot(T, [P.w_emis_total(t) for t in T], label='W total', color='#777777')
    ax.axhline(P.LINER_GRAY['grafoil']['eps'], color='#B5520A', ls=':', label='grafoil')
    ax.set_xlabel('T [K]'); ax.set_ylabel('emissivity'); ax.set_title('total emissivities', fontsize=9)
    ax.set_ylim(0, 1); ax.legend(fontsize=6.5)
    ax.axvspan(T_lo, T_hi, color='#F3E0C8', alpha=0.5, lw=0)
    ax = axs[1]
    lam = np.logspace(np.log10(0.3), np.log10(20), 200)
    for Tt, ls in ((T_lo, ':'), (T_hi, '-')):
        ax.plot(lam, np.clip(-0.0351 + 8.15e-5 * Tt + (0.3008 - 4.46e-5 * Tt) / lam, 0, 1), color='#2F5F9E', ls=ls,
                label=f"TaC {Tt:.0f} K")
        ax.plot(lam, P.w_emis_spectral_vec(Tt, lam), color='#777777', ls=ls, label=f"W {Tt:.0f} K")
        ax.plot(lam, np.clip(0.70 - 1e-4 * Tt + 0.02 * (lam - 0.665), 0, 1), color='#2E7D32', ls=ls, label=f"ZrC {Tt:.0f} K")
    ax.plot(lam, P.eps_graphite_IG210(lam), color='k', lw=1.2, label='graphite IG210 (any T)')
    ax.set_xscale('log'); ax.set_xlabel('wavelength [um]'); ax.set_ylabel('spectral emissivity')
    ax.set_title('spectral emissivities (liner inner-face options)', fontsize=9)
    ax.set_ylim(0, 1); ax.legend(fontsize=5.8, ncol=2)
    for a in axs:
        a.tick_params(labelsize=7)
    fig.tight_layout()
    doc.fig(fig, 'Emissivities. Left: total emissivity (averaged over all wavelengths, weighted by the blackbody spectrum) versus temperature. Right: spectral emissivity at the block '
                 'T_min (dotted) and T_max (solid).', name='Figure 7.3')

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axs[0]
    ax.plot(T, P.ins_tcx(T), color='#B5520A', label='RGF ins_tcx')
    ax.plot(T, P.thermax_tcx(T), color='#2F5F9E', label='Thermax')
    ax.plot(tI + C2K, [float(P.ins_tcx(t + C2K)) for t in tI], 'o', ms=3, color='#B5520A')
    ax.axvline(2500 + C2K, color='#999999', ls=':', lw=0.8)
    ax.text(2500 + C2K + 20, 0.1, 'RGF table end\n(extrapolated)', fontsize=6.5, color='#666666')
    ax.set_xlabel('T [K]'); ax.set_ylabel('k [W/m-K]'); ax.set_title('insulation conductivity', fontsize=9)
    ax.legend(fontsize=7)
    ax.axvspan(T_lo, T_hi, color='#F3E0C8', alpha=0.5, lw=0)
    ax = axs[1]
    Te = np.linspace(1200, 3000, 300)
    for bg, col in zip(sorted(P._PANEL_EFF_COEFFS), ('#2F5F9E', '#2E7D32', '#B5520A')):
        ax.plot(Te, [P.panel_efficiency(bg, t) for t in Te], color=col, label=f"{bg} um, no flux")
    q = float(m.cfg['storage']['avg_flux'])
    ax.plot(Te, [P.panel_efficiency(1.24, t, flux=q) for t in Te], color='#2F5F9E', ls='--', label=f"1.24 um, {q:g} W_t/cm2")
    ax.plot(Te, [P.panel_efficiency(1.24, t, flux=2 * q) for t in Te], color='#2F5F9E', ls=':', label=f"1.24 um, {2 * q:g} W_t/cm2")
    ax.set_xlabel('emitter (liner inner face) T [K]'); ax.set_ylabel('efficiency'); ax.set_ylim(0, 0.55)
    ax.set_title('panel_efficiency', fontsize=9)
    ax.legend(fontsize=6.5)
    for a in axs:
        a.tick_params(labelsize=7)
    fig.tight_layout()
    doc.fig(fig, 'Left: insulation conductivity (dots: RGF table points). Right: TPV panel efficiency versus emitter '
                 'temperature for the three bandgaps, and the flux factor for 1.24 um cells (option 1 of section 4.5).',
            name='Figure 7.4')
    rows += [['properties', 'block rho / c_p / k', f"{_f(P.storage_rho(T_lo))} / {_f(P.storage_cp(T_lo))} / "
              f"{_f(P.storage_tcx(T_lo))} (constants)", ref('properties.py', 'def storage_rho')],
             ['properties', 'gr_tcx table', '20-2400 (as coded), flat outside', ref('properties.py', 'def gr_tcx')],
             ['properties', 'ins_tcx table', '0-2500 C, flat outside (2500 C point extrapolated)', ref('properties.py', 'def ins_tcx')],
             ['properties', 'Kirchhoff integral of ins_tcx', 'trapezoid table 150-6000 K, dT 0.25 K',
              ref('axial.py', 'def __init__(self, k_fn=ins_tcx, T_lo=150.0')],
             ['properties', 'w_emis_total clip', '200-3100 K', ref('properties.py', 'def w_emis_total')],
             ['properties', 'panel_efficiency', 'no clamp; bandgap must be 1.24 / 1.38 / 1.55', ref('properties.py', 'def panel_efficiency')]]
    return rows


# ==========================================================================
# Appendix A
# ==========================================================================
def alternatives(doc, ctx):
    doc.h2('Geometry, conduction and property options (sections 3, 4.1, 4.5, 7)')
    doc.h3('Local per-segment radiation (radiation.axial: false)')
    doc.p("This was the original model. Each block ring exchanges radiation only with the stick step directly "
          "beside it, using the formulas for two infinitely long coaxial cylinders. The shade fraction is found "
          "with a root solver (brentq) on the total cell flux "
          f"({ref('tinless.py', 'def _step_calc')}, {ref('tinless.py', 'def _compute_f_shade')}). Because each "
          "block ring must line up with one stick step, it needs block_height == L and stops with an error "
          f"(NotImplementedError) otherwise ({ref('tinless.py', 'local per-segment radiation needs one block ring')}). "
          "The block rings all have height L / n. Block conduction uses the same update_temps, but the wall flux "
          "is explicit (no dQ/dT_w term). In its liner calculation, the liner inner-face temperature is not "
          f"allowed below 400 K ({ref('tinless.py', 'T_liner_in   = max(T_liner_out - Q_in * R_cond_liner, 400.0)')}).")
    doc.h3('Porous shade and other cavity sizes')
    doc.p("With shade.model: porous, the cavity radius is r_in = (1 + sqrt2) r_liner + 0.01 m "
          f"({ref('build.py', 'r_in = (1.0 + np.sqrt(2)) * (2 * liner_side_len / np.pi) + 0.01')}). The shade is an "
          "octagon sized by liner_to_shade_perimeter_ratio (at least 1 + sqrt2/2). Its shade fraction f runs "
          "from f_min = 8 t / perimeter (fully open) to f_max = 1 - 8 gap / perimeter (fully closed). Without a "
          "shade, r_in = powerstick.area_ratio x r_ps.")
    doc.h3('Liner material options')
    doc.bl([
        "tac (tantalum carbide): the inner face uses the TaC spectral fit (section 7.6, clipped to [0, 1]); the "
        "outer face is graphite; wall k = gr_tcx. A warning is raised if the bandgap is not 1.24 um.",
        "zrc (zirconium carbide): the inner face uses the ZrC spectral fit (Shabalin); otherwise as tac.",
        f"grafoil (flexible graphite foil): gray, eps = {_grafoil()['eps']} on both faces, "
        f"k = {_grafoil()['k']} W/m-K through the wall (typical 0.5 mm walls, CFC (carbon-fiber composite) floor). "
        "Constant properties, from LINER_GRAY.",
        "tungsten_foil: a W foil between the TaC face and the stick (spectral W emissivity table). Supported only "
        "by the local model; the axial model stops with an error (NotImplementedError).",
        "liner_bool: false: no liner. The axial model requires a liner.",
    ])
    doc.h3('Temperature-dependent block properties')
    doc.p("storage_cp and storage_tcx contain tables that aren't used. Switching them back on would need two "
          "changes: one conductivity per face between nodes, so that energy is conserved (section 4.1), and "
          "tracking enthalpy rather than temperature, so the energy accounting stays consistent when c_p varies "
          "with T.")


def _grafoil():
    from .properties import LINER_GRAY
    return LINER_GRAY.get('grafoil', {'eps': '?', 'k': '?'})
