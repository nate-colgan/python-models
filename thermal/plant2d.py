"""
2-D plan-view (x-y) transient of a WHOLE small plant (the Pilot): every stick and heater of the layout,
the graphite filling the convex outline of their lattice cells, the Thermax in the rest of the hot-zone
circle and in the side wall,
and the shell to ambient. Shows what the periodic cell of thermal/plan2d.py cannot: the edge effects,
i.e. how the outer sticks and heaters run against the center ones. Run once on the optimum's detailed
full cycle (cycle.run_cycle result); meant for small plants (a 25 MW plant is ~10^6 cells: use
plan2d's periodic cell there).

Model
  Domain   the cluster of the layout (layout.plan: N_ps sticks + N_h heaters at spacing d, centerd),
           out to the tank's insulation outer radius (tank geometry r_o). Uniform grid of dx.
  Material graphite = the convex outline of the cavity sites' lattice cells (layout.graphite_outline: an
           octagon for the small checkerboard clusters) less the cavities: what the tank model counts as
           storage graphite (constant rho, cp, k as the 1-D model). Thermax everywhere else inside r_o (the rest of the
           hot-zone circle and the side wall): rho and cp from the tank YAML (thermax.rho / .cp, cp default
           2000 J/kgK), k(T) = properties.
           thermax_tcx, updated every refactor_h (lagged). Shell: convection + radiation to T_amb
           (tank.shell h_out, emissivity), through a half cell of Thermax.
  Slice    depth-averaged over the block height H (as plan2d): heat per m of height. Roof and floor
           losses: the tank model's per-area loss q_top(T) + q_bot(T) (tank.CellLossSink) at each cell's
           own temperature, over the hot-zone circle (the cavities' share drawn from the graphite).
           The side wall and its insulation are in the slice; the roof-side and floor-side edges
           (tank Q_edge) are not.
  Sticks   each stick has its own shade controller. Its heat draw is the 1-D stick model's (the vane
           model sim.axial_model of the cycle's stick cell) as a function of its cavity's mean wall
           temperature: the setpoint heat while the shades can hold the target flux, the fully-open
           heat below that (stick_response: tabulated at uniform wall temperatures, offset to the 1-D
           run's height-mean wall at the same shade position and scaled to its setpoint heat), looked up
           at the cavity's emitter temperature T_em = (sum ell F T_s^4 / sum ell F)^(1/4): the uniform wall
           temperature that sends the shade octagon (one temperature, like the liner: uniform) the same
           radiation as the actual perimeter distribution of wall SURFACE temperatures T_s (each wall
           cell's center temperature corrected by its face's heat flow over the half cell). DC power and
           cell flux from the same table. All sticks in for the 1-D discharge time. The heat leaves each
           wall face by radiation to the octagon: sigma kappa ell F (T_s^4 - T_b^4) (view factors, as
           plan2d), so hot faces and face centers give more.
  Heaters  each heater runs at the cycle's heater power (the element temperature limit permitting:
           sigma kappa sum ell F (T_el,max^4 - T_wall^4)) until the mean of the graphite nearest to it
           reaches the 1-D charge's end temperature T_max; it comes back on below that by hyst_K while
           the charge lasts. The charge ends when every heater is off (or at charge_cap x the 1-D charge
           time); the hold fills the rest of the cycle.
  Cavity radiation, view factors and the implied body temperatures: as plan2d.
  Cycle    from the 1-D discharge start (graphite uniform at T_max, the Thermax at its steady profile
           for the mid-swing temperature), a discharge, then n_cycles x (charge, hold, discharge);
           results from the last cycle.

Not modeled: axial variation (depth-averaged), the roof / floor edges, the 2-D field's effect on the
stick model beyond its mean wall temperature, heater-lead heat, wear (clean cells).
"""
import math
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import layout as LY
from . import plan2d as P2
from .properties import (storage_rho, storage_cp, storage_tcx, graphite_emissivity, thermax_tcx,
                         THERMAX_K0, THERMAX_B, thermax_k_mult)

SIGMA = 5.670374419e-8
C2K = 273.15
MAX_STICKS = 60                 # above this the grid gets large: use plan2d's periodic cell
MAX_CELLS = 120_000             # grid cells inside the insulation outer radius; the Pilot at 50 mm is ~50k.
                                # A 25 MW plant (hot zone ~35 m across) at 50 mm is ~400k: hours per run


class PlantTooLarge(ValueError):
    """The whole-plant grid would be too large to run in reasonable time (see MAX_CELLS, MAX_STICKS)."""


# --------------------------------------------------------------------------
# stick response from the 1-D stick model
# --------------------------------------------------------------------------
def stick_response(m, T_C):
    """Heat drawn from the block by one stick with its shades controlling to the flux target (fully open
    when the target cannot be held), at a uniform cavity wall temperature T [C] over the block height,
    from the cycle's stick model (m.sim.axial_model, VaneHybridRadiation). -> dict of arrays per T:
    Q_block [W], Q_cell [W] (absorbed by the active cells), P_elec [W] (DC), s (0 closed .. 2 open)."""
    from .cells import electric_power
    ax = m.sim.axial_model
    nA = int(m.storage.num_ax_segments)
    out = {k: [] for k in ('Q_block', 'Q_cell', 'P_elec', 's')}
    for T in np.asarray(T_C, float):
        sol = ax.solve(np.full(nA, T + C2K), control=True)
        qc = np.asarray(sol['Q_cell'], float)
        P = electric_power(m.sim, ax.liner, qc, sol['T_liner_in'], sol['T_liner_out'], ax.A_cell_cm2_seg)
        out['Q_block'].append(float(np.sum(sol['Q_block'])))
        out['Q_cell'].append(float(qc.sum()))
        out['P_elec'].append(float(np.sum(P)))
        out['s'].append(float(sol['s']))
    res = {k: np.asarray(v) for k, v in out.items()}
    res['T_C'] = np.asarray(T_C, float)
    res['A_cell_cm2'] = float(ax.A_cell_cm2)
    return res


def _calibrate(tab, rd):
    """Shift / scale of the stick table against the 1-D discharge (block-height mean wall temperature).
    Offset [K]: at the 1-D run's last step with the shades still controlling (between closed and open:
    shade position s = 2 (1 - f_shade)), the table's wall temperature for the same s is offset to the
    1-D mean wall temperature (the 1-D wall is not uniform over the height, the table's is). Scale: the
    1-D block heat over the table's while the shades control. -> (offset_K, scale, info)"""
    T, Q, s = tab['T_C'], tab['Q_block'], tab['s']
    ctrl_t = (s > 1e-6) & (s < 2.0 - 1e-6)
    on = np.asarray(rd.get('ps_active', np.ones(len(rd['time']))), bool)
    fs = np.asarray(rd.get('f_shade', np.ones(len(rd['time']))), float)
    Tw = P2._wall_series(rd)
    ctrl_1d = on & (fs > 1e-3) & (fs < 1.0 - 1e-3)
    off_K, T_1d, T_tab, s_1d = 0.0, np.nan, np.nan, np.nan
    if len(Tw) == len(fs) and ctrl_1d.any() and ctrl_t.sum() >= 2:
        i = int(np.nonzero(ctrl_1d)[0][-1])
        s_1d = 2.0 * (1.0 - fs[i])
        o = np.argsort(s[ctrl_t])
        T_tab = float(np.interp(s_1d, s[ctrl_t][o], T[ctrl_t][o]))
        T_1d = float(Tw[i]) - C2K
        off_K = T_1d - T_tab
    Qr = np.asarray(rd['Q_rad'], float)
    Q_1d = float(np.median(Qr[ctrl_1d])) if ctrl_1d.any() else np.nan
    Q_tab = float(np.median(Q[ctrl_t])) if ctrl_t.any() else np.nan
    scale = Q_1d / Q_tab if np.isfinite(Q_1d) and np.isfinite(Q_tab) and Q_tab > 0 else 1.0
    return off_K, scale, dict(T_wall_1d_C=T_1d, T_wall_table_C=T_tab, s_at=s_1d, Q_set_1d=Q_1d, Q_set_table=Q_tab,
                              s_end_1d=float(2.0 * (1.0 - fs[on][-1])) if on.any() else np.nan)


# --------------------------------------------------------------------------
# grid
# --------------------------------------------------------------------------
def build_plant_grid(lay, d, S_cav, S_hcav, rot, R_hot, R_o, dx, l_oct=None, r_heater=None, hcav_ab=None, hrot=0.0,
                     legs=None):
    """Grid of the whole plant: cavities (square, turned rot), graphite (inside layout.graphite_outline, less
    the cavities), Thermax (the rest inside R_o). Hairpin heater: hcav_ab = (a, b) rectangular heater cavities
    turned rot + hrot, legs = dict(r, pitch) the two leg circles (as plan2d.build_grid). -> dict like
    plan2d.build_grid plus mat (graphite / thermax per unknown), r (radius per unknown), outer [(cell, ell)]
    boundary faces, region (nearest heater per graphite unknown, -1 for Thermax), sites."""
    from scipy.spatial import cKDTree
    st = np.asarray(lay['sticks'], float) * d
    he = np.asarray(lay['heaters'], float) * d
    sites = np.vstack([st, he])
    Lh = R_o + 2 * dx
    nx = int(math.ceil(2 * Lh / dx))
    h = 2 * Lh / nx
    x = -Lh + (np.arange(nx) + 0.5) * h
    X, Y = np.meshgrid(x, x)
    R = np.hypot(X, Y)
    hx = {} if hcav_ab is None else dict(a=float(hcav_ab[0]), b=float(hcav_ab[1]), rot=float(rot) + float(hrot))
    cavities = [dict(kind='stick', c=c, rot=float(rot), side=float(S_cav), n=i) for i, c in enumerate(st)] + \
               [dict(dict(kind='heater', c=c, rot=float(rot), side=float(S_hcav), n=i), **hx) for i, c in enumerate(he)]
    cav_id = -np.ones(X.shape, int)
    for k, cav in enumerate(cavities):
        if 'a' in cav:
            cav_id[P2._in_rect(X, Y, cav['c'], cav['a'], cav['b'], cav['rot'])] = k
        else:
            cav_id[P2._in_square(X, Y, cav['c'], cav['side'], rot)] = k
    leg_off = ([P2._rotm(float(rot) + float(hrot)) @ np.array([s * 0.5 * float(legs['pitch']), 0.0]) for s in (1, -1)]
               if legs else None)
    from matplotlib.path import Path
    outline = LY.graphite_outline(lay) * d
    inside = Path(outline).contains_points(np.column_stack([X.ravel(), Y.ravel()]), radius=1e-9).reshape(X.shape)
    graphite = inside & (cav_id < 0)
    thermax = ~inside & (cav_id < 0) & (R <= R_o)
    solid = graphite | thermax
    idx = -np.ones(X.shape, int)
    idx[solid] = np.arange(int(solid.sum()))
    oct0 = P2.octagon(l_oct, rot) if l_oct else None
    walls = {k: {} for k in range(len(cavities))}
    outer = {}
    for (di, dj), flen in (((0, 1), h), ((0, -1), h), ((1, 0), h), ((-1, 0), h)):
        nb = np.roll(np.roll(cav_id, -di, axis=0), -dj, axis=1)
        nsol = np.roll(np.roll(solid, -di, axis=0), -dj, axis=1)
        for i, jj in zip(*np.nonzero(solid & (nb >= 0))):
            k = int(nb[i, jj])
            cav = cavities[k]
            px, py = x[jj] + dj * h / 2, x[i] + di * h / 2
            ng = (P2._normal_rect(px, py, cav['c'], cav['a'], cav['b'], cav['rot']) if 'a' in cav
                  else P2._normal(px, py, cav['c'], rot))
            ell = flen / (abs(ng[0]) + abs(ng[1]))
            if cav['kind'] == 'stick':
                body = ('poly', oct0 + cav['c']) if oct0 is not None else None
            elif legs:                                               # hairpin: the two legs
                body = ('circles', [(cav['c'] + o, legs['r']) for o in leg_off])
            else:
                body = ('circle', cav['c'], r_heater) if r_heater else None
            F = P2.view_factor(np.array([px, py]), -np.array(ng), body) if body else 0.0
            w = walls[k].setdefault(int(idx[i, jj]), [0.0, 0.0])
            w[0] += ell
            w[1] += ell * F
        for i, jj in zip(*np.nonzero(solid & ~nsol & (nb < 0))):   # outer boundary faces (shell)
            px, py = x[jj] + dj * h / 2, x[i] + di * h / 2
            r = math.hypot(px, py)
            ng = (px / r, py / r)
            outer[int(idx[i, jj])] = outer.get(int(idx[i, jj]), 0.0) + flen / (abs(ng[0]) + abs(ng[1]))
    g_idx = idx[graphite]
    region = -np.ones(int(solid.sum()), int)
    _, jr = cKDTree(he).query(np.column_stack([X[graphite], Y[graphite]]))
    region[g_idx] = jr
    return dict(x=x, y=x, dx=h, dy=h, Lx=2 * Lh, Ly=2 * Lh, x0=-Lh, solid=solid, idx=idx, cav_id=cav_id, outline=outline,
                cavities=cavities, walls=walls, mat=np.where(graphite[solid], 'graphite', 'thermax'),
                r=R[solid], outer=outer, region=region, sticks=st, heaters=he, S_cav=S_cav, S_hcav=S_hcav,
                rot=rot, d=d, R_hot=R_hot, R_o=R_o, l_oct=l_oct, r_heater=r_heater, pattern=lay['pattern'],
                hcav_ab=hcav_ab, hrot=hrot, legs=legs)


def _conduction(g, kc):
    """Conduction matrix with a conductivity per unknown (harmonic mean across each face)."""
    idx = g['idx']
    n = int(g['solid'].sum())
    rows, cols, vals = [], [], []
    for axis in (0, 1):
        nb = np.roll(idx, -1, axis=axis)
        m = (idx >= 0) & (nb >= 0)
        a, b = idx[m], nb[m]
        G = 2.0 * kc[a] * kc[b] / (kc[a] + kc[b])                  # dy / dx = 1
        rows += [a, b, a, b]
        cols += [a, b, b, a]
        vals += [G, G, -G, -G]
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def _thermax_profile(r, r_i, r_o, T_i_C, h, T_amb_C):
    """Steady radial temperature [C] in a Thermax wall from T_i at r_i to a convective outer face at r_o
    (exact for k = K0 exp(B T): Kirchhoff potential linear in ln r)."""
    from scipy.optimize import brentq
    K0 = THERMAX_K0 * thermax_k_mult()                  # sensitivity override (properties.apply_overrides)
    phi = lambda T: K0 / THERMAX_B * np.exp(THERMAX_B * np.asarray(T, float))
    ln = math.log(r_o / r_i)
    Ts = brentq(lambda Ts: (phi(T_i_C) - phi(Ts)) / ln - r_o * h * (Ts - T_amb_C), T_amb_C, T_i_C)
    p = phi(T_i_C) - (phi(T_i_C) - phi(Ts)) * np.log(np.clip(r, r_i, r_o) / r_i) / ln
    return np.log(p * THERMAX_B / K0) / THERMAX_B


# --------------------------------------------------------------------------
# solver
# --------------------------------------------------------------------------
def size_check(res, dx):
    """Grid size of the whole-plant model of the cycle `res` at grid cell dx [m] -> (estimated cell count,
    reason it is too large or None). The run time grows with the cell count (every step is a sparse solve)
    and with the number of cavities."""
    hz, geo = res.tank.hz, res.tank.geo
    lay = hz.cluster or LY.plan(hz.layout, hz.N_ps)
    R = float(geo.r_o) + 2 * dx
    n_est = int(math.pi * R ** 2 / dx ** 2)
    if lay['N'] <= MAX_STICKS and n_est <= MAX_CELLS:
        return n_est, None
    dx_fit = R * math.sqrt(math.pi / MAX_CELLS)
    return n_est, (f"whole-plant 2-D model skipped: {lay['N']} sticks + {len(lay['heaters'])} heaters, plant "
                   f"{2 * float(geo.r_o):.1f} m across -> ~{n_est:,} grid cells at {dx * 1e3:.0f} mm (limits "
                   f"{MAX_STICKS} sticks, {MAX_CELLS:,} cells). Use a grid cell >= {dx_fit * 1e3:.0f} mm, "
                   f"plan2d.run_plan2d (periodic cell), or force=True")


def run_plant2d(res, dx=0.05, dt=600.0, n_cycles=3, rot=None, cp_ins=None, refactor_h=6.0, hyst_K=2.0,
                charge_cap=2.5, n_table=36, cavity_radiation=True, frame_dt_h=None, hold_frame_dt_h=1.0, verbose=True,
                force=False):
    """2-D transient of the whole plant of the cycle `res` (cycle.run_cycle result; see the module
    docstring). rot: cavity rotation [deg] (None: the layout's, 0 or 45). frame_dt_h: keep the field every
    frame_dt_h hours of the last cycle (animate), every hold_frame_dt_h hours during the hold. -> dict(grid, info, series, sticks, heaters, snapshots,
    metrics, frames)"""
    t_run = time.perf_counter()
    m, hm, tank = res.m, res.hm, res.tank
    hz, geo, c = tank.hz, tank.geo, tank.cfg
    pattern = hz.layout
    lay = hz.cluster or LY.plan(pattern, hz.N_ps)
    n_est, why = size_check(res, dx)
    if why and not force:
        raise PlantTooLarge(why)
    if verbose:
        print(f"plant2d: ~{n_est:,} grid cells at {dx * 1e3:.0f} mm, {lay['N']} sticks, "
              f"{n_cycles} x {res.cycle_hr:.0f} h cycles ...", flush=True)
    H = float(m.H_block)
    S_cav, S_h = LY.square_side(m.r_in), LY.square_side(hm.r_in)
    el = hm.element
    if el.get('type') == 'hairpin':                  # rectangular heater cavities with two legs (plan2d)
        from .heater import cavity as heater_cavity
        hcav = heater_cavity(el, hm.r_in)
        hcav_ab, S_h = (hcav['a'], hcav['b']), max(hcav['a'], hcav['b'])
        d = LY.spacing(pattern, float(m.r_out), float(m.r_in), hcav['A'])
        rot_l, hrot, _ = LY.webs_rect(pattern, S_cav, hcav['a'], hcav['b'], d)
        rot0 = rot_l if rot is None else float(rot)
        legs = dict(r=0.5 * float(el['D']), pitch=float(el['pitch']))
    else:
        hcav_ab, hrot, legs = None, 0.0, None
        d = LY.spacing(pattern, float(m.r_out), float(m.r_in), S_h ** 2)
        rot0 = LY.webs(pattern, S_cav, S_h, d)[0] if rot is None else float(rot)
    if frame_dt_h:
        dt = frame_dt_h * 3600.0 / math.ceil(frame_dt_h * 3600.0 / dt)
    rd, rc = res.r_dis, res.r_chg
    T0 = float(np.asarray(rd['T_avg'])[0])                     # K, discharge start (uniform T_max)
    T_target = res.T_max_C + C2K                               # charge end: the 1-D heater cell's
    T_ref = 0.5 * ((res.T_max_C + C2K) + (res.T_min_C + C2K))
    mat = m.storage.mat                                        # storage medium (constant at T_ref)
    rho, cp, kg = float(mat.rho(T_ref)), float(mat.cp(T_ref)), float(mat.k(T_ref))
    rho_ins = float(c['thermax']['rho'])
    cp_ins = float(cp_ins or c['thermax'].get('cp') or 2000.0)          # J/kgK (Nate: 2000, as graphite)
    t_dis = res.t_discharge_hr * 3600
    cycle_s = res.cycle_hr * 3600
    T_amb = float(c['T_amb'])
    sh = c['shell']
    h_out = float(sh['h_out']) + 4 * float(sh['emissivity']) * SIGMA * (T_amb + C2K + 25.0) ** 3

    # stick response (1-D stick model), calibrated to the 1-D discharge
    T_tab = np.linspace(res.T_min_C - 300.0, res.T_max_C + 60.0, n_table)
    tab = stick_response(m, T_tab)
    off_K, f_q, cal = _calibrate(tab, rd)

    def stick_at(Tw_C):
        Tq = np.asarray(Tw_C) - off_K
        return {k: np.interp(Tq, T_tab, tab[k]) * (f_q if k == 'Q_block' else 1.0)
                for k in ('Q_block', 'Q_cell', 'P_elec', 's')}

    # roof + floor loss per hot-zone area at a cell's temperature
    from . import tank as tk
    sink = tk.CellLossSink.from_system(hz, geo, tank.cols, c, max(T_amb + 150.0, 300.0), res.T_max_C + 100.0, n=30)
    q_rf = lambda T_C: np.interp(T_C, sink.T_C, sink.q_top + sink.q_bot)          # W/m2

    g = build_plant_grid(lay, d, S_cav, S_h, rot0, hz.D_hot / 2, float(geo.r_o), dx,
                         l_oct=float(getattr(m, 'shade_side_len', 0.0) or 0.0) / (1.0 + math.sqrt(2.0)) or None,
                         r_heater=None if legs else float(hm.r_heater), hcav_ab=hcav_ab, hrot=hrot, legs=legs)
    n = int(g['solid'].sum())
    A = g['dx'] ** 2
    is_g = g['mat'] == 'graphite'
    in_hot = g['r'] <= hz.D_hot / 2
    rc_cell = np.where(is_g, rho * cp, rho_ins * cp_ins) * A                     # J/K per m height
    # roof / floor: over the hot-zone circle; the cavities' plan area drawn from the graphite
    A_cav = sum(cav['a'] * cav['b'] if 'a' in cav else cav['side'] ** 2 for cav in g['cavities'])
    w_rf = np.where(in_hot, A, 0.0)
    w_rf[is_g] *= 1.0 + A_cav / max(float(np.sum(A * (is_g & in_hot))), 1e-9)
    oi = np.fromiter(g['outer'].keys(), int)
    oell = np.fromiter(g['outer'].values(), float)

    gray = graphite_emissivity(res.cfg).gray                          # graphite_emissivity.gray
    eps = float(gray(T_ref))
    h0 = 4.0 * eps * SIGMA * T_ref ** 3 if cavity_radiation else 0.0
    kap_s = eps * float(res.cfg.get('shade', {}).get('surface_emissivity', 0.9) or 0.9)
    eps_el = res.cfg['heater'].get('emissivity')                       # None: graphite gray model
    kap_h = eps * (float(gray(T_ref)) if eps_el is None else float(eps_el))
    T_el_max = float(res.cfg['heater']['max_temperature'])
    P_h = float(hm.heater.max_power)
    inner = {'discharge': {'stick': True}, 'charge': {'heater': True}, 'hold': {}}
    R = {ph: P2._radiation(g, h0, inner[ph]) for ph in inner}
    parts = {kind: [(k, *P2._arrays(g, k)) for k, cav in enumerate(g['cavities']) if cav['kind'] == kind]
             for kind in ('stick', 'heater')}
    n_s, n_h = len(parts['stick']), len(parts['heater'])
    reg = g['region']
    reg_cnt = np.bincount(reg[reg >= 0], minlength=n_h).astype(float)

    # initial field
    T = np.full(n, T0)
    th = ~is_g
    T_mid_C = T_ref - C2K
    side = th & ~in_hot
    T[th & in_hot] = T_ref
    T[side] = _thermax_profile(g['r'][side], hz.D_hot / 2, float(geo.r_o), T_mid_C, h_out, T_amb) + C2K

    cache = dict(ver=-1, lu={}, B=None)

    def k_cells():
        return np.where(is_g, kg, thermax_tcx(T))

    def refresh():
        kc = k_cells()
        K = _conduction(g, kc)
        Gb = np.zeros(n)
        Gb[oi] = 1.0 / (1.0 / (h_out * oell) + (g['dx'] / 2) / (kc[oi] * oell))
        cache.update(K=K, Gb=Gb, ver=cache['ver'] + 1, lu={})

    def solver(phase, h):
        key = (phase, round(h, 6))
        if key not in cache['lu']:
            M = sp.diags(rc_cell / h + cache['Gb']) + cache['K'] + R[phase]
            cache['lu'][key] = splu(M.tocsc())
        return cache['lu'][key]

    # records
    rec = dict(t_h=[], phase=[], mean=[], min=[], max=[], T_ins_out=[], Q_side=[], Q_rf=[],
               Q_stick=[], P_stick=[], flux=[], s=[], T_em=[], dT_perim=[], P_heater=[], T_el=[], T_reg=[],
               T_wall_h=[])
    clock = [0.0]
    snaps, notes = {}, []
    fr = dict(on=False, next=0.0, t0=0.0, t_h=[], phase=[], fields=[])

    def field(dtype=float):
        F = np.full(g['solid'].shape, np.nan, dtype)
        F[g['solid']] = T - C2K
        return F

    Ts_store = {}                         # (kind, cavity #) -> wall surface temperatures [K] of the last draw

    def surf(kind, j, ii):
        """Wall surface temperatures [K] of a cavity: from its last radiation exchange (draw), else the cells'."""
        v = Ts_store.get((kind, j))
        return v if v is not None else T[ii]

    def surface_draw(kind, j, ii, ell, ellF, kappa, target=None, X=None):
        """Quasi-steady wall surface of one cavity: per face, conduction from the cell center over the half cell
        equals the radiation exchange with the inner body, G (T_s - T_c) = sigma kappa ell F (X - T_s^4)
        (G = k ell / (dx / 2)), with X = T_body^4 given, or found so the faces together take `target` [W/m]
        into the wall (negative: out of it). -> (heat into each wall cell [W/m], T_s [K], T_body [K])"""
        Tc = T[ii]
        G = kg * ell / (0.5 * g['dx'])
        a = SIGMA * kappa * ellF
        Ts = surf(kind, j, ii).copy()

        def ts_of(X_, Ts_):
            for _ in range(8):                       # Newton per face (monotone in T_s)
                Ts_ = Ts_ - (G * (Ts_ - Tc) - a * (X_ - Ts_ ** 4)) / (G + 4.0 * a * Ts_ ** 3)
            return Ts_
        if X is None:
            X = max((float(target) + float(a @ Tc ** 4)) / float(a.sum()), 0.0)   # start: no surface drop
            for _ in range(30):                      # Newton on X: sum of the faces' heat = target
                Ts = ts_of(X, Ts)
                S = float(G @ (Ts - Tc))
                if abs(S - target) <= 1e-7 * max(abs(target), 1.0):
                    break
                X_new = X - (S - target) / float(G @ (a / (G + 4.0 * a * Ts ** 3)))
                if X_new <= 0.0:                     # more than a 0 K body can take: the most there is
                    X = 0.0
                    Ts = ts_of(X, Ts)
                    break
                X = X_new
        else:
            Ts = ts_of(X, Ts)
        Ts_store[(kind, j)] = Ts
        return G * (Ts - Tc), Ts, X ** 0.25

    def emitter(kind):
        """Per cavity: emitter temperature [K] (view-weighted T^4 mean of the wall SURFACE: the uniform wall
        that radiates the same to the inner body) and the surface temperature spread over the faces that see
        the body [K]."""
        Te, sp_ = [], []
        for j, (k, ii, ell, ellF) in enumerate(parts[kind]):
            Ts = surf(kind, j, ii)
            w = ellF if ellF.sum() > 0 else ell
            Te.append((float(w @ Ts ** 4) / float(w.sum())) ** 0.25)
            vis = w > 0
            sp_.append(float(Ts[vis].max() - Ts[vis].min()))
        return np.array(Te), np.array(sp_)

    def wall_means(kind):
        return np.array([float(ell @ surf(kind, j, ii)) / float(ell.sum()) for j, (k, ii, ell, ellF) in enumerate(parts[kind])])

    def draw(kind, Q, kappa, into_wall):
        """Heat into the cells [W/m] for per-cavity draws Q [W/m] (positive) through the quasi-steady wall
        surface; implied body T [K] per cavity."""
        q = np.zeros(n)
        Tb = np.full(len(Q), np.nan)
        for j, (k, ii, ell, ellF) in enumerate(parts[kind]):
            if Q[j] == 0:
                Ts_store.pop((kind, j), None)
                continue
            if ellF.sum() <= 0:
                q[ii] += (1 if into_wall else -1) * Q[j] * ell / ell.sum()
                continue
            qj, _, Tb[j] = surface_draw(kind, j, ii, ell, ellF, kappa, target=Q[j] if into_wall else -Q[j])
            q[ii] += qj
        return q, Tb

    def record(phase, st=None, ht=None):
        rec['t_h'].append(clock[0] / 3600)
        rec['phase'].append(phase)
        Tg = T[is_g]
        rec['mean'].append(Tg.mean() - C2K); rec['min'].append(Tg.min() - C2K); rec['max'].append(Tg.max() - C2K)
        rec['T_ins_out'].append(float(np.mean(T[oi])) - C2K)
        rec['Q_side'].append(float(cache['Gb'][oi] @ (T[oi] - (T_amb + C2K))) * H)
        rec['Q_rf'].append(float(w_rf @ q_rf(T - C2K)))
        z_s, z_h = np.zeros(n_s), np.zeros(n_h)
        st = st or dict(Q=z_s, P=z_s, flux=z_s, s=np.full(n_s, np.nan))
        ht = ht or dict(P=z_h, T_el=np.full(n_h, np.nan))
        rec['Q_stick'].append(st['Q']); rec['P_stick'].append(st['P']); rec['flux'].append(st['flux'])
        Te, sp_ = emitter('stick')
        rec['s'].append(st['s']); rec['T_em'].append(Te - C2K); rec['dT_perim'].append(sp_)
        rec['P_heater'].append(ht['P']); rec['T_el'].append(ht['T_el'] - C2K)
        rec['T_reg'].append(np.bincount(reg[reg >= 0], weights=T[reg >= 0], minlength=n_h) / reg_cnt - C2K)
        rec['T_wall_h'].append(wall_means('heater') - C2K)
        if fr['on'] and (clock[0] - fr['t0'] >= fr['next'] - 1e-6 or (phase != fr.get('last') and phase != 'hold')):
            fr['t_h'].append((clock[0] - fr['t0']) / 3600)          # every frame_dt_h; the hold every hold_frame_dt_h
            fr['phase'].append(phase)
            fr['fields'].append(field(np.float32))
            fr['next'] = clock[0] - fr['t0'] + (max(hold_frame_dt_h, frame_dt_h) if phase == 'hold' else frame_dt_h) * 3600
        fr['last'] = phase

    last_ref = [0.0]

    def advance(phase, q, h, st=None, ht=None):
        nonlocal T
        if clock[0] - last_ref[0] >= refactor_h * 3600 - 1e-6:
            refresh()
            last_ref[0] = clock[0]
        loss = w_rf * q_rf(T - C2K) / H                                   # W/m roof + floor
        rhs = rc_cell / h * T + q - loss + cache['Gb'] * (T_amb + C2K)
        T = solver(phase, h).solve(rhs)
        if not np.isfinite(T).all():
            raise FloatingPointError(f"plant2d: non-finite temperatures in the {phase} at {clock[0] / 3600:.2f} h")
        clock[0] += h
        record(phase, st, ht)

    def discharge():
        Ts_store.clear()
        t = 0.0
        while t < t_dis - 1e-6:
            h = min(dt, t_dis - t)
            r_ = stick_at(emitter('stick')[0] - C2K)
            q, _ = draw('stick', r_['Q_block'] / H, kap_s, False)
            st = dict(Q=r_['Q_block'], P=r_['P_elec'], flux=r_['Q_cell'] / tab['A_cell_cm2'], s=r_['s'])
            advance('discharge', q, h, st=st)
            t += h

    def charge():
        Ts_store.clear()
        t, on = 0.0, np.ones(n_h, bool)
        t_end = charge_cap * res.t_charge_hr * 3600
        while t < t_end - 1e-6:
            Tr = np.bincount(reg[reg >= 0], weights=T[reg >= 0], minlength=n_h) / reg_cnt
            on = np.where(on, Tr < T_target, Tr < T_target - hyst_K)
            if not on.any():
                break
            P_lim = np.array([float(surface_draw('heater', j, ii, ell, ellF, kap_h, X=T_el_max ** 4)[0].sum()) * H
                              for j, (k, ii, ell, ellF) in enumerate(parts['heater'])])   # element at its limit [W]
            P = np.where(on, np.minimum(P_h, P_lim), 0.0)
            q, Tb = draw('heater', P / H, kap_h, True)
            h = min(dt, t_end - t)
            advance('charge', q, h, ht=dict(P=P, T_el=Tb))
            t += h
        if t >= t_end - 1e-6:
            notes.append(f"charge stopped at the cap {t / 3600:.1f} h with {int(on.sum())} heater(s) still on")
        return t

    def hold(t_hold):
        Ts_store.clear()
        t = 0.0
        while t < t_hold - 1e-6:
            h = min(dt, t_hold - t)
            advance('hold', np.zeros(n), h)
            t += h

    refresh()
    record('start')
    discharge()
    i_cycle, t_ch_last, t_dis0 = 0, np.nan, 0.0
    for cyc in range(n_cycles):
        last = cyc == n_cycles - 1
        if last:
            i_cycle = len(rec['t_h'])
            fr.update(on=bool(frame_dt_h), next=0.0, t0=clock[0])
            if fr['on']:
                fr['t_h'].append(0.0); fr['phase'].append('charge'); fr['fields'].append(field(np.float32))
                fr['next'] = frame_dt_h * 3600
            snaps['start of charge'] = field()
        t_ch = charge()
        if last:
            snaps['end of charge'] = field()
            t_ch_last = t_ch
        t_hold = max(cycle_s - t_ch - t_dis, 0.0)
        if t_hold <= 0:
            notes.append(f"cycle {cyc + 1}: charge {t_ch / 3600:.1f} h + discharge leave no hold")
        hold(t_hold)
        if last:
            snaps['start of discharge'] = field()
            t_dis0 = clock[0] - fr['t0']
        discharge()
        if last:
            snaps['end of discharge'] = field()
        if verbose:
            print(f"  cycle {cyc + 1}/{n_cycles} done ({(time.perf_counter() - t_run) / 60:.1f} min)", flush=True)

    # results: last cycle
    s = {k: (np.asarray(v) if k != 'phase' else v) for k, v in rec.items()}
    lc = slice(i_cycle, None)
    t = s['t_h'][lc] - s['t_h'][i_cycle - 1]
    dth = np.diff(np.concatenate([[s['t_h'][i_cycle - 1]], s['t_h'][lc]]))     # h per step (value at step end)
    ph = np.array(s['phase'][lc])
    dis, chg = ph == 'discharge', ph == 'charge'
    r_st = np.hypot(*g['sticks'].T)
    r_he = np.hypot(*g['heaters'].T)
    E = lambda P, mask: (P[lc][mask] * dth[mask, None]).sum(axis=0) / 1e3                   # kWh
    E_el = E(s['P_stick'], dis)
    E_q = E(s['Q_stick'], dis)
    flux_t = float(np.median(s['flux'][lc][dis][:5])) if dis.any() else np.nan
    t_open = np.array([float(t[dis][np.argmax(s['s'][lc][dis][:, j] >= 2.0 - 1e-6)] - t[dis][0])
                       if (s['s'][lc][dis][:, j] >= 2.0 - 1e-6).any() else np.nan for j in range(n_s)])   # NaN: never
    on_h = (s['P_heater'][lc][chg] > 0)
    E_h = E(s['P_heater'], chg)
    sticks = dict(xy=g['sticks'], r=r_st, E_elec_kWh=E_el, E_heat_kWh=E_q, t_shade_open_h=t_open,
                  flux_min=s['flux'][lc][dis].min(axis=0) if dis.any() else np.full(n_s, np.nan),
                  T_em_end_C=s['T_em'][lc][dis][-1] if dis.any() else np.full(n_s, np.nan),
                  dT_perim_end=s['dT_perim'][lc][dis][-1] if dis.any() else np.full(n_s, np.nan),
                  dT_perim_max=s['dT_perim'][lc][dis].max(axis=0) if dis.any() else np.full(n_s, np.nan),
                  E_elec_1d_kWh=res.stick.E_stick_e / 3.6e6 if getattr(res, 'stick', None) is not None else np.nan)
    heaters = dict(xy=g['heaters'], r=r_he, E_kWh=E_h, t_on_h=(on_h * dth[chg, None]).sum(axis=0),
                   t_off_h=np.array([float(t[chg][np.nonzero(on_h[:, j])[0][-1]] - t[chg][0]) if on_h[:, j].any() else 0.0
                                     for j in range(n_h)]),
                   T_el_max_C=np.nanmax(np.where(on_h, s['T_el'][lc][chg], np.nan), axis=0) if chg.any() else np.full(n_h, np.nan),
                   T_region_end_C=s['T_reg'][lc][chg][-1] if chg.any() else np.full(n_h, np.nan),
                   P_rated_kW=P_h / 1e3)
    E_out = float(E_el.sum()) / 1e3                                                          # MWh DC
    E_1d = n_s * sticks['E_elec_1d_kWh'] / 1e3
    metrics = dict(
        n_cells=n, dx=g['dx'], n_graphite=int(is_g.sum()), graphite_m2=float(is_g.sum() * A),
        graphite_1d_m2=hz.N_ps * math.pi * (m.r_out ** 2 - m.r_in ** 2),
        E_dc_MWh=E_out, E_dc_1d_MWh=E_1d, E_dc_ratio=E_out / E_1d if E_1d else np.nan,
        E_heater_MWh=float(E_h.sum()) / 1e3, t_charge_h=t_ch_last / 3600, t_charge_1d_h=res.t_charge_hr,
        Q_side_mean_kW=float(np.mean(s['Q_side'][lc])) / 1e3,
        Q_side_tank_kW=float(tank.loss_cycle.get('Q_side', np.nan)) / 1e3 if isinstance(tank.loss_cycle, dict) else np.nan,
        E_side_MWh=float((s['Q_side'][lc] * dth).sum()) / 1e6, E_roof_floor_MWh=float((s['Q_rf'][lc] * dth).sum()) / 1e6,
        T_peak=float(s['max'][lc].max()), T_low=float(s['min'][lc].min()),
        dT_max=float((s['max'] - s['min'])[lc].max()),
        flux_target=float(m.avg_flux), flux_start=flux_t, cycle_drift=float(s['mean'][-1] - s['mean'][i_cycle - 1]),
        T_ins_out_mean=float(np.mean(s['T_ins_out'][lc])),
        calibration=dict(offset_K=off_K, scale=f_q, **cal), notes=notes)
    info = dict(pattern=pattern, rot=rot0, d=d, S_cav=S_cav, S_hcav=S_h, heater_cavity_ab=hcav_ab, hrot=hrot, legs=legs,
                H=H, N_ps=n_s, N_h=n_h, R_hot=hz.D_hot / 2,
                R_o=float(geo.r_o), t_side=float(c.get('t_side', np.nan)), rho=rho, cp=cp, k=kg, rho_ins=rho_ins,
                cp_ins=cp_ins, h_out=h_out, T_amb=T_amb, dt=dt, n_cycles=n_cycles, T_target_C=T_target - C2K,
                P_heater_kW=P_h / 1e3, t_dis_h=res.t_discharge_hr, cycle_h=res.cycle_hr, t_dis0_h=t_dis0 / 3600,
                stick_table=tab)
    out = dict(grid=g, info=info, series=s, i_cycle=i_cycle, t_cycle_h=t, sticks=sticks, heaters=heaters,
               snapshots=snaps, metrics=metrics, seconds=time.perf_counter() - t_run)
    if frame_dt_h:
        out['frames'] = dict(t_h=np.asarray(fr['t_h']), phase=fr['phase'], fields=np.asarray(fr['fields']))
    if verbose:
        print(summary(out), flush=True)
    return out


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
def summary(out):
    """Text summary of run_plant2d."""
    i, mt, st, he = out['info'], out['metrics'], out['sticks'], out['heaters']
    r_s = st['r']
    ctr, edge = r_s <= r_s.min() + 1e-6, r_s >= r_s.max() - 1e-6
    rel = st['E_elec_kWh'] / st['E_elec_1d_kWh'] if np.isfinite(st['E_elec_1d_kWh']) else st['E_elec_kWh'] * np.nan
    L = [f"2-D whole plant ({i['pattern']}, {i['N_ps']} sticks + {i['N_h']} heaters, cavities at {i['rot']:g} deg, "
         f"carbon block {mt['graphite_m2']:.1f} m2 in plan (1-D stick cells {mt['graphite_1d_m2']:.1f} m2), Thermax out to "
         f"r {i['R_o']:.2f} m; {mt['n_cells']:,} cells of {mt['dx'] * 1e3:.0f} mm, dt {i['dt']:g} s, {i['n_cycles']} cycles, "
         f"{out['seconds'] / 60:.1f} min)",
         f"  sticks: DC per discharge {st['E_elec_kWh'].min():,.0f}-{st['E_elec_kWh'].max():,.0f} kWh (1-D cell "
         f"{st['E_elec_1d_kWh']:,.0f}); center {np.mean(st['E_elec_kWh'][ctr]):,.0f}, outermost {np.mean(st['E_elec_kWh'][edge]):,.0f} "
         f"kWh ({np.nanmean(rel[edge]) * 100:.1f}% of the 1-D cell); "
         + (f"shades fully open (flux below target) in {int(np.isfinite(st['t_shade_open_h']).sum())} stick(s), from "
            f"{np.nanmin(st['t_shade_open_h']):.1f} h" if np.isfinite(st['t_shade_open_h']).any()
            else "every stick holds the flux target to the end")
         + f"; emitter (cavity wall surface, radiative mean) at the end {np.nanmin(st['T_em_end_C']):.0f}-"
         f"{np.nanmax(st['T_em_end_C']):.0f} C, spread around a cavity up to {np.nanmax(st['dT_perim_max']):.0f} K; min cell flux {np.nanmin(st['flux_min']):.2f} W/cm2 (target "
         f"{mt['flux_target']:.2f})",
         f"  plant DC per cycle {mt['E_dc_MWh']:,.2f} MWh vs {mt['E_dc_1d_MWh']:,.2f} MWh for {i['N_ps']} 1-D cells "
         f"({(mt['E_dc_ratio'] - 1) * 100:+.1f}%)",
         f"  heaters ({i['P_heater_kW']:,.0f} kW rated): energy {he['E_kWh'].min():,.0f}-{he['E_kWh'].max():,.0f} kWh, "
         f"last off {he['t_off_h'].min():.1f}-{he['t_off_h'].max():.1f} h into the charge (1-D charge {mt['t_charge_1d_h']:.1f} h; "
         f"plant charge {mt['t_charge_h']:.1f} h); element max {np.nanmax(he['T_el_max_C']):.0f} C",
         f"  losses per cycle: side {mt['E_side_MWh']:.2f} MWh (mean {mt['Q_side_mean_kW']:.0f} kW), roof + floor "
         f"{mt['E_roof_floor_MWh']:.2f} MWh; shell face {mt['T_ins_out_mean']:.0f} C; graphite {mt['T_low']:.0f}-"
         f"{mt['T_peak']:.0f} C (spread up to {mt['dT_max']:.0f} K); drift over the last cycle {mt['cycle_drift']:+.1f} K",
         f"  stick table (1-D stick model at a uniform wall): offset {mt['calibration']['offset_K']:+.0f} K to the 1-D "
         f"run's mean wall, block heat x {mt['calibration']['scale']:.3f}; the 1-D shades end the discharge "
         f"{mt['calibration']['s_end_1d'] / 2 * 100:.0f}% open"]
    if mt['notes']:
        L.append('  notes: ' + '; '.join(mt['notes']))
    return '\n'.join(L)


def _outline(ax, g, labels=True):
    from matplotlib.patches import Polygon, Circle
    oct0 = P2.octagon(g['l_oct'], g['rot']) if g.get('l_oct') else None
    for cav in g['cavities']:
        P = LY._rect(cav['a'], cav['b'], cav['rot']) if 'a' in cav else LY._square(cav['side'], cav['rot'])
        ax.add_patch(Polygon(P + cav['c'], fc='white', ec='k', lw=.6,
                             ls='-' if cav['kind'] == 'stick' else '--'))
        if cav['kind'] == 'stick' and oct0 is not None:
            ax.add_patch(Polygon(oct0 + cav['c'], fc='#c8d6f0', ec='#3a6fc4', lw=.5))
        elif cav['kind'] == 'heater' and g.get('legs'):                 # hairpin: the two legs
            for s in (1, -1):
                o = P2._rotm(cav['rot']) @ np.array([s * 0.5 * g['legs']['pitch'], 0.0])
                ax.add_patch(Circle(cav['c'] + o, g['legs']['r'], fc='#f2c4bf', ec='#d43c2c', lw=.5))
        elif cav['kind'] == 'heater' and g.get('r_heater'):
            ax.add_patch(Circle(cav['c'], g['r_heater'], fc='#f2c4bf', ec='#d43c2c', lw=.5))
        if labels:
            ax.text(*cav['c'], ('S' if cav['kind'] == 'stick' else 'H') + str(cav['n'] + 1), ha='center', va='center',
                    fontsize=6, color='#1d3f7a' if cav['kind'] == 'stick' else '#8a1c12')
    for r in (g['R_hot'], g['R_o']):
        ax.add_patch(Circle((0, 0), r, fill=False, ec='#666', lw=.6, ls=':'))
    if g.get('outline') is not None:
        ax.add_patch(Polygon(g['outline'], closed=True, fill=False, ec='#bbb', lw=.7, ls='-'))


def plot_maps(out, keys=('end of charge', 'end of discharge')):
    """Temperature maps of the whole plant (last cycle), one color scale."""
    import matplotlib.pyplot as plt
    g = out['grid']
    vals = np.concatenate([out['snapshots'][k][~np.isnan(out['snapshots'][k])] for k in keys])
    fig, axes = plt.subplots(1, len(keys), figsize=(6.2 * len(keys), 5.6), squeeze=False)
    ext = [g['x0'], g['x0'] + g['Lx'], g['x0'], g['x0'] + g['Ly']]
    for ax, key in zip(axes[0], keys):
        F = out['snapshots'][key]
        im = ax.imshow(F, origin='lower', extent=ext, cmap='inferno', vmin=float(vals.min()), vmax=float(vals.max()),
                       interpolation='nearest')
        _outline(ax, g)
        ax.set_aspect('equal')
        Fg = F[g['solid']][g['mat'] == 'graphite']
        ax.set_title(f"{key}: graphite {np.nanmin(Fg):.0f}-{np.nanmax(Fg):.0f} C", fontsize=9)
        ax.set_xlabel('x [m]', fontsize=8); ax.set_ylabel('y [m]', fontsize=8); ax.tick_params(labelsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8, label='T [C]')
    fig.suptitle(f"Whole plant, 2-D plan view: {out['info']['N_ps']} sticks (S, solid) + {out['info']['N_h']} heaters "
                 f"(H, dashed); dotted circles: hot zone and insulation outer face", fontsize=10)
    fig.tight_layout()
    return fig


def plot_series(out):
    """Last cycle, per stick and heater (color = distance from the center): DC power, cell flux and emitter
    temperature (cavity wall surface, view-weighted T^4 mean) through the discharge; heater power and graphite region temperature through the charge."""
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    s, ic, t = out['series'], out['i_cycle'], out['t_cycle_h']
    ph = np.array(s['phase'][ic:])
    dis, chg = ph == 'discharge', ph == 'charge'
    st, he = out['sticks'], out['heaters']
    rmax = max(st['r'].max(), he['r'].max(), 1e-9)
    cmap = cm.viridis
    norm = colors.Normalize(0, rmax)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    td = t[dis] - t[dis][0] if dis.any() else t[dis]
    tc = t[chg] - t[chg][0] if chg.any() else t[chg]
    for j in range(len(st['r'])):
        col = cmap(norm(st['r'][j]))
        axes[0, 0].plot(td, s['P_stick'][ic:][dis][:, j] / 1e3, color=col, lw=1)
        axes[0, 1].plot(td, s['flux'][ic:][dis][:, j], color=col, lw=1)
        axes[0, 2].plot(td, s['T_em'][ic:][dis][:, j], color=col, lw=1)
    for j in range(len(he['r'])):
        col = cmap(norm(he['r'][j]))
        axes[1, 0].plot(tc, s['P_heater'][ic:][chg][:, j] / 1e3, color=col, lw=1)
        axes[1, 1].plot(tc, s['T_reg'][ic:][chg][:, j], color=col, lw=1)
    axes[1, 1].axhline(out['info']['T_target_C'], color='k', ls=':', lw=.8, label='charge target (1-D T_max)')
    axes[1, 2].scatter(st['r'], st['E_elec_kWh'], c='#2f6aa8', s=22, label='sticks: DC per discharge [kWh]')
    axes[1, 2].axhline(st['E_elec_1d_kWh'], color='#2f6aa8', ls=':', lw=.8, label='1-D stick cell')
    ax2 = axes[1, 2].twinx()
    ax2.scatter(he['r'], he['E_kWh'], c='#d43c2c', marker='^', s=22, label='heaters: energy per charge [kWh]')
    labels = [('discharge [h]', 'stick DC power [kW]'), ('discharge [h]', 'cell flux [W/cm2]'),
              ('discharge [h]', 'emitter: cavity wall surface, radiative mean [C]'), ('charge [h]', 'heater power [kW]'),
              ('charge [h]', 'block around the heater (mean) [C]'), ('distance from the plant center [m]', 'kWh')]
    for ax, (xl, yl) in zip(axes.flat, labels):
        ax.set_xlabel(xl, fontsize=8); ax.set_ylabel(yl, fontsize=8); ax.tick_params(labelsize=7); ax.grid(alpha=.3)
    axes[0, 1].axhline(out['metrics']['flux_target'], color='k', ls=':', lw=.8)
    h1, l1 = axes[1, 2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1, 2].legend(h1 + h2, l1 + l2, fontsize=7)
    axes[1, 1].legend(fontsize=7)
    ax2.tick_params(labelsize=7)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.tight_layout(rect=(0, 0, 0.92, 0.95))
    fig.colorbar(sm, cax=fig.add_axes([0.935, 0.15, 0.012, 0.7]), label='distance from the center [m]')
    fig.suptitle('Whole plant, last cycle: every stick (top) and heater (bottom); color = distance from the plant '
                 'center', fontsize=10)
    return fig


def animate(out, path, fps=30, dpi=80, vmin=None, vmax=None):
    """Animation of the last cycle (needs run_plant2d(..., frame_dt_h=...)): fixed color scale. MP4 (ffmpeg from
    imageio-ffmpeg, in requirements.txt; Nate: MP4), else a GIF with a warning. -> path written"""
    import os
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import animation
    fr = out.get('frames')
    if not fr or not len(fr['t_h']):
        raise ValueError("no frames: run run_plant2d(..., frame_dt_h=0.1) first")
    g = out['grid']
    F = fr['fields']
    vmin = float(np.nanmin(F)) if vmin is None else vmin
    vmax = float(np.nanmax(F)) if vmax is None else vmax
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ext = [g['x0'], g['x0'] + g['Lx'], g['x0'], g['x0'] + g['Ly']]
    im = ax.imshow(F[0], origin='lower', extent=ext, cmap='inferno', vmin=vmin, vmax=vmax, interpolation='nearest')
    _outline(ax, g)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.8, label='T [C]')
    tt = ax.set_title('', fontsize=9)

    def update(i):
        im.set_data(F[i])
        tt.set_text(f"{fr['t_h'][i]:6.1f} h into the cycle: {fr['phase'][i]}")
        return [im, tt]
    try:
        import imageio_ffmpeg
        matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    anim = animation.FuncAnimation(fig, update, frames=len(fr['t_h']), blit=False)
    if animation.writers.is_available('ffmpeg'):
        path = os.path.splitext(path)[0] + '.mp4'
        anim.save(path, writer=animation.FFMpegWriter(fps=fps, bitrate=2400), dpi=dpi)
    else:                                                             # no ffmpeg: pip install imageio-ffmpeg
        path = os.path.splitext(path)[0] + '.gif'
        print("WARNING: no ffmpeg (pip install imageio-ffmpeg): writing a GIF instead of the MP4", flush=True)
        anim.save(path, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return path
