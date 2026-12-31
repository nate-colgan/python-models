"""System-scale tank model (thermal/tank.py), brief §7.
Run:  python -m pytest tests/test_tank.py -q
"""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from thermal import tank as T  # noqa: E402

C = T.merge_defaults({'columns': {'f_3D': 0.54}})


def test_kirchhoff_integrals_exact():
    for a, b in ((20.0, 2400.0), (85.0, 1100.0), (1100.0, 2400.0), (1500.0, 2300.0)):
        assert abs(T.phi_thermax(a, b) / quad(lambda t: float(T.k_thermax(t)), a, b)[0] - 1) < 1e-9
        for kind in T.OXIDES:
            assert abs(T.psi_oxide(a, b, kind) / quad(lambda t: float(T.k_oxide(t, kind)), a, b)[0] - 1) < 1e-9
        ref = quad(lambda t: float(T.k_graphite(t)), a, b, points=list(T._KG_T[(T._KG_T > a) & (T._KG_T < b)]),
                   limit=200)[0]
        assert abs(T.psi_graphite(a, b) / ref - 1) < 1e-9


def test_cylinder_tends_to_planar():
    """Side wall -> planar slab as t_side / r_i -> 0 (same faces)."""
    c = T.merge_defaults({'t_side': 0.5})
    hz = SimpleNamespace(H_block=10.0)
    for r_i, tol in ((50.0, 0.01), (500.0, 0.001)):
        geo = SimpleNamespace(r_i=r_i, r_o=r_i + 0.5)
        Q, Ts = T.side_wall(2400.0, geo, hz, c)
        planar = 2 * math.pi * r_i * hz.H_block * T.phi_thermax(Ts, 2400.0) / 0.5
        assert abs(Q / planar - 1) < tol


def test_creep_ratio():
    col = C['columns']
    assert abs(T.sigma_allow(2200.0, col) / T.sigma_allow(2400.0, col) - 1.22) < 0.01
    assert T.sigma_allow(20.0, col) == col['sigma_cap']


def _stick(P=120e3, E=6.0e6 * 3600):
    return T.StickInputs(P_stick=P, E_stick_e=E, E_stick_th=13.9e6 * 3600, V_block=50.0, r_out=1.8, r_in=1.3,
                         H_block=6.0, L_ps=3.0, T_min=1600.0, T_max=2400.0, rho_g=1450.0, t_discharge=E / P,
                         t=np.array([0.0, 1e5]), T_avg=np.array([2400.0, 1600.0]),
                         T_top=np.array([2380.0, 1580.0]), T_bot=np.array([2420.0, 1640.0]), A_hcav_default=2.0)


def test_checkerboard_and_energy_mismatch():
    st = _stick(E=5.5e6 * 3600)          # 209 sticks x 5.5 MWh vs 1.25 GWh -> -8%
    hz = T.size_hot_zone(st, 25e6, 50, A_hcav=2.0)
    # large plant (>= 20 sticks): any count; perimeter heaters on top of one per stick (round cluster)
    assert hz.N_ps == math.ceil(25e6 / st.P_stick)
    assert hz.N_ps < hz.N_h < hz.N_ps + 3 * math.sqrt(hz.N_ps) + 2
    A_s = math.pi * (st.r_out ** 2 - st.r_in ** 2) + (math.pi * st.r_in / 2) ** 2 + 2.0
    assert abs(2 * hz.pitch ** 2 / A_s - 1) < 1e-12
    assert abs(hz.energy_mismatch - (hz.N_ps * st.E_stick_e / (25e6 * 50 * 3600) - 1)) < 1e-12
    res = T.tank_system(st, {'columns': {'f_3D': 0.54}})
    assert abs(res.hz.A_hcav - 2.0) < 1e-12
    assert any('energy mismatch' in w for w in res.warnings)


def test_floor_convergence_and_air_balance():
    res = T.tank_system_reference({'columns': {'f_3D': 0.54}})
    cd, geo = res.cols, res.geo
    b, fl, it = T.bottom_and_floor(cd, geo.A_hot, geo.D_tank, 2400.0, 40.0, res.cfg)
    assert it['converged']
    assert abs(b['Q_bot'] / (T.AIR['rho'] * fl['Vdot'] * T.AIR['cp'] * fl['dT_air']) - 1) < 1e-12
    # built column at its design point reproduces the joint at T1
    Q1, Tj = T.column_heat(cd, cd.T_design, cd.T_floor_design)
    assert abs(Tj - res.cfg['columns']['T1']) < 0.5


def test_fixed_graphite_length_option():
    c = T.merge_defaults({'columns': {'L_graphite': 1.0, 'T1': 2500.0}})
    cd = T.design_columns(1000.0, 115e3, 2400.0, 80.0, 2.0, c['columns'])
    assert abs(cd.L_g - 1.0) < 1e-12 and abs(cd.L_ox - 1.0) < 1e-12
    Q1, Tj = T.column_heat(cd, 2400.0, 80.0)
    assert 80 < Tj < 2400


def test_dense_alumina_k():
    """Munro 1997 evaluated fit for dense sintered alumina: ~40 W/m-K at room temperature, ~6 at 1200 C."""
    assert abs(float(T.k_oxide(20.0)) - 40.0) < 1e-9
    assert 5.9 < float(T.k_oxide(1200.0)) < 6.5 and float(T.k_oxide(1200.0, 'high_al')) < 3.6
    with pytest.raises(ValueError):
        T.k_oxide(500.0, 'zirconia')


V3_COLUMN = dict(w_min=0.135, round_below_thickness=False, buckling_sf=1e-9)   # the v3 rectangle, no buckling floor


def _flare_case(**kw):
    """A v3-shape column with a clear flare: oxide at 3 MPa (452 mm wide vs the 135 mm neck)."""
    col = dict(T.merge_defaults({})['columns'], sigma_ox=3.0e6, **dict(V3_COLUMN, **kw))
    return col, T.design_columns(858.0, 108e3, 2467.0, 54.0, 3.86, col)


def test_flare_geometry_and_continuity():
    """45 deg flare: length = half the width step; graphite + oxide = L_bot; volume and shape integral of the
    linear taper; the built column reproduces the joint at T1 and the same 1-D heat at its design point."""
    col, cd = _flare_case()
    t = col['thickness']
    assert abs(cd.A_neck / t - col['w_min']) < 1e-9 and abs(cd.A_joint - cd.A_ox) < 1e-12
    assert abs(cd.L_flare - 0.5 * (cd.A_ox - cd.A_neck) / t) < 1e-12        # tan 45 = 1
    assert abs(cd.L_g + cd.L_ox - 3.86) < 1e-9 and cd.T_neck > col['T1']
    Q, Tj = T.column_heat(cd, 2467.0, 54.0)
    assert abs(Tj - col['T1']) < 1e-3
    # across the flare alone: Q S_f = Psi_g(T1, T_neck)
    L_f, S_f, V_f = T.flare_geometry(cd.A_neck, cd.A_ox, col)
    assert abs(Q * S_f / T.psi_graphite(col['T1'], cd.T_neck) - 1) < 1e-4
    assert abs(V_f - L_f * 0.5 * (cd.A_neck + cd.A_ox)) < 1e-12
    # steeper flare (60 deg from vertical) is shorter; no flare when the oxide is not wider than the neck
    assert T.flare_geometry(cd.A_neck, cd.A_ox, dict(col, flare_angle=60.0))[0] < L_f
    assert T.flare_geometry(cd.A_ox, cd.A_neck, col) == (0.0, 0.0, 0.0)


def test_flare_off_reproduces_step_column():
    """flare_angle None -> the earlier stepped column (joint at T1, closed-form heat)."""
    col, cd = _flare_case(flare_angle=None, oxide='high_al')
    assert cd.L_flare == 0.0 and cd.T_neck == col['T1'] and abs(cd.A_joint - cd.A_neck) < 1e-12
    F, A_min = cd.F, col['w_min'] * col['thickness']
    Tg = np.linspace(col['T1'], 2467.0, 20001)
    kA = T.k_graphite(Tg) * np.maximum(F / T.sigma_allow(Tg, col), A_min)
    I = float(np.sum(0.5 * (kA[1:] + kA[:-1]) * np.diff(Tg)))
    Q_ref = (I + cd.A_ox * T.psi_oxide(54.0, col['T1'], 'high_al')) / 3.86
    assert abs(T.column_heat(cd, 2467.0, 54.0)[0] / Q_ref - 1) < 1e-4
    # the flare adds graphite and heat
    _, cf = _flare_case(oxide='high_al')
    assert cf.V_g > cd.V_g and T.column_heat(cf, 2467.0, 54.0)[0] > T.column_heat(cd, 2467.0, 54.0)[0]


def test_block_limited_round_columns_and_buckling():
    """Half a storage brick caps the area per column; the section is then load-sized (F / sigma_allow at the hot
    face), round below the thickness, and the neck grows to the Euler section: P_cr = buckling_sf x F."""
    col0 = T.merge_defaults({})['columns']
    free = T.design_columns(915.0, 84e3, 2478.0, 110.0, 2.18, col0)
    assert free.area_rule == 'w_max' and abs(free.A_top - col0['w_max'] * col0['thickness']) < 1e-9
    col = dict(col0, block_length=1.0, block_width=0.5)
    cd = T.design_columns(915.0, 84e3, 2478.0, 110.0, 2.18, col)
    assert cd.area_rule == 'block' and abs(cd.pitch ** 2 - 0.25) < 1e-12 and abs(cd.N_col - 915.0 / 0.25) < 1e-9
    assert abs(cd.F - 84e3 * 0.25) < 1e-6 and abs(cd.A_top - cd.F / float(T.sigma_allow(2478.0, col))) < 1e-12
    assert T._round(col, cd.A_top) and T.section_label(cd.A_top, col).endswith('mm dia')
    assert cd.neck_rule == 'buckling' and abs(cd.P_cr / cd.F - col['buckling_sf']) < 1e-6
    assert abs(cd.A_plate - 0.25) < 1e-12 and free.A_plate == col0['plate_area']
    # Euler by hand for the round neck: I = A^2 / (4 pi)
    D = T.section_width(cd.A_neck, col)
    assert abs(math.pi ** 2 * col['E_graphite'] * math.pi * D ** 4 / 64 / 2.18 ** 2 / cd.P_cr - 1) < 1e-9
    # a brick bigger than the capacity area changes nothing
    big = T.design_columns(915.0, 84e3, 2478.0, 110.0, 2.18, dict(col0, block_length=10.0, block_width=10.0))
    assert big.area_rule == 'w_max' and abs(big.N_col - free.N_col) < 1e-9


def test_oxide_post_never_narrower_than_column_base():
    """Oxide post = max(F / sigma_ox, graphite section at T1) (Nate 2026-12-31): a buckling-sized neck wider than
    the oxide stress area stands on a post of its own size (no flare, no overhang); a stress-sized post wider than
    the neck keeps F / sigma_ox and the flare."""
    col = dict(T.merge_defaults({})['columns'], block_length=1.0, block_width=0.5)
    cd = T.design_columns(915.0, 84e3, 2478.0, 110.0, 2.18, col)
    assert cd.neck_rule == 'buckling' and cd.A_neck > cd.F / col['sigma_ox']
    assert abs(cd.A_ox - cd.A_neck) < 1e-12 and abs(cd.A_joint - cd.A_ox) < 1e-12 and cd.L_flare == 0.0
    weak = T.design_columns(915.0, 84e3, 2478.0, 110.0, 2.18, dict(col, sigma_ox=0.5e6))
    assert abs(weak.A_ox - weak.F / 0.5e6) < 1e-12 and weak.A_ox > weak.A_neck and weak.L_flare > 0
    for c in (cd, weak):
        assert c.A_ox >= c.A_joint - 1e-12


def test_round_and_mixed_flare():
    """Round flare = a cone (diameter grows 2 tan per m); a round neck under a rectangular post flares round to the
    thickness-square area, then as a rectangle; shape integral and volume match a numeric integral."""
    col = T.merge_defaults({})['columns']
    t2 = col['thickness'] ** 2
    for A1, A2 in ((0.01, 0.03), (0.02, 0.09), (0.06, 0.12)):
        L, S, V = T.flare_geometry(A1, A2, col)
        s, A = T.flare_profile(A1, A2, col, n=4001)
        assert abs(s[-1] - L) < 1e-12 and abs(A[0] - A2) < 1e-12 and abs(A[-1] - A1) < 1e-12
        assert abs(np.trapz(1 / A, s) / S - 1) < 1e-4 and abs(np.trapz(A, s) / V - 1) < 1e-4
    L, S, V = T.flare_geometry(0.01, 0.03, col)
    D1, D2 = math.sqrt(0.04 / math.pi), math.sqrt(0.12 / math.pi)
    assert abs(L - (D2 - D1) / 2) < 1e-12                                      # 45 deg cone
    Lm = T.flare_geometry(0.02, 0.09, col)[0]
    assert abs(Lm - (T.flare_geometry(0.02, t2, col)[0] + T.flare_geometry(t2, 0.09, col)[0])) < 1e-12


def test_flare_with_fixed_graphite_length():
    """columns.L_graphite fixed: the flare is inside that length and the joint T is an output."""
    col, cd = _flare_case(L_graphite=2.5)
    assert abs(cd.L_g - 2.5) < 1e-12 and cd.L_flare > 0
    Q, Tj = T.column_heat(cd, 2467.0, 54.0)
    L_f, S_f, _ = T.flare_geometry(cd.A_neck, cd.A_ox, col)
    assert abs(Q * S_f / T.psi_graphite(Tj, cd.T_neck) - 1) < 1e-4
    assert abs(Q * cd.L_ox / cd.A_ox / T.psi_oxide(54.0, Tj) - 1) < 1e-4


def test_reference_design_point():
    """Brief §7.2 v3 point, within ~±30% (sanity values, not targets). Uses the brief's
    own column basis (pitch 1.5 m, sigma_ref 1.62 MPa, 0.15 m square minimum section, high-Al oxide posts at
    3 MPa, no flare)."""
    res = T.tank_system_reference({'columns': {'f_3D': 0.54, 'T1': 1150.0, 'pitch': 1.5, 'sigma_ref': 1.62e6,
                                               'w_min': 0.0225 / 0.23, 'oxide': 'high_al', 'sigma_ox': 3.0e6,
                                               'flare_angle': None, 'rho_oxide': 3000.0,
                                               'round_below_thickness': False, 'buckling_sf': 1e-9},
                                   't_side': 1.03, 't_top': 1.03,
                                   'base_rgf': {'thickness': 0.0},        # the v3 design had no base RGF sheet
                                   'floor': {'v_air_auto': False}})       # the brief's fixed 6 m/s floor air
    near = lambda v, ref, tol=0.30: abs(v / ref - 1) <= tol
    assert near(res.cols.N_col, 437, 0.02)
    assert near(math.sqrt(res.cols.A_top), 0.40, 0.05) and near(math.sqrt(res.cols.A_joint), 0.15, 0.05)
    assert near(res.cost['weights']['column_graphite_t'], 144)
    assert near(res.floor_design['Vdot'], 40) and near(res.floor_design['P_fan'], 10e3)
    assert res.floor_design['T_floor_max'] <= 93.0
    assert near(res.design['q_bot'], 1090)
    assert near(res.loss_cycle['Q_total'] * 86400 / res.hz.E_th * 100, 1.5)
    g = res.cost['groups']
    assert near(g['insulation'][1] + g['supports'][1], 8.2e6)
    assert 15e6 * 0.7 <= res.cost['total'][1] <= 24e6 * 1.3


def _storage(nA=6, nR=4, r_in=1.0, r_out=2.0, L=3.0, T0=2300.0 + 273.15):
    from thermal.components import GraphiteBlock, Pipe, StorageModule
    blk = GraphiteBlock(np.full((nA, nR), T0), inner_radius=r_in, outer_radius=r_out, length=L, th_ins=0.0)
    pipe = Pipe(OD=0.02, length=L, wall_thickness=0.001, roughness=1e-5, th_ins=0.0)
    return StorageModule(N_pipes=1, Pipe=pipe, Block=blk, num_ax_segments=nA, num_rad_segments=nR,
                         bypass_range=[0, 1])


def test_cell_sink_per_cell_loss():
    """Uniform block: sink total = (q_top + q_bot) x graphite plan area / fill, all on the
    top / bottom rings; q matches the plant's roof and bottom losses per m2."""
    res = T.tank_system_reference({'columns': {'f_3D': 0.54}}, N_ps=200)
    sk = res.cell_sink
    st = _storage()
    Q = sk.for_storage(st)(st.block.temp_dist)
    assert np.all(Q[1:-1] == 0)
    qt, qb = sk.q(2300.0)
    A_g = math.pi * (2.0 ** 2 - 1.0 ** 2)
    assert abs(Q[-1].sum() / (qt * A_g * sk.f_open) - 1) < 1e-9 and abs(Q[0].sum() / (qb * A_g * sk.f_open) - 1) < 1e-9
    L = T.losses(2300.0, 2300.0, 2300.0, res.geo, res.hz, res.cols, res.cfg)
    assert abs(qt * res.geo.A_hot / L['Q_top'] - 1) < 2e-3 and abs(qb * res.geo.A_hot / L['Q_bot'] - 1) < 2e-3


def test_update_temps_node_sink_energy():
    """A per-node sink removes exactly its energy from the block (adiabatic otherwise)."""
    from thermal.properties import storage_rho, storage_cp
    st = _storage()
    T0 = st.block.temp_dist.copy()
    Qn = np.zeros_like(T0)
    Qn[-1], Qn[0, 2] = 150.0, 400.0
    dt = 3600.0
    Tn, _, lost = st.update_temps(T0, np.zeros(T0.shape[0]), dt, 10, 300.0, False, Q_out=Qn)
    nR = T0.shape[1]
    r = 1.0 + np.arange(nR + 1) / nR
    vol = math.pi * np.diff(r ** 2)[None, :] * st.axial_dz()[:, None]
    dE = float(np.sum(storage_rho(2000.0) * storage_cp(2000.0) * vol * (Tn - T0)))
    assert abs(-dE / (Qn.sum() * dt) - 1) < 1e-9 and abs(lost / (Qn.sum() * dt) - 1) < 1e-12


def test_pitch_from_capacity():
    """Tributary area x areal load = column capacity at the hot face; A_top = w_max x thickness."""
    col = T.merge_defaults({})['columns']
    A_max = col['w_max'] * col['thickness']
    p_bear = 111e3
    p = T.column_pitch(p_bear, 2400.0, col)
    assert abs(p_bear * p ** 2 / (float(T.sigma_allow(2400.0, col)) * A_max) - 1) < 1e-12
    cd = T.design_columns(1000.0, p_bear, 2400.0, 80.0, 2.0, col)
    assert abs(cd.pitch - p) < 1e-12 and abs(cd.A_top / A_max - 1) < 1e-9
    assert T.column_pitch(p_bear, 2400.0, dict(col, pitch=1.7)) == 1.7
    # defaults reproduce the v3 slide column: ~333 kN capacity at the 2400 C hot face, and the
    # slide's stresses (333 kN / (width x 230 mm)) at its tabulated widths
    assert abs(float(T.sigma_allow(2400.0, col)) * A_max / 333e3 - 1) < 0.01
    for w, sig in ((0.136, 10.6), (0.312, 4.6), (0.513, 2.8)):
        assert abs(333e3 / (w * col['thickness']) / 1e6 / sig - 1) < 0.02
    # creep allowable matches the slide's 30-yr column (1237, 1945, 2351 C -> 19.0, 4.7, 2.9 MPa)
    for Tc, a in ((1237.0, 19.0), (1945.0, 4.7), (2351.0, 2.9)):
        assert abs(float(T.sigma_allow(Tc, col)) / 1e6 / a - 1) < 0.03


def test_heater_cell_matches_stick_and_closes_energy():
    """build_heater: same graphite volume / height / mesh as the stick cell around the
    heater cavity; the charge stops at the volume-weighted T_max and conserves energy."""
    from thermal.build import build_tinless, build_heater, load_config
    from thermal.properties import storage_rho, storage_cp
    cfg = load_config(os.path.join(ROOT, 'tinless_model_input.yaml'))
    m = build_tinless(cfg, {'storage.num_ax_segments': 10, 'storage.num_rad_segments': 4}, geometry_only=True)
    hm = build_heater(m, area_ratio=4.0)
    st = m.storage
    assert abs(hm.V / (math.pi * (st.block.rad_out ** 2 - st.block.rad_in ** 2) * m.H_block) - 1) < 1e-12
    assert np.allclose(hm.storage.axial_dz(), st.axial_dz())
    from thermal.heater import element
    assert abs(hm.r_in - 4.0 * element(cfg['heater'], m.H_block, m.T_min)['r_h']) < 1e-12
    r = hm.sim.run_heating_simulation(hm.heater, end_time=200 * 3600, **hm.run_kwargs)
    assert r['T_avg'][-1] >= hm.T_max and r['T_avg'][-2] < hm.T_max
    nR = hm.storage.num_rad_segments
    rr = hm.r_in + np.arange(nR + 1) * (hm.r_out - hm.r_in) / nR
    W = np.diff(rr ** 2)[None, :] * hm.storage.axial_dz()[:, None]
    Tf = r['temp_snapshots'][-1]
    assert abs(float((Tf * W).sum() / W.sum()) - r['T_avg'][-1]) < 1e-9
    # heater energy (step-held power) = block gain; constant cp / rho in properties
    E_in = float(np.sum(r['Q_heater'][1:] * np.diff(r['time'])))
    dE = storage_rho(2400.0) * storage_cp(2400.0) * hm.V * (r['T_avg'][-1] - r['T_avg'][0])
    assert abs(E_in / dE - 1) < 1e-6


def test_tube_heater_element_sizing():
    """Tube element: V^2 / R = P, R = rho_e legs^2 H / A, A = pi D^2 w (1 - w); only the tube is modeled."""
    from thermal.heater import element
    from thermal.properties import heater_graphite_resistivity
    h = dict(type='tube', voltage=60.0, wall_ratio=0.1, legs=2, density=1850.0, max_temperature=2873.0,
             max_power_per_m=150e3)
    H, P = 10.0, 600e3
    el = element(h, H, 2000.0, P=P)
    rho = float(np.max(heater_graphite_resistivity(np.linspace(2000.0, 2873.0, 41))))   # highest over the range
    assert abs(float(heater_graphite_resistivity(18 + 273.15)) - 1.6486e-5) < 1e-12        # Mersen 2020 data
    assert abs(float(heater_graphite_resistivity(2002 + 273.15)) - 1.1357e-5) < 1e-12
    assert abs(el['rho_e'] - rho) < 1e-15
    assert abs(el['V'] ** 2 / el['R'] / P - 1) < 1e-12
    assert abs(rho * 2 ** 2 * H / el['A_cross'] / el['R'] - 1) < 1e-12
    assert abs(math.pi * el['D'] ** 2 * 0.1 * 0.9 / el['A_cross'] - 1) < 1e-12
    assert abs(el['t'] / el['D'] - 0.1) < 1e-12 and abs(el['I'] - P / 60.0) < 1e-9
    assert element(h, H, 2000.0)['P'] == 150e3 * H                       # default: the power cap
    assert element(h, H, 2000.0, P=P / 4)['D'] < el['D']                 # element follows the power
    assert element(dict(h, type=None), H, 2000.0, P=P)['D'] == el['D']   # no type: the tube
    with pytest.raises(ValueError):                                       # the rod was removed
        element(dict(type='rod', side_len=0.15), H, 2000.0, P=P)


def test_optimizer_decode_valid_and_roundtrip():
    """Every point in the design box decodes to a valid geometry; encode inverts decode."""
    from thermal import optimize as O
    opt = O.OPT_DEFAULTS
    g = opt['geometry']
    rng = np.random.default_rng(0)
    lo, hi = np.array([b[0] for b in O.BOUNDS]), np.array([b[1] for b in O.BOUNDS])
    for _ in range(500):
        x = lo + rng.random(len(lo)) * (hi - lo)
        x[O.INTEGRALITY] = np.round(x[O.INTEGRALITY])
        d = O.decode(x, opt)
        assert 0.10 - 1e-12 <= d['ps_side'] <= d['liner_side'] - 2 * g['ps_liner_gap'] + 1e-12
        assert d['L'] + g['min_lower_zone'] - 1e-12 <= d['H_block'] <= g['H_max'] + 1e-12
        assert 1600 - 1e-9 <= d['T_max_C'] <= g['T_cap_C'] + 1e-9
        assert 5.0 <= d['avg_flux'] <= 20.0
        assert 2.0 <= d['L_bot'] <= 4.0
        n8 =d['shade_thickness'] / (0.0254 / 8)                 # whole 1/8 in, 1/4 - 6 in
        assert abs(n8 - round(n8)) < 1e-9 and 2 <= round(n8) <= 48
        x2 = O.encode(d, opt)
        d2 = O.decode(x2, opt)
        for k in ('liner_side', 'ps_side', 'L', 'avg_flux', 'shade_thickness', 'T_max_C', 't_side', 't_top'):
            assert abs(d2[k] - d[k]) < 1e-9, k
        if d['H_block'] > d['L']:
            assert abs(d2['H_block'] - d['H_block']) < 1e-9


def test_degradation_keeps_geometry():
    """cfg['degradation'] changes the cell efficiency and emissivities, not the block:
    cell D -> efficiency and inactive emissivity, bare D -> bare emissivity."""
    from thermal.build import build_tinless, load_config
    cfg = load_config(os.path.join(ROOT, 'tinless_model_input.yaml'))
    ov = {'storage.num_ax_segments': 10, 'storage.num_rad_segments': 4}
    m0 = build_tinless(cfg, ov, geometry_only=True)
    m1 = build_tinless(dict(cfg, degradation={'cell': 0.2, 'bare': 0.1, 'emis_end': 0.8}), ov, geometry_only=True)
    assert m1.r_out == m0.r_out and m1.r_in == m0.r_in and m1.V_block == m0.V_block
    assert abs(m1.sim.cell_eff_factor - 0.8) < 1e-12 and m0.sim.cell_eff_factor == 1.0
    for (b0, a0, eb0, ei0), (b1, a1, eb1, ei1) in zip(m0.powerstick.emissivity_table, m1.powerstick.emissivity_table):
        assert a1 == a0
        assert abs(eb1 - (eb0 + 0.1 * (0.8 - eb0))) < 1e-12
        assert abs(ei1 - (ei0 + 0.2 * (0.8 - ei0))) < 1e-12


def test_maintenance_event_counts():
    """Replacements and cleanings strictly before end of life; cleanings exclude the
    ones that coincide with a replacement."""
    from thermal.optimize import _n_events
    assert _n_events(0.0, 2.0) == 0
    assert _n_events(1.9, 2.0) == 0
    assert _n_events(2.0, 2.0) == 0          # reaches the threshold exactly at end of life
    assert _n_events(5.0, 2.0) == 2
    assert _n_events(5.0, 1.0) == 4          # resets at 1, 2, 3, 4 nm; 2 and 4 are replacements


def test_pareto_front():
    from thermal.optimize import pareto
    rows = [dict(capex_total=c, RTE=e, violations=v) for c, e, v in
            [(100, .30, {}), (90, .25, {'rte': .1}), (110, .29, {}), (120, .35, {}), (80, .40, {'energy': .1})]]
    front = pareto(rows)
    assert [(r['capex_total'], r['RTE']) for r in front] == [(90, .25), (100, .30), (120, .35)]


def test_shade_open_point():
    """Opening placed where the falling flux, extrapolated back, meets the target."""
    from types import SimpleNamespace as NS
    from thermal.sizing import shade_open_point
    ps = NS(width=0.25, height=1.0, f_bare=0.0, f_active=1.0)
    A = 4 * 0.25 * 1.0 * 1e4
    m = NS(powerstick=ps, f_shade_min=0.0, f_shade_max=0.9, avg_flux=10.0)
    t = np.array([0., 1., 2., 3., 4., 5.]) * 3600
    q = np.array([12., 10., 10., 9.5, 9.0, 8.5])          # opens between 2 h and 3 h, at 2 h
    r = dict(time=t, f_shade=np.array([.9, .5, .2, 0., 0., 0.]), ps_active=np.ones(6, bool),
             T_avg=np.array([2500., 2450., 2400., 2350., 2300., 2250.]), Q_cell=q * A)
    pt = shade_open_point(m, r)
    assert pt['seen'] and abs(pt['t_open'] - 2 * 3600) < 1e-6 and abs(pt['T_open'] - 2400.) < 1e-9
    # still regulating when the stick comes out: f linear in T reaches 0 at 2200 K, 6 h
    r['f_shade'] = np.array([.9, .5, .4, .3, .2, .1])
    pt = shade_open_point(m, r)
    assert not pt['seen'] and abs(pt['T_open'] - 2200.) < 1e-6 and abs(pt['t_open'] - 6 * 3600) < 1e-3
    r['f_shade'] = np.full(6, .9)                           # closed to the end
    assert shade_open_point(m, r) is None


def test_cavity_webs():
    """Walls between square cavities on the checkerboard, turned 45 deg and aligned."""
    import math
    from thermal.tank import cavity_webs
    r_in, r_out, r_h = 0.661, 0.992, 0.4295
    S, S_h = math.pi * r_in / 2, math.pi * r_h / 2
    p, w = cavity_webs(r_in, r_out, r_h, rot=45.0)
    assert abs(p - math.sqrt((math.pi * (r_out**2 - r_in**2) + S**2 + S_h**2) / 2)) < 1e-12
    assert abs(w['stick-heater'] - max(p - (S + S_h) / math.sqrt(2), 0.0)) < 1e-12
    assert abs(w['stick-stick'] - (math.sqrt(2) * p - S)) < 1e-12
    _, w0 = cavity_webs(r_in, r_out, r_h, rot=0.0)
    assert abs(w0['stick-stick'] - math.sqrt(2) * (p - S)) < 1e-12
    assert w['stick-stick'] > w0['stick-stick'] and w['stick-heater'] < w0['stick-heater']


def test_lifetime_mean_D():
    """Cycle-average deposit over the life: saw-tooth with a partial last interval."""
    from thermal.optimize import lifetime_mean_D
    dc, db = lifetime_mean_D(0.4, 1.0, 0.1)                  # never replaced: mean = half the end
    assert abs(dc - 0.2) < 1e-6 and abs(db - 0.05) < 1e-4
    dc, db = lifetime_mean_D(1.85, 1.0, 0.1)                 # one full interval + 0.85 of the next
    assert abs(dc - (1 * 0.5 + 0.85 * 0.425) / 1.85) < 1e-5
    assert abs(db - 0.05) < 1e-3
    assert lifetime_mean_D(0.0, 1.0, 0.1) == (0.0, 0.0)


def test_cost_scenario_heater_fixed():
    """Scenario heater_fixed per heater (Nate, 2026-11-24): Pilot 7500, FOAK 6000, NOAK 4500 $."""
    from thermal import optimize as O
    for sc, want in (('Pilot', 7500.0), ('FOAK', 6000.0), ('NOAK', 4500.0)):
        assert O.build_opt({'economics': {'cost_scenario': sc}})['costs']['heater_fixed'] == want


def test_cost_scenario_cell_efficiency():
    """Cell model per scenario (Nate, 2026-12-07; 2026-12-04 FOAK 2J_opt, NOAK 3J_opt; 2026-11-25 Pilot / FOAK fit,
    NOAK flat 55%; NOAK bear 2026-12-24): Pilot the quadratic fit, FOAK 2J_SS, NOAK 2J_SS_bear; design_cfg carries it to powerstick.cell_case, build_tinless to the
    simulation (sim.cell_case, the design emitter temperature); properties.cell_efficiency returns a flat value
    (or the fit with None)."""
    from thermal import optimize as O
    from thermal import cells as CELLS
    from thermal.build import load_config, build_tinless
    from thermal.properties import cell_efficiency, panel_efficiency
    base = load_config(os.path.join(ROOT, 'tinless_model_input.yaml'))
    d = O.design_from_cfg(base)
    for sc, case in (('Pilot', None), ('FOAK', '2J_SS'), ('NOAK', '2J_SS_bear'), (None, None)):
        opt = O.build_opt({'economics': {'cost_scenario': sc}})
        assert opt['cells']['efficiency'] is None and opt['cells']['case'] == case
        cfg = O.design_cfg(base, d, opt)
        assert cfg['powerstick']['cell_efficiency'] is None and cfg['powerstick']['cell_case'] == case
        m = build_tinless(cfg, geometry_only=True)
        assert m.sim.cell_eff_fixed is None and m.sim.cell_case is CELLS.get_case(case)
        assert (m.cells is None) == (case is None)
        if case:
            assert 1300 <= m.cells['T_design_K'] - 273.15 <= 2200
    flat = O.build_opt({'economics': {'cost_scenario': 'NOAK'}, 'overrides': {'cells': {'efficiency': 0.55}}})
    m = build_tinless(O.design_cfg(base, d, flat), geometry_only=True)
    assert m.sim.cell_eff_fixed == 0.55 and m.sim.cell_case is None          # a flat efficiency wins
    T = np.array([1900.0, 2300.0])
    assert np.allclose(cell_efficiency(1.24, T, flux=10.0, fixed=0.55), 0.55)
    assert np.allclose(cell_efficiency(1.24, T, flux=10.0), panel_efficiency(1.24, T, flux=10.0))


def test_cost_scenario_layers_and_none_is_unchanged():
    """No scenario: build_opt = OPT_DEFAULTS + inputs, and tank cost inputs equal to the YAML centrals leave the
    tank costs unchanged. A scenario overrides the inputs it lists and is recorded in _sources."""
    from thermal import optimize as O
    from thermal.build import load_config
    base = load_config(os.path.join(ROOT, 'tinless_model_input.yaml'))
    d = O.design_from_cfg(base)
    plain = O.build_opt({})
    assert {k: v for k, v in plain.items() if k != '_sources'} ==         O.merge(O.OPT_DEFAULTS, {'design_vars': O.OPT_DEFAULTS['design_vars'] + [list(O.HEATER_V_VAR)]})
    ref = O.design_cfg(base, d, plain)['tank']['costs']
    yc = base['tank']['costs']
    cell = O.build_opt({'tank_costs': {k: O._central(yc[k]) for k in ('storage_graphite_per_kg', 'steel_per_t',
                                                                       'thermax_per_kg', 'fans_per_m3s')},
                        'costs': {'iso_graphite_per_kg': O._central(yc['column_graphite_per_kg'])}})
    assert O.design_cfg(base, d, cell)['tank']['costs'] == ref
    noak = O.build_opt({'economics': {'cost_scenario': 'NOAK'}, 'costs': {'cell_per_cm2': 99.0, 'shade_motor': 7.0}})
    assert noak['costs']['cell_per_cm2'] == 1.872 and noak['costs']['shade_motor'] == 7.0
    assert noak['_sources']['costs.cell_per_cm2'] == 'scenario NOAK' and noak['_sources']['costs.shade_motor'] == 'inputs'
    tc = O.design_cfg(base, d, noak)['tank']['costs']
    assert O._central(tc['column_graphite_per_kg']) == 2.0 and O._central(tc['storage_graphite_per_kg']) == 0.5
    assert O.apply_scenario(noak)['costs'] == noak['costs']                  # idempotent
    with pytest.raises(ValueError):
        O.build_opt({'economics': {'cost_scenario': 'demo'}})


def test_design_vars_from_inputs():
    """design_vars from the inputs: any order, new bounds; decode / encode follow them."""
    from thermal import optimize as O
    dv = [list(v) for v in reversed(O.DESIGN_VARS)]
    dv[[v[0] for v in dv].index('L')][2] = 4.0
    opt = O.build_opt({'design_vars': dv})
    b = dict(zip([v[0] for v in O.design_vars(opt)], O.var_bounds(opt)))
    assert b['L'] == (3.0, 4.0)
    x = np.array([(lo + hi) / 2 for lo, hi in O.var_bounds(opt)])
    x[O.var_integrality(opt)] = np.round(x[O.var_integrality(opt)])
    d = O.decode(x, opt)
    assert abs(d['L'] - 3.5) < 1e-12
    assert np.allclose(O.encode(d, opt), x)
    with pytest.raises(ValueError):
        O.build_opt({'design_vars': dv[:-1]})


def test_heater_gap_from_voltage():
    """Minimum heater -> cavity gap: the larger of the mechanical clearance (25 mm) and the arc clearance
    V / heater_arc_V_per_in (1000 V/in, effectively off: 200 V -> 5 mm) when geometry.heater_min_gap is None;
    a number fixes it. At the old 7.5 V/in: 60 V -> 8 in."""
    from thermal import optimize as O
    opt = O.build_opt({})
    g = opt['geometry']
    assert g['heater_min_gap'] is None and g['heater_arc_V_per_in'] == 1000.0 and g['heater_gap_mech'] == 0.025
    for V in (60.0, 200.0, 980.0):
        assert O.heater_gap(opt, {'heater': {'voltage': V}}) == 0.025
    assert abs(O.heater_gap(opt, {'heater': {'voltage': 2000.0}}) - 2.0 * 0.0254) < 1e-12
    old = O.merge(opt, {'geometry': {'heater_arc_V_per_in': 7.5}})
    for V, inch in ((60.0, 8.0), (180.0, 24.0)):
        assert abs(O.heater_gap(old, {'heater': {'voltage': V}}) - inch * 0.0254) < 1e-12
    fixed = O.merge(opt, {'geometry': {'heater_min_gap': 0.25}})
    assert O.heater_gap(fixed, {'heater': {'voltage': 180.0}}) == 0.25
    with pytest.raises(ValueError):
        O.heater_gap(opt, {'heater': {}})
    # design variable heater_gap (config heater.gap) widens it, never narrows it
    assert O.heater_gap(opt, {'heater': {'voltage': 200.0, 'gap': 0.1}}) == 0.1
    assert O.heater_gap(opt, {'heater': {'voltage': 200.0, 'gap': 0.01}}) == 0.025
    assert O.heater_gap(fixed, {'heater': {'voltage': 180.0, 'gap': 0.3}}) == 0.3
    hv = O.build_opt({'design_vars': O.OPT_DEFAULTS['design_vars'] + [list(O.HEATER_GAP_VAR)]})
    names = [v[0] for v in O.design_vars(hv)]
    x = np.array([0.5 * (v[1] + v[2]) for v in O.design_vars(hv)])
    x[names.index('heater_gap')] = 0.15
    d = O.decode(x, hv)
    assert d['heater_gap'] == 0.15 and abs(O.encode(d, hv)[names.index('heater_gap')] - 0.15) < 1e-12
    old = {k: v for k, v in d.items() if k != 'heater_gap'}
    assert O.encode(old, hv)[names.index('heater_gap')] == O.HEATER_GAP_VAR[1]
    from thermal.build import load_config
    assert O.design_cfg(load_config(os.path.join(ROOT, 'tinless_optim_input.yaml')), d, hv)['heater']['gap'] == 0.15


def test_heater_element_wall_rule():
    """Tube wall = min(wall_ratio x D, wall_max): wall ratio up to 50 mm OD, a fixed 5 mm wall above, continuous
    at 50 mm; the cross-section still gives R = V^2 / P; wall_max None = the ratio at every size."""
    import math
    from thermal.heater import element
    h = dict(voltage=100.0, wall_ratio=0.1, wall_max=0.005, legs=1, density=1850.0, max_temperature=2973.0)
    H, T_lo = 10.0, 1900.0
    big = element(h, H, T_lo, P=500e3)
    assert big['t'] == 0.005 and big['D'] > 0.05
    assert abs(math.pi * big['t'] * (big['D'] - big['t']) - big['A_cross']) < 1e-12
    assert abs(big['rho_e'] * H / big['A_cross'] - 100.0 ** 2 / 500e3) < 1e-12
    old = element(dict(h, wall_max=None), H, T_lo, P=500e3)
    assert abs(old['t'] / old['D'] - 0.1) < 1e-12 and old['A_cross'] == big['A_cross'] and big['D'] > old['D']
    small = element(dict(h, voltage=1000.0), H, T_lo, P=50e3)
    assert small['D'] < 0.05 and abs(small['t'] / small['D'] - 0.1) < 1e-12
    # continuity: the power that gives exactly 50 mm at the wall ratio
    A50 = math.pi * 0.05 ** 2 * 0.1 * 0.9
    P50 = A50 * 100.0 ** 2 / (big['rho_e'] * H)
    for f in (1 - 1e-9, 1 + 1e-9):
        e = element(h, H, T_lo, P=P50 * f)
        assert abs(e['D'] - 0.05) < 1e-6 and abs(e['t'] - 0.005) < 1e-6


def test_heater_voltage_design_variable():
    """heater_V: added by build_opt (60-1000 V) unless heater.voltage_var is False or a voltage_override is set;
    decode / encode carry it, design_cfg puts it into heater.voltage (the override wins); designs logged without
    it take the run's supply voltage."""
    from thermal import optimize as O
    opt = O.build_opt({})
    dv = {v[0]: v for v in O.design_vars(opt)}
    assert dv['heater_V'][1:3] == (60.0, 1000.0)
    assert 'heater_V' not in [v[0] for v in O.design_vars(O.build_opt({'heater': {'voltage_var': False}}))]
    assert 'heater_V' not in [v[0] for v in O.design_vars(O.build_opt({'heater': {'voltage_override': 120.0}}))]
    x = np.array([0.5 * (v[1] + v[2]) for v in O.design_vars(opt)])
    x[list(dv).index('heater_V')] = 240.0
    d = O.decode(x, opt)
    assert d['heater_V'] == 240.0
    assert abs(O.encode(d, opt)[list(dv).index('heater_V')] - 240.0) < 1e-12
    old = {k: v for k, v in d.items() if k != 'heater_V'}
    sc = O.build_opt({'heater': {'voltage': 80.0}})
    assert O.encode(old, sc)[[v[0] for v in O.design_vars(sc)].index('heater_V')] == 80.0
    from thermal.build import load_config
    base = load_config(os.path.join(ROOT, 'tinless_optim_input.yaml'))
    assert O.design_cfg(base, d, opt)['heater']['voltage'] == 240.0
    ov = O.merge(opt, {'heater': {'voltage_override': 120.0}})
    assert O.design_cfg(base, d, ov)['heater']['voltage'] == 120.0


def test_floor_air_sized_to_limit():
    """floor.v_air_auto: the lowest air speed whose design-day floor meets the limit (Nate 2026-12-10)."""
    r = T.tank_system_reference({'floor': {'T_limit_design': 150.0}})
    fl, lim = r.floor_design, T.floor_limit(r.cfg)
    v = fl['v_air']
    assert r.cfg['floor']['v_air'] == v
    assert T._floor_T(fl) <= lim < T._floor_T(fl) + 3.0          # at the limit, feasible side
    slower = T.tank_system_reference({'floor': {'T_limit_design': 150.0, 'v_air_auto': False, 'v_air': v * 0.97}})
    assert T._floor_T(slower.floor_design) > lim                    # any slower is too hot
    fixed = T.tank_system_reference({'floor': {'T_limit_design': 150.0, 'v_air_auto': False, 'v_air': 10.0}})
    assert fixed.floor_design['v_air'] == 10.0 and fixed.loss_peak['P_fan'] > r.loss_peak['P_fan']


def test_base_rgf_sheet():
    """Base RGF sheet under the storage zone (Nate 2026-12-26): in series with the columns and the bottom Thermax;
    taller tank, its own cost line and weight; head bearing check. Thickness 0 = the model without it."""
    from thermal.properties import ins_tcx
    assert abs(T.psi_rgf(300.0, 2450.0) / quad(lambda x: float(ins_tcx(x + 273.15)), 300.0, 2450.0,
                                                 points=[400, 800, 1000, 2000, 2500], limit=200)[0] - 1) < 1e-6
    cfg = {'columns': {'block_length': 1.83, 'block_width': 0.61}}
    off = T.tank_system_reference(dict(cfg, base_rgf={'thickness': 0.0}))
    on = T.tank_system_reference(dict(cfg, base_rgf={'thickness': 0.0508}))
    c, cd = on.cfg, on.cols
    # thickness 0: the earlier bottom stack exactly
    Q0, Tj0 = T.column_heat(off.cols, 2300.0, 60.0)
    assert T.column_heat_rgf(off.cols, 2300.0, 60.0, off.cfg) == (Q0, Tj0, 2300.0)
    assert abs(T.thermax_heat(2300.0, 60.0, off.cfg)[0] - float(T.phi_thermax(60.0, 2300.0)) / off.cfg['L_bot']) < 1e-9
    # with the sheet: the same heat through the sheet, the graphite and the oxide
    Q, Tj, Tc = T.column_heat_rgf(cd, 2300.0, 60.0, c)
    A_r, t = T.rgf_head_area(cd, c), 0.0508
    assert cd.A_top < A_r <= cd.pitch ** 2 and 60.0 < Tj < Tc < 2300.0
    assert abs(A_r * T.psi_rgf(Tc, 2300.0) / t / Q - 1) < 1e-4
    assert abs(T.psi_graphite(Tj, Tc) / cd.S_g / Q - 1) < 1e-4
    assert abs(T.psi_oxide(60.0, Tj, cd.oxide) / cd.S_ox / Q - 1) < 1e-4
    assert Q < T.column_heat(cd, 2300.0, 60.0)[0]
    q, Ti = T.thermax_heat(2300.0, 60.0, c)
    assert 60.0 < Ti < 2300.0 and abs(T.psi_rgf(Ti, 2300.0) / t / q - 1) < 1e-6
    assert abs(float(T.phi_thermax(60.0, Ti)) / c['L_bot'] / q - 1) < 1e-6
    # plant: lower bottom loss, taller tank, sheet volume costed, weight carried by the columns
    assert on.loss_peak['Q_bot'] < off.loss_peak['Q_bot']
    assert abs(on.geo.H_tank - off.geo.H_tank - 0.0508) < 1e-9
    ln = on.cost['lines']['base RGF sheet']
    assert abs(ln['qty'][1] - on.geo.A_hot * 0.0508) < 1e-9 and ln['cost'][1] == ln['qty'][1] * 15000.0
    assert off.cost['lines']['base RGF sheet']['cost'][1] == 0.0
    assert on.geo.p_bear > off.geo.p_bear and on.cost['weights']['base_rgf_t'] > 0
    rec = T.column_record(on)
    assert rec['rgf_t'] == 0.0508 and rec['T_col_top_C'] < 2400.0 and rec['rgf_bearing_MPa'] > 0
    # bearing check against base_rgf.sigma_allow
    s, ok = T.rgf_bearing(cd, c)
    assert abs(s - cd.F / cd.A_top) < 1e-6 and ok is (s <= 1.0e6)
    weak = T.tank_system_reference(dict(cfg, base_rgf={'sigma_allow': 1e3}))
    strong = T.tank_system_reference(dict(cfg, base_rgf={'sigma_allow': 1e9}))
    assert any('base RGF' in w for w in weak.warnings) and not any('base RGF' in w for w in strong.warnings)
