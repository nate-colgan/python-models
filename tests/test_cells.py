"""Optimized-bandgap TPV cell cases (thermal/cells.py) and the IG210 graphite emissivity (thermal/properties.py).
Numbers from docs/tpv_opt_cell_cases_spec.md (sections 2.4, 5.2, 5.3, 6).
Run:  python -m pytest tests/test_cells.py -q
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from thermal import cells as C                                                               # noqa: E402
from thermal.properties import (eps_graphite_IG210, gr_emis_IG210, gr_emis, emitter_function,  # noqa: E402
                                graphite_emissivity, liner_eps_in, cell_efficiency)

H, CC, KB = 6.62607015e-34, 2.99792458e8, 1.380649e-23
SIGMA = 5.670374419e-8
TRAP = getattr(np, 'trapezoid', None) or np.trapz
BASE = [((0.1, 1.24), 0.9, 0.02, 0.02), ((1.24, 20.0), 0.015, 0.02, 0.02)]


def q_bins_reference(T_C, lam_g_um, eps_fn, area_ratio=1.5, a_above=0.95, a_below=0.02):
    """Spec section 6: cell fully enclosed by the emitter, two-surface gray-band enclosure per wavelength.
    -> (Q_above, Q_below) absorbed by the cell [W/cm2]."""
    T = T_C + 273.15
    lam = np.linspace(0.2, 200.0, 400001) * 1e-6
    Eb = 2 * np.pi * H * CC ** 2 / (lam ** 5 * np.expm1(H * CC / (lam * KB * T)))
    eps = eps_fn(lam * 1e6, T)
    s = 1.0 / area_ratio
    x = lambda a: 1.0 / (1.0 / a + s * (1.0 / eps - 1.0))                    # noqa: E731
    above = lam * 1e6 < lam_g_um
    return (TRAP(np.where(above, x(a_above) * Eb, 0.0), lam) / 1e4,
            TRAP(np.where(~above, x(a_below) * Eb, 0.0), lam) / 1e4)


# ---- 2.4 emissivity ----------------------------------------------------------------------------------------
def test_ig210_points_and_planck_totals():
    assert np.allclose(eps_graphite_IG210([0.5, 1.1, 2.6, 7.25, 25.0]), [0.948, 0.9448, 0.8906, 0.733, 0.526],
                       atol=1e-4)
    lam = np.geomspace(0.1, 200.0, 100001)
    for T_C, tot in ((1000, 0.845), (1500, 0.881), (2000, 0.902), (2400, 0.913), (2600, 0.917)):
        T = T_C + 273.15
        Eb = 2 * np.pi * H * CC ** 2 / ((lam * 1e-6) ** 5 * np.expm1(H * CC / (lam * 1e-6 * KB * T)))
        e = TRAP(eps_graphite_IG210(lam) * Eb, lam * 1e-6) / (SIGMA * T ** 4)
        assert abs(e - tot) < 0.003, (T_C, e)
        assert abs(float(gr_emis_IG210(T)) - tot) < 0.003, (T_C, gr_emis_IG210(T))      # the gray-body fit


def test_emissivity_selection():
    d = graphite_emissivity({})
    assert d.names == {'emitter': 'IG210_spectral', 'gray': 'IG210_gray'}             # default since 2026-12-04
    old = graphite_emissivity({'graphite_emissivity': {'emitter': 'linear', 'gray': 'linear'}})
    assert old.gray is gr_emis
    wl, T = np.array([0.5, 1.0, 5.0]), np.array([[1500.0], [2000.0]])
    assert np.array_equal(old.emitter(wl, T), np.broadcast_to(gr_emis(T), (2, 3)))
    assert np.allclose(d.emitter(wl, T), np.broadcast_to(eps_graphite_IG210(wl), (2, 3)))
    assert np.array_equal(liner_eps_in('graphite', wl, 1800.0), np.full(3, gr_emis(1800.0)))   # no emitter: old
    with pytest.raises(ValueError):
        graphite_emissivity({'graphite_emissivity': {'gray': 'IG210_spectral'}})


# ---- 5.2 correlations ----------------------------------------------------------------------------------------
@pytest.mark.parametrize('case,T,Eg,lam_g,eta', [
    ('2J_opt', 1000, 0.6499, 1.9076, 48.37), ('2J_opt', 1400, 0.8541, 1.4516, 56.12),
    ('2J_opt', 1800, 1.0712, 1.1575, 60.67), ('2J_opt', 2200, 1.3011, 0.9529, 63.65),
    ('2J_opt', 2600, 1.5438, 0.8031, 65.76), ('3J_opt', 1000, 0.6235, 1.9886, 49.41),
    ('3J_opt', 1400, 0.8052, 1.5397, 57.60), ('3J_opt', 1800, 1.0000, 1.2399, 62.53),
    ('3J_opt', 2200, 1.2077, 1.0266, 65.82), ('3J_opt', 2600, 1.4283, 0.8680, 68.18)])
def test_design_point(case, T, Eg, lam_g, eta):
    c = C.OPT_CASES[case]
    assert abs(float(c.Eg_eV(T)) - Eg) < 1e-3
    assert abs(float(c.bin_edge_um(T)) - lam_g) < 1e-3
    assert abs(float(c.eta_inband_pct(T, T)) - eta) < 0.01
    assert float(c.d_eta_pct(T, T)) == 0.0


@pytest.mark.parametrize('case,Td,Te,eta', [
    ('2J_opt', 1400, 1500, 54.61), ('2J_opt', 1800, 1700, 60.29), ('2J_opt', 2200, 2400, 58.25),
    ('3J_opt', 1400, 1500, 56.42), ('3J_opt', 1800, 1700, 60.99), ('3J_opt', 2200, 2400, 60.59)])
def test_off_design(case, Td, Te, eta):
    assert abs(float(C.OPT_CASES[case].eta_inband_pct(Te, Td)) - eta) < 0.01


# ---- 5.3 optics -------------------------------------------------------------------------------------------
REF = {('2J_opt', 1000): (1.974, 0.2537, 42.86), ('2J_opt', 1400): (5.937, 0.7571, 49.77),
       ('2J_opt', 1800): (13.463, 1.7982, 53.52), ('2J_opt', 2200): (25.596, 3.6796, 55.65),
       ('2J_opt', 2600): (43.112, 6.7800, 56.83), ('3J_opt', 1000): (2.268, 0.2471, 44.55),
       ('3J_opt', 1400): (7.217, 0.7289, 52.31), ('3J_opt', 1800): (16.953, 1.7219, 56.76),
       ('3J_opt', 2200): (33.044, 3.5174, 59.49), ('3J_opt', 2600): (56.796, 6.4822, 61.19)}


@pytest.mark.parametrize('key', list(REF))
def test_reference_two_surface(key):
    """Test 1: the spec's reference helper reproduces its table (emissivity function + formulas)."""
    case, T = key
    c = C.OPT_CASES[case]
    qa, qb = q_bins_reference(T, float(c.bin_edge_um(T)), lambda l, TT: eps_graphite_IG210(l))
    ra, rb, re = REF[key]
    assert abs(qa / ra - 1) < 0.002 and abs(qb / rb - 1) < 0.002
    assert abs(float(c.eta_inband_pct(T, T)) * qa / (qa + qb) - re) < 0.02


@pytest.mark.parametrize('key', list(REF))
def test_model_optics_two_surface(key):
    """Test 2: the model's own stick optics (cells.cell_flux = axial.LinerTable's exchange) in the same two-surface
    case (no bare / inactive area, emitter / cell area 1.5): Q within ~1 % (the model's table ends at 20 um),
    eta_total within 0.1 point."""
    case, T = key
    c = C.OPT_CASES[case]
    tab = C.opt_table(c, BASE, T)
    qc, qa = C.cell_flux(tab, T + 273.15, 0.0, 1.0, 1 / 1.5, emitter_function('IG210_spectral'))
    qc, qa = float(qc[0]), float(qa[0])
    ra, rb, re = REF[key]
    assert abs(qa / ra - 1) < 0.002 and abs((qc - qa) / rb - 1) < 0.01
    assert abs(float(c.eta_inband_pct(T, T)) * qa / qc - re) < 0.1


def test_gray_reference_sanity():
    lam_g = float(C.OPT_CASES['2J_opt'].bin_edge_um(1500))
    qa, qb = q_bins_reference(1500, lam_g, lambda l, T: gr_emis(T) + 0 * l)
    assert abs(qa - 6.585) < 0.01 and abs(qb - 0.9549) < 0.002 and abs(qb / (qa + qb) - 0.1266) < 2e-4


# ---- design temperature, table, power ----------------------------------------------------------------------
@pytest.mark.parametrize('case', list(C.OPT_CASES))
def test_design_temperature_self_consistent(case):
    c = C.OPT_CASES[case]
    f = lambda wl, T: liner_eps_in('graphite', wl, T, emitter_function('IG210_spectral'))     # noqa: E731
    Td = C.design_temperature(c, BASE, 0.05, 0.9, 0.13 / 0.25, f, 10.0)
    tab = C.opt_table(c, BASE, Td - 273.15)
    assert tab[0][0][1] == pytest.approx(float(c.bin_edge_um(Td - 273.15)))
    assert tab[0][1] == 0.95 and tab[1][1] == 0.02 and tab[0][2:] == (0.02, 0.02)
    assert C.cell_flux(tab, Td, 0.05, 0.9, 0.13 / 0.25, f)[0][0] == pytest.approx(10.0, rel=1e-6)
    assert 1300 < Td - 273.15 < 1800
    # hotter target flux -> hotter design point
    assert C.design_temperature(c, BASE, 0.05, 0.9, 0.13 / 0.25, f, 15.0) > Td


def test_case_lookup():
    assert C.get_case(None) is None and C.get_case('fit') is None
    assert C.get_case('3j_OPT') is C.OPT_CASES['3J_opt']
    with pytest.raises(ValueError):
        C.get_case('4J_opt')


class _Liner:
    band_gap = 1.24

    def above_frac(self, T_out):
        return np.full(np.shape(T_out), 0.9)


class _Sim:
    pass


def test_electric_power_old_cases_unchanged():
    """Fit / flat cases: exactly the old expression, eta x ALL absorbed power."""
    sim = _Sim()
    sim.cell_case, sim.cell_eff_fixed, sim.cell_eff_factor = None, None, 0.97
    Q, T = np.array([1000.0, 2000.0]), np.array([1800.0, 1900.0])
    eff = cell_efficiency(1.24, T, flux=Q / 50.0, fixed=None) * 0.97
    assert np.array_equal(C.electric_power(sim, _Liner(), Q, T, T + 5, 50.0), Q * eff)
    sim.cell_eff_fixed = 0.55
    assert np.array_equal(C.electric_power(sim, _Liner(), Q, T, T + 5, 50.0), Q * (np.full(2, 0.55) * 0.97))


def test_electric_power_opt_case():
    """_opt: eta_inband x the above-gap part only; the below-gap part is all heat."""
    sim = _Sim()
    sim.cell_case, sim.cell_T_design, sim.cell_eff_factor = C.OPT_CASES['3J_opt'], 1800.0 + 273.15, 1.0
    Q, T = np.array([1000.0, 2000.0]), np.array([1800.0, 1850.0]) + 273.15
    P = C.electric_power(sim, _Liner(), Q, T, T + 5, 50.0)
    eta = C.OPT_CASES['3J_opt'].eta_inband_pct(T - 273.15, 1800.0) / 100
    assert np.allclose(P, Q * 0.9 * eta)
    assert np.all(P < 0.9 * Q)                                              # heat = Q - P >= Q_below


# ---- 5.4 end to end -----------------------------------------------------------------------------------------
def _model(case, emitter, flux):
    from thermal.build import build_tinless, load_config
    cfg = load_config(os.path.join(ROOT, 'tinless_model_input.yaml'))
    ov = {'storage.L': 3.0, 'liner_bottom.enabled': True, 'liner_bottom.rgf_thickness': 0.025,
          'shade.shade_bool': True, 'liner_bool': True, 'powerstick.tungsten_foil': False,
          'liner_material': 'graphite', 'storage.block_height': 6.0, 'storage.num_ax_segments': 10,
          'radiation.axial': True, 'shade.model': 'vanes', 'radiation.vane_rays': 2 ** 12,
          'powerstick.cell_case': case, 'powerstick.cell_efficiency': None, 'powerstick.cell_design_T': None,
          'storage.avg_flux': flux, 'graphite_emissivity.emitter': emitter,
          'graphite_emissivity.gray': 'IG210_gray' if emitter == 'IG210_spectral' else 'linear'}
    return build_tinless(cfg, ov)


@pytest.mark.parametrize('case', ['2J_opt', '3J_opt'])
@pytest.mark.parametrize('emitter', ['IG210_spectral', 'linear'])
def test_end_to_end(case, emitter):
    m = _model(case, emitter, 10.0)
    assert m.cells['case'] == case and m.sim.cell_case is C.OPT_CASES[case]
    T_d = m.cells['T_design_K']
    assert m.powerstick.emissivity_table[0][0][1] == pytest.approx(m.cells['lam_g_um'])
    ax = m.sim.axial_model
    f, (Q_blk, P, Q_cell, Q_waste, T_Li) = ax.step(np.full((ax.n, 1), 2000.0), control=True)   # vanes mid-range
    sol = ax.last
    # shades hold the target: the liner inner face sits near the design temperature
    assert float(np.sum(Q_cell)) == pytest.approx(10.0 * ax.A_cell_cm2, rel=1e-6)
    assert abs(float(np.mean(T_Li)) - T_d) < 20.0
    frac = ax.liner.above_frac(sol['T_liner_out'])
    Q_above = Q_cell * frac
    heat = Q_cell - P
    assert np.allclose(P + heat, Q_above + (Q_cell - Q_above))
    assert np.all(heat >= Q_cell - Q_above - 1e-9)                       # below-gap absorption is all heat
    eta_tot = float(np.sum(P) / np.sum(Q_cell))
    eta_in = float(C.OPT_CASES[case].eta_inband_pct(T_d - 273.15, T_d - 273.15)) / 100
    assert 0.80 * eta_in < eta_tot < eta_in
    # a short discharge runs
    r = m.sim.run_simulation(**dict(m.run_kwargs, end_time=2 * 3600, stop_at_cutoff=True))
    assert np.all(np.isfinite(r['P_elec'])) and np.all(np.asarray(r['P_elec']) <= np.asarray(r['Q_cell']))


def test_flat_efficiency_wins_and_heater_gray():
    from thermal.build import build_heater
    m = _model('3J_opt', 'IG210_spectral', 10.0)
    hm = build_heater(m)
    assert hm.heater.emissivity is None or isinstance(hm.heater.emissivity, float)
    assert hm.sim.gr_eps is gr_emis_IG210
    from thermal.build import build_tinless, load_config
    cfg = load_config(os.path.join(ROOT, 'tinless_model_input.yaml'))
    mf = build_tinless(cfg, {'powerstick.cell_case': '3J_opt', 'powerstick.cell_efficiency': 0.55,
                             'radiation.axial': True}, geometry_only=True)
    assert mf.cells is None and mf.sim.cell_case is None and mf.sim.cell_eff_fixed == 0.55


def test_scenarios_cells():
    import thermal.optimize as O
    # Nate 2026-12-07; NOAK bear cells + 40 C coolant 2026-12-24 (the others keep the input file's coolant)
    for scen, case, T_cool in (('Pilot', None, 298.15), ('FOAK', '2J_SS', 298.15), ('NOAK', '2J_SS_bear', 313.15)):
        opt = O.build_opt({'economics': {'cost_scenario': scen}})
        assert opt['cells']['case'] == case and opt['cells']['efficiency'] is None
        cfg = O.design_cfg({'heater': {'max_power_per_m': 5e4}, 'powerstick': {'cooling_temp': 298.15}},
                           O.decode(np.array([v[1] for v in O.design_vars(opt)]), opt), opt)
        assert cfg['powerstick']['cell_case'] == case and cfg['powerstick']['cell_design_T'] is None
        assert abs(cfg['powerstick']['cooling_temp'] - T_cool) < 1e-9


def test_liner_T_at_flux():
    """Liner inner-face T at the target flux: = T_design for free _opt / 2J_SS cells, rises with the flux,
    differs from a pinned design T, and works for the fit cells (YAML table)."""
    import copy
    from thermal.build import load_config
    base = load_config(os.path.join(ROOT, 'tinless_model_input.yaml'))

    def cfg_of(case, flux, T_d=None):
        c = copy.deepcopy(base)
        c['storage']['avg_flux'] = flux
        c['powerstick'].update(cell_case=case, cell_design_T=T_d, cell_efficiency=None, cell_dEg=0.0)
        return c
    for case in ('3J_opt', '2J_SS'):
        c = cfg_of(case, 10.0)
        assert abs(C.liner_T_at_flux(c) - C.design_from_cfg(c)['T_design_K']) < 1e-3
    assert C.liner_T_at_flux(cfg_of('3J_opt', 12.0)) > C.liner_T_at_flux(cfg_of('3J_opt', 8.0)) + 20.0
    pinned = C.liner_T_at_flux(cfg_of('3J_opt', 10.0, T_d=1300.0 + 273.15))
    free = C.liner_T_at_flux(cfg_of('3J_opt', 10.0))
    assert abs(pinned - (1300.0 + 273.15)) > 20.0 and abs(pinned - free) > 5.0
    fit8, fit12 = C.liner_T_at_flux(cfg_of(None, 8.0)), C.liner_T_at_flux(cfg_of(None, 12.0))
    assert 1000.0 + 273.15 < fit8 < fit12 < 2500.0 + 273.15
