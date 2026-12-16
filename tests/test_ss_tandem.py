"""2J_SS cells: Sylvia Spruytte's tandem model (thermal/ss_tandem.py) and its lookup-table case (thermal/cells.py).
Reference values: docs/tpv_ss_tandem_cell_spec.md section 8 (an independent implementation of its section 3).
The physics tests use the Dec 2026 parameter file kept in tests/ss_tandem_params_2026-12.json; the case tests use
the committed table data/ss_tandem_2J.npz."""
import json
import os

import numpy as np
import pytest

from thermal import cells as CL
from thermal import ss_tandem as S

HERE = os.path.dirname(os.path.abspath(__file__))
P0, PF0 = S.load_params(os.path.join(HERE, 'ss_tandem_params_2026-12.json'))


def rel(a, b):
    return abs(a / b - 1)


# ---- 8.1 physics at fixed gaps ------------------------------------------------------------------------------
FIXED = [  # T_e, (top, bottom), Q_above, Q_below, Jph, Voc, P_max, T_cell, eta_total %, eta_inband %
    (1650, (1.17, 1.01), 10.2550, 1.34619, (3.6761, 3.8405), (0.96414, 0.80414), 5.7449, 27.928, 49.520, 56.021),
    (1400, (1.03, 0.90), 5.3772, 0.78121, (2.2718, 2.1739), (0.82672, 0.69672), 2.8791, 26.640, 46.751, 53.543),
    (2000, (1.36, 1.18), 20.8732, 2.61052, (6.6310, 6.4312), (1.14872, 0.96872), 12.2049, 30.639, 51.972, 58.472),
    (1650, (0.98, 0.81), 20.2037, 1.14722, (8.5648, 8.9304), (0.76867, 0.59867), 10.0176, 30.667, 46.919, 49.583),
]


def check_perf(r, Qa, Qb, Jph, Voc, P, Tc, et, ei):
    assert rel(r['Q_above'], Qa) < 1e-3 and rel(r['Q_below'], Qb) < 1e-3
    assert all(rel(a, b) < 1e-3 for a, b in zip(r['Jph'], Jph))
    assert np.allclose(r['Voc'], Voc, atol=1e-4)
    assert rel(r['P_max'], P) < 1e-3
    assert abs(r['T_cell_C'] - Tc) < 0.01
    assert abs(r['eta_total'] * 100 - et) < 0.01 and abs(r['eta_inband'] * 100 - ei) < 0.01


@pytest.mark.parametrize('Te, gaps, Qa, Qb, Jph, Voc, P, Tc, et, ei', FIXED)
def test_physics_fixed_gaps(Te, gaps, Qa, Qb, Jph, Voc, P, Tc, et, ei):
    check_perf(S.performance(Te, gaps, P0), Qa, Qb, Jph, Voc, P, Tc, et, ei)


VARIANT = S.SSParams(f_parasitic=0.05, W_oc=0.25, dVoc_dT=-0.0018, n_ideal=1.1, Rs=0.01, R_th=0.6, T_sink_C=30.0,
                     R_sub=0.985, a_above=0.97)


def test_parameter_plumbing():
    check_perf(S.performance(1650, (1.17, 1.01), VARIANT), 9.9473, 1.00965, (3.7639, 3.9323), (0.90482, 0.74482),
               5.2380, 33.431, 47.805, 52.657)
    et, eb = S.cell_gaps(1650, 0.0, VARIANT)
    r = S.performance(1650, [et, eb], VARIANT)
    assert abs(eb - 1.1147) < 0.001 and abs(et - 1.2669) < 0.001
    assert abs(r['eta_total'] * 100 - 48.851) < 0.02 and rel(r['P_max'], 3.8200) < 5e-3


# ---- 8.2 design rule ----------------------------------------------------------------------------------------
DESIGN = [  # T_design, Et, Eb, edge, eta_total, eta_inband, P_max, Q_above, Q_below, T_cell
    (1300, 0.9763, 0.8493, 1.4599, 45.984, 52.769, 2.1874, 4.1452, 0.6117, 26.285),
    (1400, 1.0306, 0.8954, 1.3848, 47.198, 53.904, 2.9554, 5.4827, 0.7791, 26.653),
    (1500, 1.0854, 0.9418, 1.3164, 48.286, 54.934, 3.9054, 7.1093, 0.9789, 27.091),
    (1600, 1.1402, 0.9883, 1.2546, 49.264, 55.857, 5.0696, 9.0760, 1.2146, 27.611),
    (1650, 1.1677, 1.0117, 1.2255, 49.716, 56.289, 5.7371, 10.1922, 1.3474, 27.901),
    (1700, 1.1954, 1.0353, 1.1976, 50.145, 56.702, 6.4657, 11.4029, 1.4910, 28.214),
    (1800, 1.2511, 1.0826, 1.1452, 50.940, 57.471, 8.1234, 14.1347, 1.8122, 28.912),
    (1900, 1.3069, 1.1302, 1.0970, 51.658, 58.169, 10.0740, 17.3184, 2.1829, 29.714),
    (2000, 1.3631, 1.1782, 1.0523, 52.306, 58.806, 12.3422, 20.9881, 2.6082, 30.627),
    (2100, 1.4203, 1.2272, 1.0103, 52.890, 59.400, 14.9327, 25.1391, 3.0942, 31.650),
]


def check_design(T_d, dEg, Et, Eb, et, ei, P, Qa=None, Qb=None):
    t, b = S.cell_gaps(T_d, dEg, P0)
    assert abs(t - Et) < 0.001 and abs(b - Eb) < 0.001
    r = S.performance(T_d, [t, b], P0)
    assert abs(r['eta_total'] * 100 - et) < 0.02 and abs(r['eta_inband'] * 100 - ei) < 0.05
    assert rel(r['P_max'], P) < 5e-3
    if Qa is not None:
        assert rel(r['Q_above'], Qa) < 5e-3 and rel(r['Q_below'], Qb) < 5e-3
    return r


@pytest.mark.parametrize('T_d, Et, Eb, edge, et, ei, P, Qa, Qb, Tc', DESIGN)
def test_design_rule(T_d, Et, Eb, edge, et, ei, P, Qa, Qb, Tc):
    r = check_design(T_d, 0.0, Et, Eb, et, ei, P, Qa, Qb)
    assert abs(S.HC_EV_UM / r['gaps'][-1] - edge) < 0.003
    assert abs(r['T_cell_C'] - Tc) < 0.05


# ---- 8.3 off-design (gaps fixed at the 1600 C design) ---------------------------------------------------------
OFF = {1300: (39.055, 50.733, 1.1045), 1400: (43.521, 53.153, 1.9577), 1500: (47.060, 55.044, 3.2537),
       1550: (48.408, 55.679, 4.0989), 1600: (49.264, 55.858, 5.0691), 1650: (49.275, 55.187, 6.1160),
       1700: (48.719, 53.987, 7.2429), 1800: (46.996, 51.184, 9.8271), 1900: (44.920, 48.274, 12.8969)}


@pytest.mark.parametrize('Te', sorted(OFF))
def test_off_design(Te):
    et, ei, P = OFF[Te]
    r = S.performance(Te, [1.1402, 0.9883], P0)
    assert abs(r['eta_total'] * 100 - et) < 0.01 and abs(r['eta_inband'] * 100 - ei) < 0.01
    assert rel(r['P_max'], P) < 1e-3


# ---- 8.4 bottom-gap offset ------------------------------------------------------------------------------------
DEG = [(1650, 0.00, 1.1677, 1.0117, 49.716, 56.289, 5.7371), (1650, -0.05, 1.1200, 0.9617, 49.543, 54.865, 6.6787),
       (1650, -0.10, 1.0725, 0.9117, 49.034, 53.311, 7.7120), (1650, -0.20, 0.9786, 0.8117, 47.044, 49.734, 9.9941),
       (1650, -0.30, 0.8864, 0.7117, 43.760, 45.378, 12.3553), (1650, -0.40, 0.7971, 0.6117, 39.104, 40.015, 14.3401),
       (1550, 0.00, 1.1128, 0.9651, 48.788, 55.410, 4.4581), (1550, -0.10, 1.0177, 0.8651, 48.036, 52.242, 6.0859),
       (1550, -0.20, 0.9238, 0.7651, 45.848, 48.419, 7.9741), (1550, -0.30, 0.8319, 0.6651, 42.247, 43.740, 9.9035)]


@pytest.mark.parametrize('T_d, dEg, Et, Eb, et, ei, P', DEG)
def test_bottom_gap_offset(T_d, dEg, Et, Eb, et, ei, P):
    check_design(T_d, dEg, Et, Eb, et, ei, P)


# ---- 8.5 case API on the generated table ------------------------------------------------------------------------
API = [(1600, 0, 1600, 55.857, 0.05, 1.2546), (1600, 0, 1700, 53.983, 0.05, 1.2546),
       (1650, -0.20, 1650, 49.734, 0.05, 1.5275), (1612.5, -0.125, 1650.0, 51.647, 0.15, 1.4264),
       (1537.0, 0, 1477.0, 54.994, 0.15, 1.2927), (1845.0, -0.23, 1965.0, 48.500, 0.15, 1.4184)]


@pytest.mark.parametrize('T_d, dEg, Te, ei, tol, edge', API)
def test_case_api(T_d, dEg, Te, ei, tol, edge):
    c = CL.get_case('2J_SS', dEg=dEg)
    assert abs(float(c.eta_inband_pct(Te, T_d)) - ei) <= tol
    assert abs(float(c.bin_edge_um(T_d)) - edge) <= 0.003


def test_case_definition():
    c = CL.get_case('2J_SS')
    assert c.basis == 'above_gap' and c.abs_above == 1.0 and c.abs_below == 0.02
    assert c.table.meta['self_check']['passed']
    with pytest.raises(ValueError, match='R_sub'):
        CL.get_case('2J_SS', R_sub=0.99)
    with pytest.raises(CL.CellDesignOutOfRange):
        c.Eg_eV(1250.0)
    with pytest.raises(ValueError):
        CL.get_case('2J_SS', dEg=-0.5)
    with pytest.raises(ValueError):
        CL.get_case('2J_opt', dEg=-0.1)
    o = c.outputs(10.0, 1.3, 1650.0, 1650.0)
    assert abs(o['P_el'] + o['Q_cell_heat'] - 11.3) < 1e-12
    assert o['label'] == 'SS_2026-12' and abs(o['Eb_eV'] - 1.0117) < 0.001 and abs(o['Et_eV'] - 1.1677) < 0.001
    # off-design beyond the table's +-400 C: the offset is clamped to the axis edge
    assert float(c.eta_inband_pct(2200.0, 1600.0)) == pytest.approx(float(c.eta_inband_pct(2000.0, 1600.0)))


def test_design_temperature_out_of_range():
    """A flux target the table's cells cannot deliver inside 1300-2200 C: CellDesignOutOfRange (optimizer:
    infeasible), not a silent extrapolation."""
    from thermal.build import load_config
    root = os.path.dirname(HERE)
    cfg = load_config(os.path.join(root, 'tinless_model_input.yaml'))
    p = cfg['powerstick']
    p.update(cell_case='2J_SS', cell_efficiency=None, cell_design_T=None, cell_dEg=0.0)
    cfg['storage']['avg_flux'] = 200.0
    with pytest.raises(CL.CellDesignOutOfRange):
        CL.design_from_cfg(cfg)
    cfg['storage']['avg_flux'] = 8.0
    d = CL.design_from_cfg(cfg)
    assert 1300 < d['T_design_K'] - 273.15 < 2200 and d['case'] == '2J_SS' and d['Et_eV'] > d['Eg_eV']


# ---- 8.6 against her figures (default parameters only) --------------------------------------------------------
DEFAULTS = json.load(open(os.path.join(HERE, 'ss_tandem_params_2026-12.json')))
needs_defaults = pytest.mark.skipif(
    {k: v for k, v in S.load_params()[1].items() if k not in ('label', 'source')}
    != {k: v for k, v in DEFAULTS.items() if k not in ('label', 'source')},
    reason='parameter file differs from the Dec 2026 defaults')


def reopt(T, Eb):
    return S.performance(T, [S.top_gap_for(T, Eb, P0), Eb], P0)


@needs_defaults
@pytest.mark.parametrize('T, Eb, et', [(1400, 0.90, 47.20), (1650, 1.02, 49.71), (2000, 1.18, 52.31),
                                       (1600, 0.60, 38.81), (1400, 1.20, 38.07), (1600, 0.75, 45.31)])
def test_figure_efficiency(T, Eb, et):
    assert abs(reopt(T, Eb)['eta_total'] * 100 - et) < 0.05


@needs_defaults
def test_figure_power():
    for T, Eb in ((1400, 0.451), (1600, 0.496), (1800, 0.549), (2000, 0.608)):
        assert abs(S.max_power_point(T, P0)[0] - Eb) < 0.003
    assert abs(S.max_power_point(2000, P0)[1] - 31.66) < 0.05
    from scipy.optimize import brentq
    for P, T in ((15, 1644), (20, 1771), (25, 1878)):
        T_hit = brentq(lambda t: S.max_power_point(t, P0)[1] - P, 1500, 2000, xtol=0.2)
        assert abs(T_hit - T) < 3
    for T, Eb, Tc in ((1400, 0.61, 29.97), (2000, 1.22, 30.05), (1600, 0.60, 34.99)):
        assert abs(reopt(T, Eb)['T_cell_C'] - Tc) < 0.05


# ---- bull / bear versions (Nate 2026-12-11: her Dec 7 model = bull, her v4 of Dec 9 = bear) --------------------
def test_bull_is_2J_SS_and_bear_has_its_own_table():
    bull, ss, bear = CL.get_case('2J_SS_bull'), CL.get_case('2J_SS'), CL.get_case('2J_SS_bear')
    assert bull.name == '2J_SS_bull' and ss.name == '2J_SS' and bear.name == '2J_SS_bear'
    assert bull.table.path == ss.table.path == os.path.abspath(S.TABLE_FILE)
    assert bear.table.path == os.path.abspath(S.TABLE_FILE_BEAR)
    assert bull.abs_above == 1.0 and bear.abs_above == pytest.approx(0.90) and bear.abs_below == pytest.approx(0.02)
    assert all(CL.is_ss(c) for c in (bull, ss, bear, '2J_SS_BEAR')) and not CL.is_ss('3J_opt') and not CL.is_ss(None)
    # the bear cell converts less of what it absorbs (0.3 V loss, FF 0.85, more parasitic absorption)
    assert bear.eta_inband_pct(1600.0, 1600.0) < bull.eta_inband_pct(1600.0, 1600.0) - 5


def test_bear_matches_her_v4_headline():
    """Her note (Dec 9): 1600 C emitter, emissivity 0.88 -> highest efficiency ~41% at a bottom gap ~0.9-1 eV,
    3-4 W/cm2; her figure: the max-power bottom gap 0.48 eV at 1400 C -> 0.61 eV at 2000 C."""
    p, _ = S.load_params(S.PARAMS_FILE_BEAR)
    assert p.emissivity == 0.88 and p.ff == 0.85 and p.W_oc == 0.3
    eb = S.Eb_opt(1600.0, p)
    r = S.performance(1600.0, [S.top_gap_for(1600.0, eb, p), eb], p)
    assert 0.90 < eb < 1.0 and 40.5 < r['eta_total'] * 100 < 42.5 and 3.0 < r['P_max'] < 4.0
    assert abs(S.max_power_point(1400.0, p)[0] - 0.48) < 0.02 and abs(S.max_power_point(2000.0, p)[0] - 0.61) < 0.02


def test_fixed_fill_factor_power():
    """FF path: P = min(Jph) x sum(Voc) x FF, Voc at the cell temperature."""
    p = S.SSParams(ff=0.85, W_oc=0.3)
    r = S.performance(1600.0, [1.13, 0.98], p)
    Voc = np.array([1.13, 0.98]) - 0.3 - 0.002 * (r['T_cell_C'] - 25.0)
    assert np.allclose(r['Voc'], Voc) and r['P_max'] == pytest.approx(r['Jph'].min() * Voc.sum() * 0.85)


def test_gray_emitter_scales_the_spectrum():
    F1, P1 = S.spectra(1600.0)
    F2, P2 = S.spectra(1600.0, 0.88)
    assert np.allclose(F2, 0.88 * F1) and np.allclose(P2, 0.88 * P1)
    with pytest.raises(ValueError):
        S.SSParams.from_dict({'emitter': 'blackbody', 'emissivity': 0.88})
    with pytest.raises(ValueError):
        S.SSParams.from_dict({'emitter': 'gray'})
