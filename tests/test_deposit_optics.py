"""Thin-film deposit optics (thermal/deposit_optics.py, docs/carbon_deposit_optical_model.md): the spec's check
values, monotonicity, a_below <= 1, d = 0 = the clean model, the fit-case electric power, the optimizer plan."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from thermal import deposit_optics as DO
from thermal import cells as C


def test_check_values():
    """Spec check table: coated cell, 2000 C, lam_g 1.3 um, multiplier 1."""
    p = DO.cell_params(2000.0, 'coated', 1.3)
    for d, dA, fd, de in [(0, 0, 0, 0), (0.1, 0.0021, 0.0022, 0.0002), (1, 0.0202, 0.0218, 0.0019),
                          (10, 0.172, 0.192, 0.0227)]:
        assert float(DO.dA_below(d, p)) == pytest.approx(dA, abs=6e-4)
        assert float(DO.f_dep(d, p)) == pytest.approx(fd, abs=6e-4)
        assert float(DO.d_eps_gold(d, 2000.0)) == pytest.approx(de, abs=1e-4)
    assert float(DO.dA_below(50, p)) == pytest.approx(0.472, abs=1e-3)
    assert float(DO.f_dep(50, p)) == pytest.approx(0.585, abs=1e-3)


def test_monotone_and_clamped():
    d = np.linspace(0, 50, 501)
    for T in (1500.0, 1600.0, 2000.0, 2400.0, 2600.0):
        for front in ('coated', 'uncoated'):
            p = DO.cell_params(T, front, 1.25)
            assert np.all(np.diff(DO.dA_below(d, p)) > 0) and np.all(np.diff(DO.f_dep(d, p)) > 0)
        assert np.all(np.diff(DO.d_eps_gold(d[d <= 30], T)) > 0)
    assert DO.cell_params(1500.0)['A_s'] == DO.cell_params(1600.0)['A_s']          # clamped in T
    assert DO.cell_params(2000.0, lam_g_um=0.8)['A_s'] == pytest.approx(0.563 * 1.18)   # clamped in lam_g
    assert DO.cell_params(2000.0, lam_g_um=1.45)['A_i'] == pytest.approx(0.764 * 0.93)
    assert float(DO.d_eps_gold(45.0, 2000.0)) == float(DO.d_eps_gold(30.0, 2000.0))


def test_table_a_below_at_most_one():
    tab = [((0.1, 1.3), 0.9, 0.02, 0.02), ((1.3, 20.0), 0.95, 0.99, 0.99)]
    out, eff, k, info = DO.degrade_table(tab, 200.0, 200.0, 2000.0)
    assert out[1][1] == 1.0 and out[1][2] == 1.0 and out[1][3] == 1.0
    assert out[0][1] == 0.9                                   # above-gap absorptance unchanged
    assert 0 < eff < 1 and k == pytest.approx(0.95)


def test_film_density_conversion():
    assert DO.MODEL_RHO_C == pytest.approx(1861.7, abs=0.1)
    assert DO.film_nm(1.0) == pytest.approx(0.93085, abs=1e-4)
    assert DO.film_nm(1.0, 0.5) == pytest.approx(0.93085 + 0.5, abs=1e-4)


def test_tandem_and_gold_in_table():
    tab = [((0.1, 1.07), 1.0, 0.02, 0.02), ((1.07, 20.0), 0.02, 0.02, 0.02)]
    _, e1, _, i1 = DO.degrade_table(tab, 1.0, 0.1, 2000.0, tandem_factor=1.0)
    out, e2, k, i2 = DO.degrade_table(tab, 1.0, 0.1, 2000.0, tandem_factor=1.1)
    assert (1 - e2) == pytest.approx(1.1 * (1 - e1))
    assert out[0][3] == pytest.approx(0.02 + float(DO.d_eps_gold(1.0, 2000.0)))     # inactive: cell deposit
    assert out[0][2] == pytest.approx(0.02 + float(DO.d_eps_gold(0.1, 2000.0)))     # bare: bare deposit
    assert i2['lam_g_um'] == 1.07 and k == pytest.approx(0.02 / (0.02 + i2['dA_below']))


def test_fit_case_power_is_per_clean_heat():
    """Fit / flat efficiency: the extra below-gap heat makes no electricity (clean-equivalent absorbed heat)."""
    liner = SimpleNamespace(band_gap=1.24, above_frac=lambda T: 0.4)
    sim = SimpleNamespace(cell_case=None, cell_eff_fixed=0.3, cell_eff_factor=0.97, dep_below_ratio=0.5)
    P = C.electric_power(sim, liner, 100.0, 2000.0, 1990.0, 1.0)
    assert P == pytest.approx(0.3 * 0.97 * 100.0 * (0.4 + 0.6 * 0.5))
    sim.dep_below_ratio = 1.0
    assert C.electric_power(sim, liner, 100.0, 2000.0, 1990.0, 1.0) == pytest.approx(0.3 * 0.97 * 100.0)


def test_zero_deposit_is_clean_build():
    from thermal.build import build_tinless, load_config
    cfg = load_config('tinless_model_input.yaml')
    m0 = build_tinless(copy.deepcopy(cfg), geometry_only=True, verbose=False)
    m1 = build_tinless(dict(copy.deepcopy(cfg), degradation={'cell_nm': 0.0, 'bare_nm': 0.0}),
                       geometry_only=True, verbose=False)
    assert m1.powerstick.emissivity_table == m0.powerstick.emissivity_table
    assert m1.sim.cell_eff_factor == 1.0 and m1.sim.dep_below_ratio == 1.0 and m1.deposit_optics is None
    m2 = build_tinless(dict(copy.deepcopy(cfg), degradation={'cell_nm': 1.0, 'bare_nm': 0.1, 'optical_factor': 2.0}),
                       geometry_only=True, verbose=False)
    o = m2.deposit_optics
    assert o['d_cell_nm'] == 2.0 and o['d_bare_nm'] == pytest.approx(0.2)
    assert m2.sim.cell_eff_factor == pytest.approx(1 - o['f_dep']) and m2.sim.dep_below_ratio < 1
    assert m2.r_in == m0.r_in and m2.H_block == m0.H_block             # same geometry


def test_optimizer_plan():
    from thermal import optimize as O
    opt = O.merge(O.OPT_DEFAULTS, {})
    r = {'dep_C_nm': 1e-3, 'dep_metal_nm': 0.0, 'dep_total_nm': 1e-3}
    p = O.deposition_plan(opt, r, 'all')
    assert p['model'] == 'film' and p['dep_nm'] == pytest.approx(DO.film_nm(1e-3))
    assert p['d_rep'] == 1.0 and p['d_cln'] == 0.1
    assert O.deposition_plan(opt, r, 'bare')['d_rep'] == np.inf and O.deposition_plan(opt, r, 'none')['dep_nm'] == 0
    p2 = O.deposition_plan(O.merge(opt, {'deposition': {'rate_factor': 10.0}}), r, 'all')
    assert p2['dep_nm'] == pytest.approx(10 * p['dep_nm'])
    lin = O.merge(opt, {'deposition': {'model': 'linear'}})
    pl = O.deposition_plan(lin, r, 'all')
    assert pl['dep_nm'] == 1e-3 and pl['d_rep'] == pytest.approx(1.0) and pl['d_cln'] == pytest.approx(0.1)
    assert O.degradation_state(lin, 2.0, 0.2) == dict(cell=0.2, bare=0.02, emis_end=0.7)
    s = O.degradation_state(opt, 2.0, 0.2)
    assert s['cell_nm'] == 2.0 and s['bare_nm'] == 0.2 and s['tandem_factor'] == 1.1
    old = O.merge(opt, {})
    old['deposition'] = {'surfaces': 'all', 'd_dead_nm': 10.0, 'emis_end': 0.7, 'cell_replace_D': 0.1,
                         'bare_clean_D': 0.01}                                  # a saved opt from before the change
    assert O.deposition_plan(old, r, 'all')['d_rep'] == 1.0
    with pytest.raises(ValueError):
        O.deposition_model(O.merge(opt, {'deposition': {'model': 'exp'}}))
