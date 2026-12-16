"""Gas director / gas curtain on the powerstick (thermal/gas_curtain.py; spec from Nate, 2026-12-15).

Model inputs: tinless_model_input.yaml with fixed overrides (as tests/test_axial.py), so the checks do not depend
on the input file's sweep values. Run:  python -m pytest tests/test_gas_director.py -q
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if 'thermal' not in sys.modules:          # make_gas_director_baseline.py imports another code root first
    sys.path.insert(0, ROOT)
from thermal.build import build_tinless, load_config  # noqa: E402

BASELINE = os.path.join(HERE, 'baseline_gas_director_off.npz')
CFG = load_config(os.path.join(ROOT, 'tinless_model_input.yaml'))
FIX = {'storage.L': 3.0, 'storage.block_height': 6.0, 'storage.num_ax_segments': 10, 'radiation.axial': True,
       'liner_bottom.enabled': True, 'liner_bottom.rgf_thickness': 0.025, 'shade.shade_bool': True,
       'liner_bool': True, 'powerstick.tungsten_foil': False, 'liner_material': 'graphite', 'shade.model': 'vanes',
       'radiation.vane_rays': 2 ** 12, 'heater.emissivity': 0.85, 'powerstick.f_bare': 0.05,
       'powerstick.f_active': 0.9, 'powerstick.cell_case': None, 'powerstick.cell_design_T': None,
       'powerstick.cell_efficiency': None}
GD_ON = {'gas_curtain': {'enabled': True}}
KEYS = ('time', 'Q_rad', 'Q_cell', 'P_elec', 'T_avg', 'T_liner', 'f_shade')


def _cfg(extra=None):
    import copy
    cfg = copy.deepcopy(CFG)
    cfg.pop('gas_curtain', None)
    if extra:
        cfg.update(copy.deepcopy(extra))
    return cfg


def build(extra=None, ov=None):
    return build_tinless(_cfg(extra), dict(FIX, **(ov or {})))


def short_run(extra=None, hours=3.0):
    """Arrays of a short discharge (also the baseline maker's)."""
    m = build(extra)
    r = m.sim.run_simulation(**dict(m.run_kwargs, end_time=hours * 3600, stop_at_cutoff=True))
    return {k: np.asarray(r[k], float) for k in KEYS}


# ---- 1. regression: gas director off = the model before it existed ----------------------------------------
def test_off_matches_baseline():
    if not os.path.exists(BASELINE):
        pytest.skip("no baseline (python tests/make_gas_director_baseline.py <code before the gas director>)")
    ref, new = np.load(BASELINE), short_run({})
    for k in KEYS:
        assert ref[k].shape == new[k].shape, k
        assert np.array_equal(ref[k], new[k]), (k, np.nanmax(np.abs(ref[k] - new[k])))


def test_disabled_section_same_as_absent():
    a = short_run({}, hours=1.0)
    b = short_run({'gas_curtain': {'enabled': False, 'f_bare': 0.3, 'f_gap': 0.05}}, hours=1.0)
    for k in KEYS:
        assert np.array_equal(a[k], b[k]), k


# ---- 2. area fractions ------------------------------------------------------------------------------------
def test_fractions():
    from thermal import gas_curtain as GC
    on = GC.fractions(_cfg(GD_ON) | {'powerstick': dict(CFG['powerstick'], f_bare=0.05, f_active=0.9)})
    assert (on['f_bare'], on['f_gap']) == (0.15, 0.01)
    assert on['f_cell'] == pytest.approx(0.756) and on['f_inact'] == pytest.approx(0.084)
    assert on['f_bare'] + on['f_gap'] + on['f_cell'] + on['f_inact'] == pytest.approx(1.0, abs=1e-12)
    off = GC.fractions({'powerstick': {'f_bare': 0.05, 'f_active': 0.9}})
    assert (off['f_bare'], off['f_gap']) == (0.05, 0.0)
    assert off['f_cell'] == pytest.approx(0.855) and off['f_inact'] == pytest.approx(0.095)
    with pytest.raises(ValueError):
        GC.fractions({'powerstick': {'f_bare': 0.05, 'f_active': 0.9},
                      'gas_curtain': {'enabled': True, 'f_bare': 0.6, 'f_gap': 0.5}})
    m = build(GD_ON)
    ps = m.powerstick
    assert (ps.f_bare, ps.f_gap, ps.eps_gap) == (0.15, 0.01, 1.0)
    assert ps.f_cell == pytest.approx(0.756)


# ---- 3. emissivity: the gap is constant, the shares add up ---------------------------------------------------
def test_gap_emissivity_constant_and_shares_sum_to_one():
    from thermal.cells import stick_bands, spectral_grid
    m = build(GD_ON, {'degradation': {'cell': 0.1, 'bare': 0.1, 'emis_end': 0.7}})
    ps = m.powerstick
    clean = m.emissivity_table
    assert ps.emissivity_table != clean                    # bare / inactive columns darkened
    assert ps.eps_gap == 1.0 and ps.f_gap == 0.01           # the gap is not in the table: never darkens
    for tab in (clean, ps.emissivity_table):
        for (_, e_a, e_b, e_i) in tab:
            ep, act, gap = ps.band_emissivity(e_a, e_b, e_i)
            rest = (ps.f_bare * e_b + ps.f_inact * e_i) / ep
            assert act + gap + rest == pytest.approx(1.0, abs=1e-12)
            assert gap == pytest.approx(0.01 / ep)
        wl, _ = spectral_grid(tab)
        avg, act, _, gap = stick_bands(tab, wl, 0.15, 0.9, 0.01, 1.0, gap_share=True)
        assert np.all(act + gap <= 1.0 + 1e-12) and np.all(gap > 0)


# ---- 4. blower ---------------------------------------------------------------------------------------------
def test_blower_check_values_and_scaling():
    from thermal.gas_curtain import blower
    b = blower(0.276, 8.48, 0.01)
    assert b['A_gap'] == pytest.approx(0.0936, rel=1e-3)
    assert b['A_flow'] == pytest.approx(0.0468, rel=1e-3)
    assert b['w_slot'] * 1e3 == pytest.approx(1.38, rel=1e-3)
    assert b['V_dot'] == pytest.approx(0.234, rel=1e-3)
    assert b['P_W'] == pytest.approx(1672.0, rel=1e-3)
    assert 69 * b['P_W'] / 1e3 == pytest.approx(115.4, rel=1e-3)
    assert 69 * b['P_W'] * 50.5 / 1e6 == pytest.approx(5.83, rel=1e-3)
    P0 = b['P_W']
    for kw, x in (('velocity', 2.0), ('dp', 2.0), ('supply_fraction', 2.0)):
        base = dict(supply_fraction=0.5, velocity=5.0, dp=5000.0, eta_blower=0.7)
        base[kw] *= x
        assert blower(0.276, 8.48, 0.01, **base)['P_W'] == pytest.approx(2 * P0)
    assert blower(0.552, 8.48, 0.01)['P_W'] == pytest.approx(2 * P0)
    assert blower(0.276, 16.96, 0.01)['P_W'] == pytest.approx(2 * P0)
    assert blower(0.276, 8.48, 0.02)['P_W'] == pytest.approx(2 * P0)
    assert blower(0.276, 8.48, 0.01, eta_blower=0.35)['P_W'] == pytest.approx(2 * P0)


def test_curtain_state_off_and_on():
    from thermal.gas_curtain import curtain_state
    off = curtain_state({}, 0.276, 8.48)
    assert off['P_blower_W'] == 0.0 and off['cell_deposition_factor'] == 1.0
    on = curtain_state({'gas_curtain': {'enabled': True, 'cell_deposition_factor': 0.1}}, 0.276, 8.48)
    assert on['P_blower_W'] == pytest.approx(1672.0, rel=1e-3) and on['cell_deposition_factor'] == 0.1


# ---- 5. gap heat in the radiation solve ----------------------------------------------------------------------
def test_gap_heat_ratio_in_radiation():
    m_on, m_off = build(GD_ON), build({})
    tb_on, tb_off = m_on.sim.axial_model.liner, m_off.sim.axial_model.liner
    assert np.all(tb_off.q_gap == 0.0)
    T = 2000.0 + 273.15
    ratio = tb_on.q_gap_at(T) / np.interp(T, tb_on.T_out, tb_on.q_cell)
    assert 0.05 < ratio < 0.15, ratio
    r = m_on.sim.run_simulation(**dict(m_on.run_kwargs, end_time=1800.0, stop_at_cutoff=True))
    on = np.asarray(r['ps_active'], bool)
    assert np.all(np.asarray(r['Q_gap'])[on] > 0)
    assert np.all(np.asarray(r['Q_gap'])[on] < np.asarray(r['Q_rad'])[on] - np.asarray(r['Q_cell'])[on] + 1e-6)


# ---- 6. deposition --------------------------------------------------------------------------------------------
def test_deposition_schedule():
    from thermal.optimize import deposition_schedule
    d_rep, d_cln = 1.0, 0.1
    dep_life = 10.0
    a = deposition_schedule(dep_life, d_rep, d_cln, 1.0)
    b = deposition_schedule(dep_life, d_rep, d_cln, 0.22)
    assert b['d_rep_b'] == pytest.approx(a['d_rep_b'] / 0.22)        # replacement interval x 1 / 0.22
    assert (a['n_rep'], b['n_rep']) == (9, 2)
    # factor 1: bare resets every 0.1 nm, 99 in all; the 9 at a replacement are not separate cleanings
    assert a['n_clean'] + a['n_rep'] == 99 and a['clean_ks'] is not None
    # factor 0.22: replacements at 4.545 and 9.09 nm (bare-area deposit), cleanings every 0.1 nm from the last one:
    # 45 + 45 + 9 (the last interval ends at 10 nm, end of life)
    assert b['n_clean'] == 45 + 45 + 9 and b['clean_ks'] is None
    assert b['clean_at'][45] == pytest.approx(1.0 / 0.22 + 0.1)
    assert b['Dc_mean'] < a['Dc_mean'] and b['Db_mean'] == pytest.approx(a['Db_mean'], rel=0.01)   # partial intervals
    one = deposition_schedule(dep_life, d_rep, d_cln)                 # factor 1 = before the gas director
    assert one == a
    # no cell replacements (deposition.surfaces 'bare': d_rep = inf): the factor changes nothing
    c1 = deposition_schedule(dep_life, np.inf, d_cln, 1.0)
    c2 = deposition_schedule(dep_life, np.inf, d_cln, 0.22)
    assert (c1['n_rep'], c1['n_clean']) == (c2['n_rep'], c2['n_clean']) == (0, 99)


# ---- 7. batch deposition setting -----------------------------------------------------------------------------
def test_batch_gas_director_setting():
    from thermal import batch as B
    assert B.deposition_key(B.gas_director(0.1)) == 'gas_director:0.1'
    assert B.deposition_key(('gas_director', 0.01)) == 'gas_director:0.01'
    assert B.deposition_text('gas_director:0.1') == ' gas director (cell deposit x0.1)'
    assert B.deposition_label('gas_director:0.01')[1] == 'gd0.01'
    assert B.case_setup(dict(scenario='NOAK', deposition='all')) == {}
    inp = B.case_inputs({}, 'NOAK', None, 25e6, 'max', {'deposition': 'gas_director:0.1'})
    assert inp['overrides']['gas_curtain'] == {'enabled': True, 'cell_deposition_factor': 0.1}
    assert 'deposition' not in inp['overrides']
    with pytest.raises(ValueError):
        B.deposition_key('gas_director:-1')
