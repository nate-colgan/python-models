"""Capex / opex / RTE / standing-loss definitions (2026-12-09, -10) and the deposition switch (deposition.surfaces)."""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from thermal import optimize as O                                    # noqa: E402

# the NOAK $25/MWh graphite optimum of 2026-12-08 (rounded)
DESIGN = {'liner_side': 0.3153, 'ps_side': 0.217, 'L': 8.6239, 'H_block': 8.906, 'avg_flux': 9.8205,
          'shade_thickness': 0.0762, 't_side': 1.7395, 't_top': 1.2789, 'L_bot': 2.9518, 'T_max_C': 2489.2479}


def test_deposition_surfaces_values():
    assert O.deposition_surfaces({}) == 'all' and O.OPT_DEFAULTS['deposition']['surfaces'] == 'all'
    assert O.deposition_surfaces({'deposition': {'surfaces': 'Bare'}}) == 'bare'
    with pytest.raises(ValueError):
        O.deposition_surfaces({'deposition': {'surfaces': 'cells'}})


def test_lifetime_mean_D_without_replacements():
    """Cells never replaced (d_rep = inf): the cell deposit grows over the whole life; the bare area still
    resets at each cleaning."""
    dc, db = O.lifetime_mean_D(10.0, np.inf, 1.0)
    assert dc == pytest.approx(5.0, rel=1e-4) and db == pytest.approx(0.5, rel=1e-3)
    assert O._n_events(10.0, np.inf) == 0


def test_batch_deposition_key():
    from thermal import batch as B
    c = B.as_case(dict(scenario='NOAK', price=25.0, deposition='bare', cycle_hr=168))
    setup = B.case_setup(c)
    assert setup['deposition'] == 'bare' and 'clean cells' in B._setup_text(setup)
    assert 'deposition' not in B.case_setup(B.as_case(dict(scenario='NOAK', price=25.0, deposition='all')))
    opt = O.build_opt(B.case_inputs({}, 'NOAK', 25.0, 25e6, None, setup))
    assert O.deposition_surfaces(opt) == 'bare' and B._run_dir(opt, setup).endswith('_cleancells')
    with pytest.raises(ValueError):
        B.check_cases([dict(scenario='NOAK', price=25.0, deposition='off')], {})


@pytest.fixture(scope='module')
def evaluated():
    from thermal.build import load_config
    cfg = load_config(os.path.join(ROOT, 'tinless_optim_input.yaml'))
    base = O.build_opt({'P_rated': 25e6, 'duration_hr': 50.0, 'charge_hr': 50.0,
                        'economics': {'cost_scenario': 'NOAK', 'elec_price': 25.0},
                        'layout': {'pattern': 'hex6'}})
    return {s: O.evaluate(dict(DESIGN), cfg, O.merge(base, {'deposition': {'surfaces': s}})) for s in ('all', 'none')}


def test_capex_opex_rte_definitions(evaluated):
    r = evaluated['all']
    assert r['feasible'], r.get('violations')
    assert r['capex'] == r['capex0'] == pytest.approx(r['capex_total'] - r['opex_om'])
    assert r['opex_om_nominal'] == pytest.approx(r['n_rep'] * r['rep_cost'] + r['n_clean'] * r['clean_cost'])
    assert r['opex'] == pytest.approx(r['opex_om'] + r['opex_elec'])
    assert r['lifetime_cost'] == pytest.approx(r['capex'] + r['opex'])
    # opex discounted at 7% real: the electricity as an equal yearly cost over 30 yr, a cleaning at its year
    lost_yr = 25.0 * (r['E_in_all_MWh'] - r['E_net_all_MWh']) * 52.142857      # every loss of the design cycle
    assert r['discount_rate'] == 0.07
    assert r['opex_elec_nominal'] == pytest.approx(lost_yr * 30, rel=1e-4)
    assert r['opex_elec'] == pytest.approx(lost_yr * (1 - 1.07 ** -30) / 0.07, rel=1e-4)
    if r['n_clean'] == 1 and r['n_rep'] == 0:
        assert r['opex_om'] == pytest.approx(r['clean_cost'] * 1.07 ** -r['clean_interval_yr'])
    assert r['opex_om'] <= r['opex_om_nominal']
    # RTE = conversion only (2026-12-10): AC in = the heat the sticks take through the heater supply
    assert r['RTE'] == pytest.approx(r['E_net_MWh'] / r['E_in_MWh'])
    assert r['E_in_MWh'] == pytest.approx(r['Q_stick_MWh'] / 0.98)
    assert r['RTE_hold'] < r['RTE'] and r['t_hold_hr'] > 0
    assert r['E_standby_MWh_day'] * r['t_hold_hr'] / 24 == pytest.approx(r['E_hold_MWh'], rel=1e-6)
    # the standing loss closes the balance: loss = conversion loss + standing loss
    assert (r['E_in_all_MWh'] - r['E_net_all_MWh']) == pytest.approx(
        r['E_in_MWh'] - r['E_net_MWh'] + r['E_standing_MWh'], rel=1e-9)
    assert sum(r['standing_parts_MWh'].values()) == pytest.approx(r['E_standing_MWh'], rel=1e-9)
    assert r['standing_MWh_day'] == pytest.approx(r['E_standing_MWh'] * 24 / (8760 / 52.142857), rel=1e-4)
    assert r['opex_elec_standing'] + r['opex_elec_conversion'] == pytest.approx(r['opex_elec'])
    assert r['standing_pct_day'] > r['loss_pct_day'] > 0           # leads on top of the insulation


def test_deposition_off(evaluated):
    a, n = evaluated['all'], evaluated['none']
    assert n['feasible']
    assert n['n_rep'] == n['n_clean'] == 0 and n['opex_om'] == 0.0 and n['dep_nm_per_cycle'] == 0.0
    assert n['D_cell_end'] == n['D_bare_end'] == 0.0
    assert n['RTE'] >= a['RTE'] and math.isinf(n['rep_interval_yr'])


def test_standing_cap(evaluated):
    """objective.standing_max caps the standing loss (violation 'standing')."""
    from thermal.build import load_config
    r = evaluated['all']
    cfg = load_config(os.path.join(ROOT, 'tinless_optim_input.yaml'))
    opt = O.build_opt({'P_rated': 25e6, 'duration_hr': 50.0, 'charge_hr': 50.0,
                       'economics': {'cost_scenario': 'NOAK', 'elec_price': 25.0}, 'layout': {'pattern': 'hex6'},
                       'objective': {'standing_max': 0.5 * r['standing_pct_day']}})
    c = O.evaluate(dict(DESIGN), cfg, opt)
    assert not c['feasible'] and c['violations']['standing'] == pytest.approx(1.0, rel=1e-6)
