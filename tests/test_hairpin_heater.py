"""Tests of the hairpin heater (heater.type 'hairpin', Nate 2026-12-24) and its tube regression.

Standalone (no run folder): element sizing, spacing, cavity, view factor, bus bar, layout webs, lead diameters.
In-model (set HAIRPIN_RUN to a finished run folder with report_inputs.json and lead_table.json): the tube
evaluates as before (HAIRPIN_TUBE_F: the objective the old code gave), the hairpin is feasible, and the
full-cycle check runs at the design's own heater voltage.

    pytest tests/test_hairpin_heater.py -q
    HAIRPIN_RUN=opt_runs/20261222_151041_p25_noak_all HAIRPIN_TUBE_F=144.34463044599795 pytest tests/test_hairpin_heater.py -q
"""
import copy
import json
import math
import os

import numpy as np
import pytest

from thermal import heater as HT
from thermal import layout as LY
from thermal import optimize as O

H_BLOCK, T_LO, P = 10.8, 2100.0, 345e3
BASE = dict(voltage=363.0, wall_ratio=0.1, wall_max=0.005, legs=1, density=1850.0, max_temperature=2973,
            max_power_per_m=53900)
LEADS = {'I_A': [200.0, 500.0, 1000.0, 2000.0, 4000.0], 'D_m': [0.029, 0.063, 0.119, 0.199, 0.321]}


def hairpin(V=363.0, s=0.025, lead_D=LEADS, **kw):
    h = dict(BASE, voltage=V, type='hairpin', hairpin=dict(leg_clearance=s, lead_D=lead_D, **kw))
    return HT.element(h, H_BLOCK, T_LO, P=P)


def test_view_factor_parallel_cylinders():
    assert HT.F_parallel_cylinders(1.0, 2.0) == pytest.approx(0.5 - 1.0 / math.pi, rel=1e-12)   # touching
    assert HT.F_parallel_cylinders(1.0, 200.0) < 0.002
    assert HT.F_parallel_cylinders(1.0, 4.0) < HT.F_parallel_cylinders(1.0, 3.0)


def test_hairpin_electrical():
    el = hairpin()
    assert el['R'] == pytest.approx(363.0 ** 2 / P, rel=1e-12)
    assert el['R_legs'] + el['R_bus'] == pytest.approx(el['R'], rel=1e-12)
    assert el['A_cross'] == pytest.approx(el['rho_e'] * 2 * H_BLOCK / el['R_legs'], rel=1e-12)   # down + up
    assert el['R_bus'] < 0.02 * el['R']
    tube = HT.element(BASE, H_BLOCK, T_LO, P=P)
    assert tube['type'] == 'tube'
    assert el['A_cross'] == pytest.approx(2 * tube['A_cross'] * el['R'] / el['R_legs'], rel=1e-9)   # 2x the tube's


def test_hairpin_spacing_and_radiating_radius():
    el = hairpin(s=0.04)
    assert el['D_lead'] == pytest.approx(HT.lead_diameter(HT.hairpin_settings(
        dict(hairpin=dict(lead_D=LEADS))), P / 363.0), rel=1e-12)
    assert el['pitch'] == pytest.approx(max(el['D'], el['D_lead']) + 0.04, rel=1e-12)
    assert el['r_h'] == pytest.approx(el['D'] * (1 - HT.F_parallel_cylinders(el['D'] / 2, el['pitch'])), rel=1e-12)
    no_leads = hairpin(lead_D=None)                                   # leads not modeled: the legs set the pitch
    assert no_leads['pitch'] == pytest.approx(no_leads['D'] + 0.025, rel=1e-12)


def test_bus_bar_no_hotter_than_legs():
    el = hairpin()
    q_leg = el['P'] * el['R_legs'] / el['R'] / (2 * math.pi * el['D'] * H_BLOCK)        # W/m2 of leg surface
    q_bus = el['P_bus'] / (4 * el['bus_side'] * el['pitch'])                            # current path = pitch
    assert q_bus <= q_leg * (1 + 1e-9) or el['bus_side'] == pytest.approx(HT.HAIRPIN_DEFAULTS['bus_t_min'])
    assert el['m_bus'] == pytest.approx(HT.HAIRPIN_DEFAULTS['bus_density'] * el['bus_side'] ** 2 * el['bus_L'])


def test_cavity_round_trip():
    for el in (hairpin(), HT.element(BASE, H_BLOCK, T_LO, P=P)):
        for g in (0.025, 0.1, 0.3):
            cav = HT.cavity(el, HT.cavity_min_rcav(el, g))
            assert cav['gap'] == pytest.approx(g, abs=1e-12)
            if el['type'] == 'hairpin':
                assert cav['a'] == pytest.approx(el['pitch'] + el['D'] + 2 * g)
                assert cav['b'] == pytest.approx(el['D'] + 2 * g)
            else:
                assert cav['a'] == pytest.approx(2 * (el['r_h'] + g)) and cav['b'] == pytest.approx(cav['a'])


def test_element_mass_counts_both_legs():
    el = hairpin()
    assert HT.element_mass(el, 10.0) == pytest.approx(2 * el['A_cross'] * 10.0 * el['density'])


def test_tube_unchanged():
    el = HT.element(dict(BASE, voltage=100.0), H_BLOCK, T_LO, P=P)     # fixed-wall regime
    A = el['rho_e'] * H_BLOCK / (100.0 ** 2 / P)
    assert el['A_cross'] == pytest.approx(A)
    assert el['t'] == pytest.approx(0.005) and el['D'] == pytest.approx(A / (math.pi * 0.005) + 0.005)


def _opt_cfg(kind, V=363.0, E=7.5, mech=0.025):
    opt = copy.deepcopy(O.OPT_DEFAULTS)
    opt['geometry'].update(heater_arc_V_per_in=E, heater_gap_mech=mech, heater_min_gap=None)
    cfg = {'heater': dict(BASE, voltage=V, type=kind)}
    return opt, cfg


def test_gaps_center_tapped():
    opt, cfg = _opt_cfg('hairpin', V=363.0, E=7.5)
    assert O.heater_gap(opt, cfg) == pytest.approx(0.5 * 363.0 / 7.5 * 0.0254)     # a leg is <= V/2 from the wall
    assert O.leg_clearance(opt, cfg) == pytest.approx(363.0 / 7.5 * 0.0254)        # legs V apart
    opt, cfg = _opt_cfg('tube', V=363.0, E=7.5)
    assert O.heater_gap(opt, cfg) == pytest.approx(363.0 / 7.5 * 0.0254)           # tube: as before
    opt, cfg = _opt_cfg('hairpin', V=363.0, E=1000.0)
    assert O.heater_gap(opt, cfg) == pytest.approx(0.025) and O.leg_clearance(opt, cfg) == pytest.approx(0.025)


def test_webs_rect_matches_square():
    d, S, S_h = 1.9, 1.4, 0.4
    for pat in LY.PATTERNS:
        r, w = LY.webs(pat, S, S_h, d, rot=0.0)
        r2, hr, w2 = LY.webs_rect(pat, S, S_h, S_h, d, rot=0.0, hrot=0.0)
        for k in w:
            assert w2[k] == pytest.approx(w[k], abs=1e-12)


def test_lead_table_d_hot():
    from thermal.heater_leads import LeadTable, TABLE_KEYS
    rows = []
    for I in (0.5, 1.0, 2.0):
        for t in (0.5, 1.0):
            for T in (2000.0, 2600.0):
                r = {k: 1.0 * I for k in TABLE_KEYS}
                r.update(I_kA=I, t_top=t, T_max_C=T, ok=True, feasible=True, d=[0.1 * I ** 0.8 * (1 + 0.1 * t), 0.025, 0.04])
                rows.append(r)
    lt = LeadTable({'key': 'x', 'grid': {'I_kA': [0.5, 1.0, 2.0], 't_top': [0.5, 1.0], 'T_max_C': [2000.0, 2600.0]},
                    'rows': rows, 'scenario': None, 'elec_price': 25.0})
    assert lt.d_hot(1000.0, 1.0, 2600.0) == pytest.approx(0.1 * 1.1)
    assert lt.d_hot(math.sqrt(0.5 * 1.0) * 1e3, 0.5, 2000.0) == pytest.approx(0.1 * (0.5 ** 0.5) ** 0.8 * 1.05, rel=1e-9)


RUN = os.environ.get('HAIRPIN_RUN')


@pytest.mark.skipif(not RUN, reason='set HAIRPIN_RUN to a finished run folder')
def test_in_model():
    ri = json.load(open(os.path.join(RUN, 'report_inputs.json')))
    opt = ri['opt']
    opt['leads']['table'] = os.path.join(RUN, 'lead_table.json')
    opt['layout']['pattern'] = ri['best']['design'].get('layout') or 'hex6'
    d = dict(ri['best']['design'])
    tube = O.evaluate(d, ri['base_yaml'], opt)
    if os.environ.get('HAIRPIN_TUBE_F'):
        assert tube['f'] == pytest.approx(float(os.environ['HAIRPIN_TUBE_F']), rel=1e-9)
    opt_h = O.merge(opt, {'heater': {'type': 'hairpin'}})
    hp = O.evaluate(dict(d, heater_gap=0.10), ri['base_yaml'], opt_h)
    assert hp['feasible'], hp.get('violations')
    el = hp['heater']['element']
    assert el['type'] == 'hairpin' and hp['heater_cavity_a'] > hp['heater_cavity_b']
    assert 'cfc_bus' in hp['heater_cost_parts']
    from thermal.cycle import run_cycle
    cfg, kw = O.cycle_setup(ri['base_yaml'], dict(design=dict(hp['design']), T_min_C=hp['T_min_C']), opt_h)
    cy = run_cycle(cfg, opt=opt_h, cycle_hr=8760.0 / opt['economics']['cycles_per_year'], verbose=False, **kw)
    assert cy.hm.element['V'] == pytest.approx(d['heater_V'])         # the design's voltage, not the scenario's
    assert cy.hm.element['type'] == 'hairpin'
