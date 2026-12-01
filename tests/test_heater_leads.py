"""Heater lead model (thermal/heater_leads.py): conduction, Joule heat, energy balance."""
import math
import os
import warnings

import numpy as np
import pytest
from scipy.integrate import quad

from thermal.build import load_config
from thermal import heater_leads as HL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = load_config(os.path.join(ROOT, 'tinless_model_input.yaml'))
NO_EXCHANGE = {'gap': 10.0, 'eps_wall': 1e-9, 'k_gap': 1e-14, 'r_far': None}


def _ctx(**kw):
    return HL.lead_context(CFG, {'charge_hr': 30.0}, dict({'P_heater': 576e3}, **kw))


def test_pure_conduction_matches_kirchhoff_integral():
    ctx = _ctx(zones=['copper'], **NO_EXCHANGE)
    lead = dict(mats=['copper'], lens=[ctx['L']], d=[0.05], cooled=False)
    s = HL.solve_state(ctx, lead, dict(I=0.0, T_hot=500.0, T_ins_hot=500.0))
    A = math.pi * 0.05 ** 2 / 4
    exact = quad(HL.MATERIALS['copper']['k'], ctx['li']['T_term'], 500.0)[0] * A / ctx['L']
    assert abs(s['Q_hot'] / exact - 1) < 1e-3 and abs(s['Q_end'] / exact - 1) < 1e-3


def test_joule_heat_splits_evenly_with_equal_end_temperatures():
    ctx = _ctx(zones=['copper'], **NO_EXCHANGE)
    lead = dict(mats=['copper'], lens=[ctx['L']], d=[0.05], cooled=False)
    T0 = ctx['li']['T_term']
    s = HL.solve_state(ctx, lead, dict(I=2000.0, T_hot=T0, T_ins_hot=T0))
    assert abs(-s['Q_hot'] / s['Q_J'] - 0.5) < 1e-3 and abs(s['Q_end'] / s['Q_J'] - 0.5) < 1e-3


def test_energy_balance_closes_both_modes():
    ctx = _ctx()
    for cooled in (False, True):
        r = HL.evaluate(ctx, HL.make_lead(ctx, [0.45, 0.12, 0.15], [0.3, 0.4], cooled))
        assert r['ok']
        for st in ('charge', 'idle'):
            s = r[st]
            assert abs(s['balance']) < 1e-3 * max(1.0, abs(s['Q_J']) + abs(s['Q_hot']))


def test_contact_resistance_on_insertion_area():
    """R_c = r_c / (pi D_j x 1.5 D_j); W-Cu fixed 10, actuated 20 micro-ohm cm^2; graphite-W (WC) 0.
    The contact Joule heat is in the lead's Joule heat and the energy balance still closes."""
    ctx = _ctx(zones=['graphite', 'tungsten', 'copper'], P_heater=120e3)          # 2 kA at 60 V
    lead = HL.make_lead(ctx, [0.20, 0.03, 0.06], [0.5, 0.5], False)
    cts = {c['between']: c for c in HL.joint_contacts(ctx, lead)}
    D = cts[('tungsten', 'copper')]['D_j']
    assert abs(D - 0.03) < 1e-12
    assert abs(cts[('tungsten', 'copper')]['R_c'] - 10e-10 / (math.pi * 1.5 * D * D)) < 1e-15
    assert cts[('graphite', 'tungsten')]['R_c'] == 0.0
    r = HL.evaluate(ctx, lead)
    s = r['charge']
    assert r['ok']
    assert abs(s['Q_contact'] - ctx['I'] ** 2 * cts[('tungsten', 'copper')]['R_c']) < 1e-9 * max(1, s['Q_contact'])
    assert abs(s['balance']) < 1e-3 * max(1.0, abs(s['Q_J']) + abs(s['Q_hot']))
    act = HL.joint_contacts(_ctx(zones=['graphite', 'tungsten', 'copper'], P_heater=120e3,
                                 idle_break_after='tungsten'), lead)
    assert [c['R_c'] for c in act if c['actuated']][0] == pytest.approx(2 * cts[('tungsten', 'copper')]['R_c'])


def test_tungsten_minimum_diameter_and_socket():
    """Tungsten bars >= 25 mm (bounds and make_lead); a thinner neighbour is widened to hold it."""
    ctx = _ctx(zones=['graphite', 'tungsten', 'copper'])
    lead = HL.make_lead(ctx, [0.20, 0.010, 0.020], [0.5, 0.5], False)
    assert lead['d'][1] == pytest.approx(0.025) and lead['d'][2] >= 0.025 - 1e-12
    assert all(dj >= 0.025 - 1e-12 for dj in lead['d_joint'])


def test_actuated_joint_limited_to_150C_on_both_faces():
    """The idle-disconnect joint (W-Cu): limit break_T_max closed (charge) and on the socket face open
    (idle); a joint low in the insulation is over it, one near the cold top is not. The withdrawn pin's
    temperature is reported, not limited."""
    out = {}
    for name, fr in (('high', [0.5, 0.97]), ('low', [0.05, 0.05])):   # W-Cu joint near the top / low
        ctx = _ctx(zones=['graphite', 'tungsten', 'copper'], P_heater=120e3, idle_break_after='tungsten')
        lead = HL.make_lead(ctx, [0.30, 0.04, 0.08], fr, False)
        r = HL.evaluate(ctx, lead)
        assert r['ok']
        js = {st: [j for j in r[st]['T_joint'] if j['actuated']][0] for st in ('charge', 'idle')}
        assert all(j['limit'] <= 150 + 273.15 + 1e-9 for j in js.values())
        assert js['idle']['T_pin'] is not None and js['charge']['T_pin'] is None
        out[name] = (max(j['T'] for j in js.values()), r['viol_K'])
    assert out['low'][0] > 150 + 273.15 and out['low'][1] > out['low'][0] - 150 - 273.15 - 1e-6
    assert out['high'][0] < out['low'][0]


def test_water_cooling_cost_only_on_cooled_leads():
    """cooling_cost_per_heater / n_leads (x soft costs) on a water-cooled last zone, nothing passive;
    the lead table carries it per lead for the optimizer only when the table is water-cooled."""
    ctx = _ctx(cooling_cost_per_heater=5000.0, n_leads=2)
    soft = 1 + ctx['soft']
    x = ([0.45, 0.12, 0.15], [0.3, 0.4])
    rc = HL.evaluate(ctx, HL.make_lead(ctx, *x, True))
    rp = HL.evaluate(ctx, HL.make_lead(ctx, *x, False))
    assert abs(rc['capex_parts']['cooling'] - 2500.0 * soft) < 1e-6
    assert rp['capex_parts']['cooling'] == 0.0
    assert HL.TABLE_DEFAULTS['cooled'] is False


def test_comparison_chart_segments_sum_to_lifetime_cost():
    """lead_compare's cost bars: the segments (net Joule + storage drain merged) end at the total."""
    from thermal.lead_compare import cost_segments
    ctx = _ctx(idle_break_after='graphite')
    r = HL.evaluate(ctx, HL.make_lead(ctx, [0.45, 0.12, 0.15], [0.3, 0.4], False))
    seg = cost_segments(r)
    assert abs(sum(seg.values()) - r['total']) < 1e-6 * r['total']
    assert 'storage_heat' not in seg and seg['joule_net'] > 0


def test_element_section_graphite_lead_runs_away():
    """The element's own cross-section continued through the top insulation cannot carry the
    current: 9.6 kA in a 158 mm graphite bar has no steady state below the runaway limit."""
    ctx = _ctx()
    r = HL.evaluate(ctx, HL.baseline_lead(ctx))
    assert not r['ok']


def test_zone_lengths_respect_minimum():
    ctx = _ctx()
    mz = ctx['li']['min_zone_len']
    for fr in ([0.0, 0.0], [1.0, 1.0], [0.3, 0.6]):
        lead = HL.make_lead(ctx, [0.3, 0.1, 0.2], fr, False)
        assert min(lead['lens']) >= mz - 1e-12 and abs(sum(lead['lens']) - ctx['L']) < 1e-12
    lead = HL.make_lead(ctx, [0.3, 0.2], [0.5], False, zones=['graphite', 'copper'])
    assert lead['mats'] == ['graphite', 'copper'] and abs(sum(lead['lens']) - ctx['L']) < 1e-12


def test_joint_above_colder_material_limit_is_a_violation():
    """A passive graphite / copper lead with a short graphite zone puts the joint far above the
    copper limit: the joint check must report it."""
    ctx = _ctx()
    r = HL.evaluate(ctx, HL.make_lead(ctx, [0.4, 0.3], [0.1], False, zones=['graphite', 'copper']))
    j = r['charge']['T_joint'][0]
    assert j['between'] == ('graphite', 'copper') and j['limit'] == ctx['mats']['copper']['T_max']
    assert j['T'] > j['limit'] and r['viol_K'] >= j['T'] - j['limit'] - 1e-9 and not r['feasible']


def test_thermax_profile_carries_uniform_flux():
    """Undisturbed Thermax: steady 1-D, so k(T_w) dT_w/dx is the same at every height and the
    hot face is at the block T_max."""
    from thermal.properties import thermax_tcx
    ctx = _ctx()
    T_hot = ctx['charge']['T_ins_hot']
    assert abs(T_hot - ctx['T_max']) < 1e-9 and ctx['idle']['T_ins_hot'] == T_hot
    x = np.linspace(0, ctx['L'], 2001)
    Tw, w = HL._ins(ctx, T_hot, x)
    q = -thermax_tcx(0.5 * (Tw[1:] + Tw[:-1])) * np.diff(Tw) / np.diff(x)
    assert abs(Tw[0] - T_hot) < 1e-6 and abs(Tw[-1] - ctx['li']['T_ins_cold']) < 1e-6
    assert q.std() / q.mean() < 1e-3
    assert w[0] == 0 and abs(w[-1] - 1) < 1e-12


def test_idle_open_joint_cuts_idle_heat_and_balances():
    """Opening the graphite / tungsten joint while idle: the energy balance still closes and the
    heat rejected at the cooled copper falls; charging is unchanged."""
    lead = None
    out = {}
    for after in (None, 'graphite'):
        ctx = _ctx(idle_break_after=after)
        lead = HL.make_lead(ctx, [0.45, 0.12, 0.12], [0.6, 0.1], True)
        out[after] = HL.evaluate(ctx, lead)
    c, b = out[None], out['graphite']
    assert b['idle']['open_joint'] is not None and c['idle']['open_joint'] is None
    assert abs(b['idle']['balance']) < 1e-3 * max(1.0, abs(b['idle']['Q_hot']))
    assert b['idle']['Q_rej'] < 0.5 * c['idle']['Q_rej']
    # charging differs only by the actuated joint's contact resistance (closed, r_actuated)
    assert abs(b['charge']['Q_rej'] - c['charge']['Q_rej']) < 1e-3 * c['charge']['Q_rej']


def test_lead_table_interpolation_per_ampere():
    """LeadTable: values stored per ampere, linear in t_top / T_max and in I, clamped outside."""
    grid = dict(I_kA=[4.0, 10.0], t_top=[1.0, 2.0], T_max_C=[1800.0, 2400.0])
    rows = []
    for I in grid['I_kA']:
        for t in grid['t_top']:
            for T in grid['T_max_C']:
                per_A = 10.0 + 2.0 * t + 0.01 * (T - 1800.0) + 0.1 * (I - 4.0)   # $ per A
                rows.append(dict(I_kA=I, t_top=t, T_max_C=T, ok=True, feasible=True,
                                 **{k: per_A * I * 1e3 for k in HL.TABLE_KEYS}))
    lt = HL.LeadTable(dict(key='test', grid=grid, rows=rows, scenario=None, elec_price=75.0))
    r = lt(7e3, 1.5, 2100.0)
    exact = (10.0 + 3.0 + 3.0 + 0.3) * 7e3
    assert abs(r['total'] - exact) < 1e-6 * exact and not r['clamped']
    r = lt(20e3, 5.0, 2100.0)               # current and t_top above the grid: per-A values at the edge
    assert r['clamped'] and abs(r['total'] - (10.0 + 4.0 + 3.0 + 0.6) * 20e3) < 1e-6 * r['total']
    assert 'I = 4 kA' in lt.summary()


def test_optimizer_loads_lead_table(tmp_path):
    """optimize.lead_table: None without a table; with opt['leads']['table'] a LeadTable (cached)."""
    import json
    from thermal import optimize as O
    assert O.lead_table(O.OPT_DEFAULTS) is None
    grid = dict(I_kA=[4.0, 10.0], t_top=[1.0, 2.0], T_max_C=[1800.0, 2400.0])
    rows = [dict(I_kA=I, t_top=t, T_max_C=T, ok=True, feasible=True, **{k: 5.0 * I * 1e3 for k in HL.TABLE_KEYS})
            for I in grid['I_kA'] for t in grid['t_top'] for T in grid['T_max_C']]
    path = tmp_path / 'lt.json'
    path.write_text(json.dumps(dict(key='t', grid=grid, rows=rows, scenario=None, elec_price=75.0)))
    opt = O.merge(O.OPT_DEFAULTS, {'leads': {'table': str(path)}})
    lt = O.lead_table(opt)
    assert lt is O.lead_table(opt) and abs(lt(6e3, 1.5, 2000.0)['total'] - 5.0 * 6e3) < 1e-6


def test_profile_joints_match_and_taper_is_limited():
    """Both sides of a joint share its contact diameter; a zone widens from a joint at no more than
    taper_deg (half-angle) up to its body diameter; volumes integrate the profile."""
    ctx = _ctx(taper_deg=60.0)
    lead = HL.make_lead(ctx, [0.40, 0.10, 0.20], [0.5, 0.5], True, fj=[0.5, 1.0])
    edges = np.concatenate([[0.0], np.cumsum(lead['lens'])])
    assert abs(lead['d_joint'][0] - 0.05) < 1e-12 and abs(lead['d_joint'][1] - 0.10) < 1e-12
    for j, xj in enumerate(edges[1:-1]):
        lo = HL.lead_profile(lead, np.array([xj - 1e-9]))[1][0]
        hi = HL.lead_profile(lead, np.array([xj + 1e-9]))[1][0]
        assert abs(lo - lead['d_joint'][j]) < 1e-6 and abs(hi - lead['d_joint'][j]) < 1e-6
    xs = np.linspace(1e-9, ctx['L'] - 1e-9, 20001)
    D = HL.lead_profile(lead, xs)[1]
    slope = np.abs(np.diff(D) / np.diff(xs)) / 2                     # dr/dx
    assert slope.max() <= math.tan(math.radians(60.0)) * (1 + 1e-6)
    # graphite: body 0.40 m narrowing to the 0.05 m joint over (0.40 - 0.05) / (2 tan 60) m
    t2 = 2 * math.tan(math.radians(60.0))
    Lg, lt = lead['lens'][0], (0.40 - 0.05) / t2
    cone = math.pi / 12 * lt * (0.40 ** 2 + 0.40 * 0.05 + 0.05 ** 2)
    exact = math.pi * 0.40 ** 2 / 4 * (Lg - lt) + cone
    assert abs(HL.zone_volumes(lead)[0] / exact - 1) < 1e-3


def test_lead_energies_plant_totals():
    """optimize.lead_energies (optimizer + cycle ledger): per-lead table powers x leads x phase hours;
    rejected heat counts only where > 0."""
    from thermal import optimize as O
    vals = dict(Q_J_charge=7000.0, drain_charge=-3000.0, drain_idle=450.0, Q_rej_charge=4000.0, Q_rej_idle=-10.0)

    class FakeTable:
        def __call__(self, I, t_top, T_max_C):
            self.args = (I, t_top, T_max_C)
            return dict(vals, I_kA=I / 1e3)

    lt = FakeTable()
    opt = O.merge(O.OPT_DEFAULTS, {'leads': {'n_per_heater': 2}})
    t_ch, t_off, N = 30 * 3600.0, 138 * 3600.0, 10
    le = O.lead_energies(lt, opt, 360e3, 60.0, 1.4, 2250.0, t_ch, t_off, N)
    assert lt.args == (6000.0, 1.4, 2250.0) and le['n'] == 20 and le['I'] == 6000.0
    assert le['P_J'] == 2 * 7000.0
    assert abs(le['E_joule'] - 20 * 7000.0 * t_ch) < 1e-6
    assert abs(le['E_drain'] - 20 * (-3000.0 * t_ch + 450.0 * t_off)) < 1e-6
    assert abs(le['E_rej'] - 20 * 4000.0 * t_ch) < 1e-6
    try:
        O.heater_voltage({}, {'heater': {}})
        assert False, 'no voltage must raise'
    except ValueError:
        pass
    assert O.heater_voltage({'V': 80.0}, {'heater': {'voltage': 60.0}}) == 80.0


def test_scenario_sets_heater_voltage_everywhere():
    """Pilot 60 / FOAK 80 / NOAK 100 V reaches the design config, the lead context (current) and the
    table key; the voltage-study override wins over the scenario."""
    from thermal import optimize as O
    d = {'L': 4.0, 'H_block': 6.0, 'avg_flux': 10.0, 'T_max_C': 2200.0, 'liner_side': 0.3, 'ps_side': 0.2,
         'shade_thickness': 0.05, 't_side': 1.0, 't_top': 1.0}
    keys = set()
    for sc, V in (('Pilot', 60.0), ('FOAK', 80.0), ('NOAK', 100.0)):
        opt = O.build_opt({'economics': {'cost_scenario': sc}})
        assert O.design_cfg(CFG, d, opt)['heater']['voltage'] == V
        ctx = HL.lead_context(CFG, opt, {'design': None, 'P_heater': 600e3})
        assert ctx['I'] == pytest.approx(600e3 / V)
        keys.add(HL.table_key(CFG, opt))
        o2 = O.merge(opt, {'heater': {'voltage_override': 150.0}})
        assert O.design_cfg(CFG, d, o2)['heater']['voltage'] == 150.0
    assert len(keys) == 3
    no_sc = O.build_opt({})
    assert O.supply_voltage(CFG, no_sc) == float(CFG['heater']['voltage'])
