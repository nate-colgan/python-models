"""Tests of the sensitivity runner (thermal/sensitivity.py) and its model-side settings (2026-12-25):
opt['yaml_overrides'], opt['properties'], the gray_const / IG210_scaled emitter options, the batch's
lead_table_file, the R_sub cell table, the workbook reader and the dry run.

    pytest tests/test_sensitivity.py -q
The in-model tests use SENS_RUN (default opt_runs/20261222_151041_p25_noak_all; skipped if absent); the dry run
uses SENS_INPUTS (default opt_runs/20261223_151226_p0_noak_all, a run folder whose inputs stand in for
opt_runs/sensitivity_inputs.json).
"""
import copy
import json
import multiprocessing as mp
import os
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
import yaml

from thermal import batch as B
from thermal import optimize as O
from thermal import properties as P
from thermal import sensitivity as S

WB = os.path.join('docs', 'Tinless_model_assumptions v6.xlsx')
RUN = os.environ.get('SENS_RUN', 'opt_runs/20261222_151041_p25_noak_all')
INPUTS = os.environ.get('SENS_INPUTS', 'opt_runs/20261223_151226_p0_noak_all')
need_wb = pytest.mark.skipif(not os.path.exists(WB), reason=f"{WB} not found")
need_run = pytest.mark.skipif(not os.path.exists(os.path.join(RUN, 'report_inputs.json')), reason=f"{RUN} not found")
need_inputs = pytest.mark.skipif(not os.path.exists(os.path.join(INPUTS, 'report_inputs.json')),
                                 reason=f"{INPUTS} not found")


@pytest.fixture(autouse=True)
def _reset_props():
    P.apply_overrides(None)
    yield
    P.apply_overrides(None)


@pytest.fixture(scope='module')
def wb():
    return S.read_workbook(WB)


@pytest.fixture(scope='module')
def base_cfg():
    with open('tinless_optim_input.yaml') as fh:
        return yaml.safe_load(fh)


# ------------------------------------------------------------------ workbook reader
@need_wb
def test_reader_tests_table(wb):
    g = S.tests_by_id(wb, included_only=False)
    assert sorted(k for k in g if isinstance(k, int)) == list(range(1, 46))
    assert len(g[5]) == 2 and len(g[6]) == 2 and len(g[25]) == 2 and len(g[1]) == 1
    assert g[5][0]['first'] and not g[5][1]['first']
    assert g[1][0]['key'] == 'table:ss_R_sub' and g[1][0]['method'] == 'Re-optimize'
    assert g[7][0]['to_units'] == '35/x' and S.row_value(g[7][0], 'bear') == pytest.approx(1.0)
    assert S.row_value(g[7][0], 'bull') == pytest.approx(100.0)
    assert g[26][0]['include'] is False and 26 not in S.tests_by_id(wb)
    assert g[12][0]['bear'] == 'gray_const:0.95' and S.row_value(g[12][0], 'bull') == 'IG210_scaled:2.0:0.8'
    assert g[21][0]['lead_table'] == 'rebuild' and g[2][0]['lead_table'] == 'baseline'
    assert S.row_value(g[21][0], 'medium') == pytest.approx(2973.15)
    assert g[18][0]['method'] == S.BINDING_METHOD
    nis = {r['key']: r for r in wb['not_in_study'] if r.get('key')}
    assert nis['opt:cells.case']['medium'] == '2J_SS_bear' and nis['opt:heater.type']['medium'] == 'tube'
    assert nis['opt:objective.standing_max']['medium'] == 1


@need_wb
def test_reader_design_budget_settings(wb):
    d = {r['id']: r for r in wb['design']}
    assert len(d) == 14
    assert d['D3']['method'] == 'Pinned re-optimize' and d['D3']['low'] == 6 and d['D3']['high'] == 7.5
    assert d['D3']['low_typed'] and not d['D1']['low_typed']          # D1 low is a formula
    assert d['D10']['low'] == 2300 and d['D10']['high'] is None
    assert d['D13']['method'] == 'From the run log' and d['D6']['include'] is False
    assert d['D1']['step'] == pytest.approx(0.05)
    assert S.budget_value(wb, 'hours per re-optimization') == pytest.approx(1.75)
    assert S.budget_value(wb, 'binding') == 4 and S.budget_value(wb, 'quick pass') == pytest.approx(4.5)
    st = wb['settings']
    assert st['scenario'] == 'NOAK' and st['workers'] == 32 and st['quick_designs'] == 10
    assert st['null_case'] is True and st['baseline_run'] is None and st['seed_frac'] == pytest.approx(0.3)
    assert st['out_dir'] == 'opt_runs/sensitivity_<date>'


@need_wb
def test_reader_finds_columns_by_header(tmp_path):
    import openpyxl
    p = tmp_path / 'moved.xlsx'
    shutil.copy(WB, p)
    w = openpyxl.load_workbook(p)
    w[S.TESTS_SHEET].insert_cols(3)                  # every column from C on moves right by one
    w.save(p)
    r = S.read_workbook(str(p))
    g = S.tests_by_id(r, included_only=False)
    assert g[2][0]['key'] == 'opt:costs.cell_per_cm2' and g[2][0]['medium'] == pytest.approx(1.87)
    assert r['cols']['key'] == 21                    # T -> U


# ------------------------------------------------------------------ key application
def test_unit_expr():
    assert S.unit_expr('35/x', 3.5) == pytest.approx(10.0)
    assert S.unit_expr('x+273.15', 2700) == pytest.approx(2973.15)
    assert S.unit_expr('x*1e6', 2.81) == pytest.approx(2.81e6)
    assert S.unit_expr('(x - 1) ** 2', 3) == pytest.approx(4.0)
    assert S.unit_expr(None, 5) == 5
    for bad in ('__import__("os")', 'x.real', 'y + 1', 'abs(x)'):
        with pytest.raises(ValueError):
            S.unit_expr(bad, 1.0)


def test_yaml_list_path(base_cfg):
    ov = S.yaml_overrides(base_cfg, {'emissivity_tables.0.value.*.2': 0.05, 'powerstick.f_active': 0.85})
    tab = ov['emissivity_tables']
    old = base_cfg['emissivity_tables']
    assert len(tab) == len(old) and [row[2] for row in tab[0]['value']] == [0.05] * len(old[0]['value'])
    for new, was in zip(tab[0]['value'], old[0]['value']):
        assert new[:2] == was[:2] and new[3:] == was[3:]
    assert ov['powerstick'] == {'f_active': 0.85}
    assert base_cfg['emissivity_tables'] == old      # not changed in place
    cfg = O.case_cfg(base_cfg, {'yaml_overrides': ov})
    assert cfg['powerstick']['f_active'] == 0.85 and cfg['emissivity_tables'] == tab
    assert cfg['powerstick'].get('f_bare') == base_cfg['powerstick'].get('f_bare')


@pytest.fixture(scope='module')
def ctx(base_cfg):
    st = dict(S.SETTINGS_DEFAULTS)
    return S.Context(dict(base_cfg=base_cfg, opt_inputs={}, lead_inputs={}, lead_table={}), st)


def test_scale_and_prefixes(ctx):
    row = dict(row=1, key='scale:opt:tank_costs.floor_per_m2;opt:tank_costs.tie_grid;opt:costs.shade_motor',
               bear=1.5, medium=1, bull=0.7, to_units=None)
    ch = S.row_changes(ctx, row, 'bear')
    for k in ('opt:tank_costs.floor_per_m2', 'opt:tank_costs.tie_grid', 'opt:costs.shade_motor'):
        assert ch[k] == pytest.approx(1.5 * float(ctx.effective(k)))
    assert ctx.effective('opt:tank_costs.tie_grid') == pytest.approx(1500.0)       # central of the triple
    case = S.build_case(ctx, dict(ch, **{'prop:storage_k': 40, 'lead:materials.tungsten.cost_per_m3': 5e6,
                                         'yaml:powerstick.f_active': 0.85}))
    ov = case['overrides']
    assert ov['tank_costs']['tie_grid'] == pytest.approx(2250.0)
    assert ov['properties'] == {'storage_k': 40.0}
    assert ov['yaml_overrides'] == {'powerstick': {'f_active': 0.85}}
    assert case['lead_inputs']['materials']['tungsten']['cost_per_m3'] == 5e6 and case['rebuild_lead']
    assert ctx.effective('lead:materials.copper.cost_per_m3') == pytest.approx(110000.0)
    assert ctx.effective('prop:thermax_k_mult') == 1.0
    opt = S.case_opt(ctx, case)                     # through the batch's case_inputs / build_opt
    assert opt['tank_costs']['tie_grid'] == pytest.approx(2250.0) and opt['properties'] == {'storage_k': 40.0}


def test_rsub_table_mocked(ctx, monkeypatch, tmp_path):
    from thermal import ss_tandem as SS
    monkeypatch.setattr(SS, 'TABLE_FILE', str(tmp_path / 'ss_tandem_2J.npz'))
    calls = []

    def fake_run(args, capture_output=True, text=True):
        calls.append(args)
        out = args[args.index('--out') + 1]
        open(out, 'wb').close()
        open(os.path.splitext(out)[0] + '_design.csv', 'w').close()

        class R:
            returncode, stdout, stderr = 0, '', ''
        return R()
    monkeypatch.setattr(S.subprocess, 'run', fake_run)
    case = S.build_case(ctx, {'table:ss_R_sub': 0.95})
    path = case['overrides']['cells']['table']
    assert os.path.basename(path) == 'ss_tandem_2J_bear_Rsub0.95.npz'         # NOAK: the bear cells
    pj = json.load(open(calls[0][calls[0].index('--params') + 1]))
    assert pj['R_sub'] == 0.95 and pj['T_sink_C'] == S.cell_params('2J_SS_bear')['T_sink_C']
    S.build_case(ctx, {'table:ss_R_sub': 0.95})
    assert len(calls) == 1                          # cached by (case, R_sub)


# ------------------------------------------------------------------ model-side settings
def test_properties_in_spawned_worker(base_cfg):
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(1, mp_context=ctx) as ex:
        k40 = ex.submit(S._props_probe, (base_cfg, {'properties': {'storage_k': 40, 'thermax_k_mult': 2}})).result()
        k20 = ex.submit(S._props_probe, (base_cfg, {})).result()
    assert k40[0] == 40.0 and k40[1] == 1450.0 and k40[3] == pytest.approx(2 * k20[3])
    assert k20[:3] == (20.0, 1450.0, 2000.0)
    with pytest.raises(ValueError):
        P.apply_overrides({'storage_kk': 1})


def test_thermax_mult_reaches_integral_and_plant2d():
    from thermal import plant2d as PL
    k1, I1 = P.thermax_tcx(1500.0), P.thermax_tcx_integral(400.0, 1500.0)
    T1 = PL._thermax_profile(np.array([1.0, 1.5, 2.0]), 1.0, 2.0, 1500.0, 5.0, 25.0)
    P.apply_overrides({'thermax_k_mult': 1.25})
    assert P.thermax_tcx(1500.0) == pytest.approx(1.25 * k1)
    assert P.thermax_tcx_integral(400.0, 1500.0) == pytest.approx(1.25 * I1)
    T2 = PL._thermax_profile(np.array([1.0, 1.5, 2.0]), 1.0, 2.0, 1500.0, 5.0, 25.0)
    assert T2[0] == pytest.approx(1500.0) and T2[-1] > T1[-1]          # more conductive: hotter outer face
    P.apply_overrides(None)
    assert P.thermax_tcx(1500.0) == pytest.approx(k1)


def test_bed_table_follows_storage_k():
    from thermal import bed
    name = next(iter(bed.MATERIALS))
    k20 = bed.bed_k_fn(name)(1800.0)
    P.apply_overrides({'storage_k': 40})
    k40 = bed.bed_k_fn(name)(1800.0)
    P.apply_overrides(None)
    assert k40 > k20 and bed.bed_k_fn(name)(1800.0) == pytest.approx(k20)


def test_emitter_options():
    wl = np.array([0.8, 1.5, 3.0, 10.0])
    base = P.eps_graphite_IG210(wl)
    assert np.allclose(P.emitter_function('IG210_spectral')(wl, 2000.0), base)
    assert np.allclose(P.emitter_function('gray_const:0.95')(wl, np.array([[1500.0], [2000.0]])), 0.95)
    sc = P.emitter_function('IG210_scaled:2.0:0.8')(wl, 2000.0)
    assert np.allclose(sc[:2], base[:2]) and np.allclose(sc[2:], 0.8 * base[2:])
    g = P.graphite_emissivity({'graphite_emissivity': {'emitter': 'IG210_scaled:2.0:0.8'}})
    assert g.names['emitter'] == 'IG210_scaled:2.0:0.8'
    for bad in ('gray_const:x', 'IG210_scaled:2', 'gray'):
        with pytest.raises(ValueError):
            P.graphite_emissivity({'graphite_emissivity': {'emitter': bad}})


def test_lead_table_file_hash(tmp_path):
    st = dict(B.SETTINGS_DEFAULTS)
    h0 = B._lead_hash(st, {}, {}, False)
    p = tmp_path / 'lt.json'
    p.write_text('{"a": 1}')
    h1 = B._lead_hash(dict(st, lead_table_file=str(p)), {}, {}, False)
    p.write_text('{"a": 2}')
    h2 = B._lead_hash(dict(st, lead_table_file=str(p)), {}, {}, False)
    assert len({h0, h1, h2}) == 3
    assert B._lead_hash(dict(st, lead_table_file=None), {}, {}, False) == h0     # unset: as before


def test_lead_table_key_includes_overrides(base_cfg):
    from thermal import heater_leads as HL
    k0 = HL.table_key(base_cfg, {})
    assert HL.table_key(base_cfg, {'yaml_overrides': {}}) == k0                  # empty: the old key
    assert HL.table_key(base_cfg, {'properties': {'thermax_k_mult': 1.25}}) != k0
    assert HL.table_key(base_cfg, {'yaml_overrides': {'heater': {'max_temperature': 2873.15}}}) != k0


@need_run
def test_yaml_override_changes_result_and_inputs_key():
    ri = json.load(open(os.path.join(RUN, 'report_inputs.json')))
    opt = O.merge(ri['opt'], {'leads': {'table': os.path.join(RUN, 'lead_table.json')}, 'layout': {'pattern': 'hex6'}})
    d = dict(ri['best']['design'])
    o2 = O.merge(opt, {'yaml_overrides': {'powerstick': {'f_active': 0.85}}})
    assert B.inputs_key(o2) != B.inputs_key(opt)
    assert B.inputs_key(O.merge(opt, {'properties': {'storage_k': 40}})) != B.inputs_key(opt)
    f0 = O.evaluate(d, ri['base_yaml'], opt)['f']
    f1 = O.evaluate(d, ri['base_yaml'], o2)['f']
    f2 = O.evaluate(d, ri['base_yaml'], O.merge(opt, {'properties': {'storage_k': 20.0}}))['f']   # = the default
    assert f1 != f0
    assert f2 == f0


# ------------------------------------------------------------------ dry run
@need_wb
@need_inputs
def test_dry_run(capsys):
    out = S.dry_run(WB, INPUTS)
    ch = {ln.split()[2]: ln for ln in out.splitlines() if ln.strip().startswith('row') and 'CHANGED' in ln}
    assert 'opt:geometry.heater_arc_V_per_in' in ch and '1000' in ch['opt:geometry.heater_arc_V_per_in'] \
        and 'Medium 100 ' in ch['opt:geometry.heater_arc_V_per_in']
    assert 'opt:geometry.T_cap_C' in ch and '2600' in ch['opt:geometry.T_cap_C']
    assert 'opt:objective.standing_max' in ch and '1.5' in ch['opt:objective.standing_max']
    assert 'yaml:heater.max_temperature' not in ch                   # 2973.15 vs 2973: within the tolerance
    tot = float(out.split('projected total ')[1].split(' h')[0])
    assert tot <= 168 * 0.9
    s = S.Study(WB, inputs=INPUTS, tiny=True)
    s.make_plan()
    assert {it['key'] for it in s.plan['items'] if it['kind'] == 'reopt'} == {
        'reopt-2-bear', 'reopt-2-bull', 'reopt-7-bear', 'reopt-7-bull'}
