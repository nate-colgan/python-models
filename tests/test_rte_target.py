"""RTE-target mode (objective.mode 'min_capex'): inputs, ranking, lead-table loss-weight axis, batch cases, and
the RTE trim logic (thermal/optimize.py, thermal/heater_leads.py, thermal/batch.py, thermal/rte_target.py).
Fast checks only: no model runs."""
import os

import numpy as np
import pytest

from thermal import optimize as O
from thermal import batch as B
from thermal import heater_leads as HL
from thermal import rte_target as RT


def test_default_mode_unchanged():
    opt = O.build_opt({})
    assert O.objective_mode(opt) == 'lifetime_cost'
    assert 'lead_w' not in [v[0] for v in O.design_vars(opt)]
    r = dict(feasible=True, lifetime_cost=12.0e6, capex_total=10.0e6, violations={})
    assert O.objective_from(r) == 12.0                       # old records (no obj_cost): lifetime cost
    assert O.objective_from(dict(r, obj_cost=12.0e6)) == 12.0


def test_min_capex_inputs():
    with pytest.raises(ValueError):                          # needs a target
        O.build_opt({'objective': {'mode': 'min_capex'}})
    opt = O.build_opt({'objective': {'mode': 'min_capex', 'rte_target': 0.30}})
    assert O.rte_floor(opt) == 0.30
    names = [v[0] for v in O.design_vars(opt)]
    assert names[-2:] == ['lead_w', 'heater_V'] and len(names) == len(O.VAR_NAMES) + 2   # + heater_V (2026-12-22)
    x = (np.array(O.var_bounds(opt))[:, 0] + np.array(O.var_bounds(opt))[:, 1]) / 2
    d = O.decode(x, opt)
    assert d['lead_w'] == pytest.approx(200.0)
    assert np.allclose(O.encode(d, opt), x, atol=1e-6)
    old = {k: v for k, v in d.items() if k != 'lead_w'}       # a design from an older run: lead_w mid-bounds
    assert O.encode(old, opt)[names.index('lead_w')] == pytest.approx(200.0)
    assert next(v for v in O.with_lead_w(opt, 0.0, 0.0)['design_vars'] if v[0] == 'lead_w')[1:3] == [0.0, 0.0]


def test_overrides_win_over_scenario():
    opt = O.build_opt({'economics': {'cost_scenario': 'NOAK'}, 'overrides': {'costs': {'cell_per_cm2': 0.5},
                                                                             'cells': {'efficiency': 0.5}}})
    assert opt['costs']['cell_per_cm2'] == 0.5 and opt['cells']['efficiency'] == 0.5
    again = O.apply_scenario(opt)                            # evaluate_design applies it again: still wins
    assert again['costs']['cell_per_cm2'] == 0.5 and again['_sources']['costs.cell_per_cm2'] == 'case override'


def test_seed_ranking_min_capex():
    opt = O.build_opt({'objective': {'mode': 'min_capex', 'rte_target': 0.30}})
    d = {'liner_side': 0.3}
    rows = [dict(design=d, capex_total=5.0, RTE=0.29, violations={'rte': 0.03}, feasible=False),
            dict(design=d, capex_total=9.0, RTE=0.31, violations={}, feasible=True),
            dict(design=d, capex_total=7.0, RTE=0.305, violations={}, feasible=True),
            dict(design=d, capex_total=1.0, RTE=0.40, violations={'swing': 1.0}, feasible=False),
            dict(design=d, capex_total=6.0, RTE=0.25, violations={'rte': 0.2}, feasible=False)]
    ranked = O.seed_ranked(rows, opt)
    assert [r['capex_total'] for r in ranked] == [7.0, 9.0, 5.0, 6.0]   # reaching the target by capex, then near misses


def _fake_table(w_axis=True):
    rows = []
    ws = [0.0, 100.0] if w_axis else [None]
    for w in ws:
        for I in (4.0, 10.0):
            for t in (1.0, 2.0):
                for T in (2000.0, 2200.0):
                    k = 1.0 + (w or 0.0) / 100.0             # capex per kA grows with the weight, losses fall
                    vals = dict(total=100.0 * k * I, capex=100.0 * k * I, energy_cost=0.0, material=50.0 * I,
                                joints=10.0 * I, Q_J_charge=1000.0 / k * I, drain_charge=0.0, drain_idle=0.0,
                                Q_rej_charge=0.0, Q_rej_idle=0.0, P_rej_peak=0.0, E_cycle_kWh=5.0 / k * I)
                    rows.append(dict(I_kA=I, t_top=t, T_max_C=T, w=w, ok=True, feasible=True, **vals))
    grid = dict(I_kA=[4.0, 10.0], t_top=[1.0, 2.0], T_max_C=[2000.0, 2200.0])
    if w_axis:
        grid['w'] = [0.0, 100.0]
    return HL.LeadTable(dict(key='test', grid=grid, rows=rows, scenario=None,
                             elec_price=None if w_axis else 75.0, cooling_per_lead=0.0))


def test_lead_table_weight_axis():
    lt = _fake_table()
    assert lt.has_w
    with pytest.raises(ValueError):
        lt(6000.0, 1.5, 2100.0)                               # a weight table needs w
    a, b, m = lt(6000.0, 1.5, 2100.0, w=0.0), lt(6000.0, 1.5, 2100.0, w=100.0), lt(6000.0, 1.5, 2100.0, w=50.0)
    assert a['capex'] == pytest.approx(600.0) and b['capex'] == pytest.approx(1200.0)
    assert m['capex'] == pytest.approx(900.0)                 # linear in w
    assert lt(6000.0, 1.5, 2100.0, w=500.0)['clamped']
    assert 'loss weights' in lt.summary()
    old = _fake_table(w_axis=False)                           # tables without the axis work as before
    assert not old.has_w and old(6000.0, 1.5, 2100.0)['capex'] == pytest.approx(600.0)


def test_batch_rte_cases():
    oi = {'P_rated': 25e6}
    c = B.as_case(dict(scenario='NOAK', P_rated_MW=25, rte_target=0.30, cycle_hr=72, tag='cell0.5',
                       overrides={'costs': {'cell_per_cm2': 0.5}}))
    assert B.case_label(c, oi) == 'NOAK 25 MW RTE 30% 72 h cycle [cell0.5]'
    inputs = B.case_inputs(oi, 'NOAK', None, 25e6, 0.30, B.case_setup(c))
    opt = O.build_opt(inputs)
    assert O.objective_mode(opt) == 'min_capex' and O.rte_floor(opt) == 0.30
    assert opt['economics']['cycles_per_year'] == pytest.approx(8760 / 72)
    assert opt['costs']['cell_per_cm2'] == 0.5                # over the NOAK scenario's
    d = B._run_dir(opt, B.case_setup(c))
    assert '_rte300_noak_25MW_cyc72h_cell0.5' in d
    # same setup, other targets: seeded from each other; another setup: not
    k = B.setup_key(c, oi)
    assert B.setup_key(dict(c, rte_target=0.34), oi) == k
    assert B.setup_key(dict(c, cycle_hr=168), oi) != k
    assert B.case_label(('NOAK', 250), oi) == 'NOAK 25 MW $250/MWh'   # price cases as before


def test_rte_curve_collect_and_plot(tmp_path):
    import json
    import matplotlib
    matplotlib.use('Agg')
    from thermal import rte_curve as RC
    oi = {'P_rated': 25e6, 'duration_hr': 50.0}
    runs = []
    for k, (t, rte, capex, st) in enumerate([(0.0, 0.41, 90e6, 'not limiting'), (0.45, 0.4505, 100e6, 'in band'),
                                             (0.47, 0.4709, 120e6, 'in band')]):
        opt = O.build_opt(B.case_inputs(oi, 'NOAK', None, 25e6, t, {}))
        d = tmp_path / f"run{k}_rte{t * 1000:.0f}"
        d.mkdir()
        (d / 'inputs.json').write_text(json.dumps(dict(opt=opt, batch_case=B.case_name('NOAK', None, 25e6, None, t))))
        (d / 'optimum.json').write_text(json.dumps(dict(RTE=rte, capex_total=capex, capex0=0.8 * capex, trim_status=st,
                                                        N_ps=100, N_h=110, layout='hex3')))
        runs.append(str(d))
    tab = RC.collect(runs)
    assert [r['setup'] for r in tab] == ['NOAK 25 MW'] * 3
    assert tab[1]['capex_per_kW'] == pytest.approx(100e6 / 25e3)
    fig = RC.plot(tab)
    assert len(fig.axes[0].lines) >= 4
    assert RC.save_csv(tab, str(tmp_path / 'c.csv'))


def test_trim_line_search(monkeypatch):
    """RTE rises linearly with t_side along the line; capex too: the trim lands in the band."""
    opt = O.build_opt({'objective': {'mode': 'min_capex', 'rte_target': 0.30, 'rte_tol': 0.001}})
    b = np.array(O.var_bounds(opt))
    i = O.VAR_NAMES.index('t_side')

    def fake(design):
        rte = 0.28 + 0.02 * (design['t_side'] - 1.0)          # 30% at t_side 2.0
        return dict(design=design, RTE=rte, capex_total=100.0 + 10 * design['t_side'], T_min_C=1500.0,
                    feasible=rte >= 0.30, violations={} if rte >= 0.30 else {'rte': 1 - rte / 0.30})

    monkeypatch.setattr(RT, '_eval_many', lambda ds, *a, **k: [fake(d) for d in ds])
    x_best = (b[:, 0] + b[:, 1]) / 2
    x_best[i] = 2.6                                           # 31.2%: above the band
    x_cheap = x_best.copy()
    x_cheap[i] = 1.5                                          # 29%: cheaper, misses only the RTE target
    best_row = dict(fake(O.decode(x_best, opt)), capex_total=126.0)
    rows = [best_row, dict(fake(O.decode(x_cheap, opt)), capex_total=115.0)]
    out = RT.trim(rows, best_row, None, opt, say=lambda m: None)
    assert out['status'] == 'in band' and out['limiting']
    assert 0.30 <= out['row']['RTE'] <= 0.301 + 1e-12
    # not limiting: no cheaper design missed only the RTE target -> kept as it is
    out2 = RT.trim([best_row], best_row, None, opt, say=lambda m: None)
    assert out2['status'] == 'not limiting' and out2['row']['RTE'] == pytest.approx(best_row['RTE'])


def test_max_rte_mode():
    opt = O.build_opt({'objective': {'mode': 'max_rte'}})
    assert O.objective_mode(opt) == 'max_rte' and O.capex_modes(opt) and O.rte_floor(opt) == 0.0
    assert [v[0] for v in O.design_vars(opt)][-2:] == ['lead_w', 'heater_V']
    hi = dict(objective_mode='max_rte', feasible=True, RTE=0.45, capex_total=150e6, obj_cost=150e6, violations={})
    lo = dict(hi, RTE=0.44, capex_total=90e6, obj_cost=90e6)
    tie = dict(hi, capex_total=140e6, obj_cost=140e6)
    assert O.objective_from(hi) < O.objective_from(lo)       # higher RTE wins over $60M less capex
    assert O.objective_from(tie) < O.objective_from(hi)      # same RTE: the cheaper one
    assert O.obj_cost(hi) == 150e6                           # the cost reported is the lifetime capex
    d = {'liner_side': 0.3}
    rows = [dict(design=d, capex_total=5.0, RTE=0.40, violations={'rte': 0.1}),
            dict(design=d, capex_total=9.0, RTE=0.45, violations={'rte': 0.02}),
            dict(design=d, capex_total=1.0, RTE=0.50, violations={'swing': 1.0})]
    assert [r['RTE'] for r in O.seed_ranked(rows, opt)] == [0.45, 0.40]
    lb = O.layout_bests([dict(hi, layout='hex3', lifetime_cost=1.0), dict(lo, layout='checkerboard', lifetime_cost=1.0)])
    assert list(lb) == ['hex3', 'checkerboard']


def test_no_feasible_stop():
    from types import SimpleNamespace
    opt = O.build_opt({})
    n = len(O.var_bounds(opt))
    pop = np.random.default_rng(0).random((20, n))
    st = O.StallStop(opt, stall_gens=12, stall_tol=0.0025, min_gen=20, nofeas_gens=3)
    infos = [st.update(SimpleNamespace(fun=O.INFEASIBLE + 5.0, population=pop)) for _ in range(3)]
    assert [i['stop'] for i in infos] == [False, False, True] and infos[-1]['no_feasible']
    assert 'no feasible design after 3 generations' in st.reason
    st2 = O.StallStop(opt, nofeas_gens=3)                    # a feasible best: no early stop
    assert not any(st2.update(SimpleNamespace(fun=90.0, population=pop))['stop'] for _ in range(4))


def test_batch_skips_and_runs_max_rte(monkeypatch, tmp_path):
    calls = []

    def fake_run_case(scenario, price, *a, rte_target=None, setup=None, **k):
        calls.append(rte_target)
        if B.is_max(rte_target):
            return dict(case='max', log_dir=None, best=dict(RTE=0.454))
        if rte_target >= 0.46:
            return dict(case='x', log_dir=None, errors={'results': 'no feasible design'},
                        no_feasible=dict(target=rte_target, max_RTE=0.453))
        return dict(case='x', log_dir=None, best=dict(RTE=rte_target))

    monkeypatch.setattr(B, 'run_case', fake_run_case)
    cases = [dict(scenario='NOAK', P_rated_MW=25, rte_target=t) for t in (0.44, 0.46, 0.48, 0.50)]
    cases.append(dict(scenario='NOAK', P_rated_MW=25, rte_target=0.48, tag='other'))   # another setup: runs
    results = []
    st = dict(B.SETTINGS_DEFAULTS, reuse_runs=False)
    B._run_all(cases, None, {'P_rated': 25e6}, {}, {}, st, [], results, str(tmp_path / 'b.log'))
    assert calls == [0.44, 0.46, 'max', 0.48, 'max']
    assert [bool(r.get('skipped')) for r in results] == [False, False, False, True, True, False, False]
    assert B.case_label(dict(scenario='NOAK', P_rated_MW=25, rte_target='max'), {}) == 'NOAK 25 MW RTE max'
    opt = O.build_opt(B.case_inputs({'P_rated': 25e6}, 'NOAK', None, 25e6, 'max', {}))
    assert O.objective_mode(opt) == 'max_rte' and '_rtemax_noak_25MW' in B._run_dir(opt)


def test_rte_curve_max_point(tmp_path):
    import json
    from thermal import rte_curve as RC
    oi = {'P_rated': 25e6, 'duration_hr': 50.0}
    runs = []
    for k, (t, rte, st) in enumerate([(0.44, 0.4405, 'in band'), ('max', 0.4541, 'max RTE')]):
        opt = O.build_opt(B.case_inputs(oi, 'NOAK', None, 25e6, t, {}))
        d = tmp_path / f"run{k}"
        d.mkdir()
        (d / 'inputs.json').write_text(json.dumps(dict(opt=opt, batch_case=B.case_name('NOAK', None, 25e6, None, t))))
        (d / 'optimum.json').write_text(json.dumps(dict(RTE=rte, capex_total=100e6 + k * 40e6, capex0=90e6,
                                                        trim_status=st, N_ps=100, N_h=110, layout='hex3')))
        runs.append(str(d))
    tab = RC.collect(runs)
    assert [r['setup'] for r in tab] == ['NOAK 25 MW'] * 2 and tab[-1]['rte_target'] is None
    assert tab[-1]['status'] == 'max RTE'
    import matplotlib
    matplotlib.use('Agg')
    RC.plot(tab)


def test_batch_report_from_log(tmp_path, monkeypatch):
    """A batch log with an in-band case, an unreachable target, a skipped one and the maximum-RTE case."""
    import json
    import matplotlib
    matplotlib.use('Agg')
    from thermal import batch_report as BR
    monkeypatch.chdir(tmp_path)
    oi = {'P_rated': 25e6, 'duration_hr': 50.0}
    base = O.build_opt(B.case_inputs(oi, 'NOAK', None, 25e6, 0.44, {}))
    d = dict(liner_side=0.35, ps_side=0.27, L=5.98, H_block=7.3, avg_flux=7.0, shade_thickness=3 * 0.0254,
             t_side=0.6, t_top=0.6, L_bot=2.7, T_max_C=2400.0, lead_w=250.0, layout='checkerboard')
    best = dict(design=d, RTE=0.4405, capex_total=100e6, capex0=98e6, N_ps=119, N_h=144, layout='checkerboard',
                T_min_C=1750.0, swing=650.0, heater=dict(P_heater=3.6e5), interconnect_kW=53e3, D_tank=42.0,
                H_tank=19.0, E_lead_lost_MWh=34.0, n_rep=0, n_clean=1, rep_cost=1e6, clean_cost=1.5e6,
                E_lost_life_MWh=2.7e6, capex_lines={'tank (containment, insulation, supports, foundation)': 20e6,
                                                    'powersticks': 15e6}, trim_status='in band', fidelity='detailed')
    lines = ["10:00:00 batch of 4 cases: ...; log x"]
    for k, (t, name) in enumerate([(0.44, 'NOAK 25 MW RTE 44%'), (0.46, 'NOAK 25 MW RTE 46%'),
                                   ('max', 'NOAK 25 MW RTE max')]):
        run = os.path.join('opt_runs', f"run{k}")
        os.makedirs(run)
        opt = O.build_opt(B.case_inputs(oi, 'NOAK', None, 25e6, t, {}))
        with open(os.path.join(run, 'inputs.json'), 'w') as fh:
            json.dump(dict(opt=opt, batch_case=name), fh)
        if t == 0.46:                                         # unreachable: a log with one near miss
            with open(os.path.join(run, 'evals_1.jsonl'), 'w') as fh:
                fh.write(json.dumps(dict(design=d, RTE=0.452, capex_total=1.4e8, violations={'rte': 0.01})) + '\n')
        else:
            row = dict(best, RTE=0.454, capex_total=140e6, trim_status='max RTE') if t == 'max' else best
            with open(os.path.join(run, 'optimum.json'), 'w') as fh:
                json.dump(row, fh)
        added = ' (added)' if t == 'max' else ''
        lines += [f"10:0{k}:00 === case {min(k + 1, 2)}/3{added}: {name}" + (': the highest RTE of the setup' if added else '')
                  + ' ===', f"10:0{k}:01 [{name}] run folder {run}"]
    lines += ["11:00:00 === case 3/3: NOAK 25 MW RTE 48% ===",
              "11:00:00 [NOAK 25 MW RTE 48%] skipped: no design of this setup reached RTE 46%", "", "batch done in 1.5 h"]
    log = os.path.join('opt_runs', 'batch_20261204_100000.log')
    with open(log, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    cases, meta = BR.collect(log)
    assert [c['target'] for c in cases] == ['RTE 44%', 'RTE 46%', 'RTE max', 'RTE 48%']
    assert cases[1]['outcome'].startswith('no feasible design (highest RTE reached 45.20%')
    assert cases[2]['outcome'] == 'highest RTE (weak capex weight)' and cases[3]['outcome'].startswith('skipped')
    assert meta['hours'] == 1.5
    assert 'L (max)' in BR._at_bounds(cases[0]['b'], base)
    p = BR.write_batch_report(log)
    assert p.endswith('batch_20261204_100000_summary.docx') and os.path.getsize(p) > 20000


def test_near_max_pick_and_corner(monkeypatch):
    """Your example: 45.985% at $300M vs 45.95% at $150M -> the $150M design (within 0.1 point)."""
    from thermal import rte_target as RT
    opt = O.build_opt({'objective': {'mode': 'max_rte'}})
    x = (np.array(O.var_bounds(opt))[:, 0] + np.array(O.var_bounds(opt))[:, 1]) / 2
    d = O.decode(x, opt)
    mk = lambda rte, cap, k: dict(design=dict(d, t_side=1.0 + k), RTE=rte, capex_total=cap, feasible=True,
                                  violations={}, objective_mode='max_rte')
    rows = [mk(0.45985, 300e6, 0), mk(0.4595, 150e6, 1), mk(0.4570, 100e6, 2)]   # the last: 0.29 point below
    monkeypatch.setattr(RT, '_eval_many', lambda ds, *a, **k: [next(dict(r) for r in rows if r['design'] == dd)
                                                                for dd in ds])
    verified = [(rows[0], dict(rows[0]))]
    pick = B.near_max_pick(rows, verified, None, opt, say=lambda m: None)   # 45.70% is outside the 0.2-point window
    assert pick['capex_total'] == 150e6 and pick['max_rte_found'] == pytest.approx(0.45985)
    assert pick['trim_status'] == 'max RTE' and pick['max_rte_capex'] == 300e6
    # corner seed: the highest-RTE seed with flux at min, L / L_bot / insulation / lead_w at max
    xc = B.rte_corner(rows, opt)
    dc = O.decode(xc, opt)
    b = {v[0]: (v[1], v[2]) for v in O.design_vars(opt)}
    assert dc['avg_flux'] == pytest.approx(b['avg_flux'][0]) and dc['L'] == pytest.approx(b['L'][1])
    assert dc['t_side'] == pytest.approx(b['t_side'][1]) and dc['lead_w'] == pytest.approx(b['lead_w'][1])


def test_front_line(tmp_path):
    """The minimum-capex edge of all logged designs of a setup (feasible apart from the RTE target), on the plot."""
    import json
    import matplotlib
    matplotlib.use('Agg')
    from thermal import rte_curve as RC
    opt = O.build_opt({'objective': {'mode': 'max_rte'}})
    x = (np.array(O.var_bounds(opt))[:, 0] + np.array(O.var_bounds(opt))[:, 1]) / 2
    d = O.decode(x, opt)
    mk = lambda rte, cap, viol=None: dict(design=d, RTE=rte, capex_total=cap, feasible=not viol, violations=viol or {},
                                          objective_mode='max_rte')
    rows = [mk(0.4570, 100e6), mk(0.4595, 150e6), mk(0.45985, 300e6), mk(0.4580, 200e6),   # 45.80%/$200M: dominated
            mk(0.47, 90e6, {'swing': 1.0})]                                                 # infeasible: left out
    run = tmp_path / 'run_rtemax'
    run.mkdir()
    (run / 'inputs.json').write_text(json.dumps(dict(opt=opt, batch_case='NOAK 25 MW RTE max')))
    with open(run / 'evals_1.jsonl', 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    (run / 'optimum.json').write_text(json.dumps(dict(rows[1], trim_status='max RTE')))
    fr = RC.fronts([str(run)])
    assert fr['NOAK 25 MW']['RTE'] == [0.4570, 0.4595, 0.45985] and fr['NOAK 25 MW']['n'] == 4
    fig = RC.plot(RC.collect([str(run)]), fronts=fr)
    assert len(fig.axes[0].lines) >= 3


def test_operating_modes():
    oi = {'P_rated': 25e6}
    daily = dict(scenario='NOAK', P_rated_MW=25, rte_target=0.44, cycle_hr=24, duration_hr=12, charge_ratio=1.0,
                 tag='daily')
    monthly = dict(daily, cycle_hr=720, duration_hr=50)
    h = B.cycle_hours(daily, oi)
    assert (h['cycle'], h['charge'], h['hold'], h['discharge']) == (24, 12, 0, 12)
    assert B.cycle_hours(monthly, oi)['hold'] == pytest.approx(620)
    assert B.cycle_hours({}, oi)['hold'] == pytest.approx(68)                 # the inputs' weekly cycle
    assert '0 h hold' in B.cycle_text(daily, oi)
    with pytest.raises(ValueError):
        B.check_cases([daily, dict(daily, charge_ratio=1.5)], oi)             # 18 + 12 h > 24 h
    with pytest.raises(ValueError):
        B.cycle_hours(dict(daily, charge_hr=12), oi)                          # charge_hr and charge_ratio
    c = B.as_case(dict(monthly, charge_ratio=0.5))
    opt = O.build_opt(B.case_inputs(oi, 'NOAK', None, 25e6, 0.44, B.case_setup(c)))
    assert opt['charge_hr'] == 25 and opt['duration_hr'] == 50
    assert opt['economics']['cycles_per_year'] == pytest.approx(8760 / 720)
    assert B.case_label(c, oi) == 'NOAK 25 MW RTE 44% 720 h cycle 50 h discharge charge:discharge 0.5:1 [daily]'
    assert '_cyc720h_dur50h_cd0.5_daily' in B._run_dir(opt, B.case_setup(c))
    assert B.setup_key(dict(c, charge_ratio=1.0), oi) != B.setup_key(c, oi)
    # charge window: the cycle minus the discharge to its cutoff when that is shorter than charge_hr
    od = O.build_opt(B.case_inputs(oi, 'NOAK', None, 25e6, 0.44, B.case_setup(B.as_case(daily))))
    assert O.charge_window(od, 12.5) == pytest.approx(11.5)
    assert O.charge_window(opt, 51.0) == pytest.approx(25.0)                  # monthly: charge_hr
    assert O.charge_window(od, 24.5) < 0


def test_reuse_runs(monkeypatch, tmp_path):
    """Earlier finished runs with the same effective inputs stand in for cases (optimum and no-feasible), under
    the new batch's case names; the batch's own logic (skip, maximum-RTE case) carries on from them."""
    import json
    from thermal import rte_curve as RC
    oi = {'P_rated': 25e6}
    base = {'heater': {'max_power_per_m': 250e3}}
    old = [(0.44, 'optimum'), (0.46, 'none')]
    for k, (t, kind) in enumerate(old):
        opt = O.build_opt(B.case_inputs(oi, 'NOAK', 250.0, 25e6, t, {}))       # ran without setup keys, a price
        d = tmp_path / f"2026120{k}_run_rte{t * 1000:.0f}"
        d.mkdir()
        opt = O.merge(opt, {'leads': {'table': str(d / 'lead_table.json')}})
        (d / 'inputs.json').write_text(json.dumps(dict(opt=opt, batch_case=B.case_name('NOAK', None, 25e6, None, t),
                                                       de=dict(nit=12), model_rev=O.MODEL_REV)))
        row = dict(RTE=t - 0.003, feasible=False, violations={'rte': 0.01}, capex_total=1e8)
        (d / 'evals_1.jsonl').write_text(json.dumps(row) + '\n')
        if kind == 'optimum':
            (d / 'optimum.json').write_text(json.dumps(dict(RTE=t + 0.0005, capex_total=103e6, capex0=90e6, obj_cost=103e6,
                                                            lifetime_cost=103e6, objective_mode='min_capex',
                                                            trim_status='in band', N_ps=100, N_h=110, layout='hex3')))
    calls = []

    def fake_run_case(scenario, price, *a, rte_target=None, setup=None, **k):
        calls.append(rte_target)
        return dict(case='max', log_dir=None, best=dict(RTE=0.455))

    monkeypatch.setattr(B, 'run_case', fake_run_case)
    wk = dict(scenario='NOAK', P_rated_MW=25, cycle_hr=168, duration_hr=50, charge_ratio=1.0, tag='weekly')
    cases = [dict(wk, rte_target=t) for t in (0.44, 0.46, 0.48)] + [dict(wk, rte_target=0.44, cycle_hr=24, duration_hr=12)]
    st = dict(B.SETTINGS_DEFAULTS, reuse_runs=[str(tmp_path / '2026*')])
    results, log = [], str(tmp_path / 'b.log')
    oi_wk = dict(oi, duration_hr=50.0, charge_hr=50.0, economics={'cycles_per_year': 8760.0 / 168})
    B._run_all(cases, base, oi_wk, {}, {}, st, [], results, log)
    assert calls == ['max', 0.44]                                             # max-RTE of weekly; the daily case runs
    assert [bool(r.get('reused')) for r in results] == [True, True, False, False, False]
    assert results[3].get('skipped')                                          # 48%: above the unreachable 46%
    assert results[0]['best']['RTE'] == pytest.approx(0.4405) and results[1]['no_feasible']['max_RTE'] == pytest.approx(0.457)
    names = RC.names_from_log(log)
    tab = RC.collect([results[0]['log_dir']], names=names)
    assert tab[0]['setup'] == 'NOAK 25 MW 168 h cycle 50 h discharge charge:discharge 1:1 [weekly]'
    # another input changed: not reused
    other = dict(oi_wk, limits={'D_tank_max': 70.0})
    assert B.find_reusable(cases[0], base, other, {}, {}, st, B._reuse_pool(st)) is None
    assert B.find_reusable(cases[0], base, oi_wk, {}, {}, st, B._reuse_pool(st)) is not None
    # a run made with other model physics (no / another MODEL_REV): not reused
    p0 = tmp_path / '20261200_run_rte440' / 'inputs.json'
    inp = json.loads(p0.read_text())
    inp.pop('model_rev')
    p0.write_text(json.dumps(inp))
    assert B.find_reusable(cases[0], base, oi_wk, {}, {}, st, B._reuse_pool(st)) is None


def test_log_numpy_scalars():
    """np.bool_ (e.g. the lead table's clamped flag) and other numpy scalars go into the evaluation log."""
    import json
    rec = O._jsonable({'clamped': np.bool_(True), 'x': [np.float64(1.5), np.int64(2)], 'n': float('nan')})
    assert json.loads(json.dumps(rec)) == {'clamped': True, 'x': [1.5, 2], 'n': 'nan'}
