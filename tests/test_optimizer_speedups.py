"""Optimizer speed-ups (2026-11-25): population seeding, sizing warm start, per-pattern bests."""
import json
import os

import numpy as np

from thermal import optimize as O


def _row(x_phys, cost, feasible=True, layout=None, by_layout=None, swing=450.0, vf=1.02):
    return dict(design=x_phys, lifetime_cost=cost, feasible=feasible, capex0=cost / 2, RTE=0.27, N_ps=7, N_h=12,
                energy_mismatch=0.01, layout=layout, by_layout=by_layout, sizing_converged=True, swing=swing,
                volume_factor=vf)


def _design(opt, u):
    lo, hi = np.array(O.var_bounds(opt)).T
    return O.decode(lo + np.asarray(u) * (hi - lo), opt)


def test_seed_population_uses_best_feasible_designs_and_bounds():
    opt = O.build_opt({})
    n = len(O.var_bounds(opt))
    rows = [_row(_design(opt, np.full(n, f)), cost) for f, cost in ((0.2, 3.0), (0.8, 1.0), (0.5, 2.0))]
    rows.append(_row(_design(opt, np.full(n, 0.3)), 0.5, feasible=False))
    X = O.seed_population(opt, popsize=2, seed_rows=rows, seed_frac=0.3)
    assert X.shape == (2 * n, n)
    lo, hi = np.array(O.var_bounds(opt)).T
    assert np.all(X >= lo - 1e-9) and np.all(X <= hi + 1e-9)
    integ = O.var_integrality(opt)
    assert np.allclose(X[:, integ], np.round(X[:, integ]))
    # the cheapest feasible design comes first; the infeasible one is not seeded
    assert np.allclose(X[0], O.encode(rows[1]['design'], opt))
    assert not any(np.allclose(x, O.encode(rows[3]['design'], opt)) for x in X)


def test_warm_start_uses_the_nearest_sized_design(tmp_path):
    opt = O.build_opt({})
    n = len(O.var_bounds(opt))
    rows = [_row(_design(opt, np.full(n, 0.5)), 1.0, swing=420.0, vf=1.05),
            _row(_design(opt, np.full(n, 0.9)), 1.0, swing=600.0, vf=0.97)]
    assert O.write_warm_seed(opt, str(tmp_path), rows) == 2
    obj = O.Objective({}, opt, log_dir=str(tmp_path))
    lo, hi = np.array(O.var_bounds(opt)).T
    x = lo + np.full(n, 0.52) * (hi - lo)
    d = O.decode(x, opt)
    w = obj._warm_start(x, d)
    assert w is not None and abs(w['swing'] - 420.0) < 1e-9
    assert abs(d['T_min_guess_C'] - (d['T_max_C'] - 420.0)) < 1e-9 and d['volume_factor_guess'] == 1.05
    far = lo + np.full(n, 0.05) * (hi - lo)                 # nothing within warm_dist: cold start
    assert obj._warm_start(far, O.decode(far, opt)) is None


def test_layout_bests_from_multi_pattern_records():
    bl = lambda c1, c2: {'checkerboard': dict(feasible=True, lifetime_cost=c1, capex0=1, RTE=0.2, N_ps=9, N_h=16),
                         'hex6': dict(feasible=c2 is not None, lifetime_cost=c2, capex0=1, RTE=0.2, N_ps=7, N_h=24)}
    rows = [dict(feasible=True, layout='checkerboard', lifetime_cost=5.0, by_layout=bl(5.0, 6.0)),
            dict(feasible=True, layout='hex6', lifetime_cost=4.0, by_layout=bl(7.0, 4.0)),
            dict(feasible=True, layout='checkerboard', lifetime_cost=4.5, by_layout=bl(4.5, None))]
    b = O.layout_bests(rows)
    assert list(b) == ['hex6', 'checkerboard']
    assert b['hex6']['lifetime_cost'] == 4.0 and b['checkerboard']['lifetime_cost'] == 4.5


def test_population_diversity_scales_with_spread():
    opt = O.build_opt({})
    lo, hi = np.array(O.var_bounds(opt)).T
    rng = np.random.default_rng(0)
    wide = lo + rng.random((200, len(lo))) * (hi - lo)
    tight = lo + (0.5 + 0.01 * rng.standard_normal((200, len(lo)))) * (hi - lo)
    assert 0.25 < O.population_diversity(wide, opt) < 0.32           # uniform: 1 / sqrt(12) = 0.289
    assert O.population_diversity(tight, opt) < 0.02


def test_stall_stop_waits_for_min_gen_and_window():
    from types import SimpleNamespace
    opt = O.build_opt({})
    lo, hi = np.array(O.var_bounds(opt)).T
    pop = np.vstack([lo, hi])
    s = O.StallStop(opt, stall_gens=3, stall_tol=0.01, min_gen=5)
    bests = [10.0, 9.0, 9.0, 9.0, 9.0, 9.0]        # flat from generation 2
    info = [s.update(SimpleNamespace(fun=b, population=pop)) for b in bests]
    assert [i['stop'] for i in info] == [False, False, False, False, True, True]   # not before min_gen 5
    s2 = O.StallStop(opt, stall_gens=3, stall_tol=0.01, min_gen=1)
    info2 = [s2.update(SimpleNamespace(fun=b, population=pop)) for b in (10.0, 9.5, 9.0, 8.5, 8.0)]
    assert not any(i['stop'] for i in info2)       # still improving > 1 % per 3 generations
    off = O.StallStop(opt, stall_gens=0)
    assert not any(off.update(SimpleNamespace(fun=1.0, population=pop))['stop'] for _ in range(30))


def test_de_callback_gets_population_and_can_stop():
    """scipy passes the whole population to a callback(intermediate_result); returning True stops."""
    from scipy.optimize import differential_evolution
    seen = []

    def cb(intermediate_result):
        seen.append(intermediate_result.population.shape)
        return len(seen) >= 3
    r = differential_evolution(lambda x: float(np.sum(x ** 2)), [(-1, 1)] * 2, maxiter=50, popsize=5, seed=0,
                               polish=False, callback=cb)
    assert len(seen) == 3 and r.nit == 3 and seen[0] == (10, 2)
    assert O._accepts_info(lambda xk, convergence, info: None) and not O._accepts_info(lambda xk, convergence: None)


def test_layout_patterns_option():
    assert O.layout_patterns({'layout': {'pattern': 'all'}}) == ['checkerboard', 'hex6', 'honeycomb', 'hex3']
    assert O.layout_patterns({'layout': {'pattern': ['hex6', 'HEX3']}}) == ['hex6', 'hex3']
    assert O.layout_patterns({}) == ['checkerboard']
