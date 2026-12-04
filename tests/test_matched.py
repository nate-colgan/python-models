"""Pinned design variables and matched batch cases (thermal/optimize.py, thermal/matched.py, thermal/batch.py).
Fast checks only: no model runs."""
import numpy as np
import pytest

from thermal import optimize as O
from thermal import batch as B
from thermal import report as R


def _opt(pin_names=('liner_side', 'L')):
    dv = [list(v) for v in O.DESIGN_VARS]
    for v in dv:
        if v[0] in pin_names:
            v[2] = v[1]                    # pinned at the lower bound
    return O.build_opt({'design_vars': dv})


def test_pinned_bounds_accepted_and_masked():
    opt = _opt()
    free = O.free_mask(opt)
    names = [v[0] for v in O.design_vars(opt)]
    assert not free[names.index('liner_side')] and not free[names.index('L')]
    assert free.sum() == len(names) - 2
    with pytest.raises(ValueError):        # lower above upper is still an error
        dv = [list(v) for v in O.DESIGN_VARS]
        dv[0][1], dv[0][2] = 0.5, 0.4
        O.build_opt({'design_vars': dv})


def test_pinned_objective_fills_in_values():
    opt = _opt()
    b = np.array(O.var_bounds(opt))
    free = O.free_mask(opt)
    seen = []
    f = O._Pinned(lambda x: seen.append(np.array(x)) or 1.0, b[:, 0], free)
    xf = (b[free, 0] + b[free, 1]) / 2
    assert f(xf) == 1.0
    full = seen[0]
    assert np.allclose(full[~free], b[~free, 0]) and np.allclose(full[free], xf)


def test_diversity_of_free_population():
    opt = _opt()
    b = np.array(O.var_bounds(opt))
    free = O.free_mask(opt)
    rng = np.random.default_rng(0)
    pop = b[free, 0] + rng.random((40, free.sum())) * (b[free, 1] - b[free, 0])
    d_free = O.population_diversity(pop, opt)
    full = np.tile(b[:, 0], (40, 1))
    full[:, free] = pop
    d_full = O.population_diversity(full, opt)
    assert 0.2 < d_free < 0.4
    assert np.isclose(d_full, d_free * free.sum() / len(free))   # pinned columns add zero spread


def test_seeded_population_with_pinned_variable(tmp_path):
    """Seeded runs with a pinned variable (e.g. shade_8th 24..24): population sized on the free variables,
    the pinned value held, seeds outside the bounds clipped onto them, warm-start distances over the free ones."""
    dv = [list(v) for v in O.DESIGN_VARS]
    for v in dv:
        if v[0] == 'shade_8th':
            v[1] = v[2] = 24
    opt = O.build_opt({'design_vars': dv})
    b = np.array(O.var_bounds(opt))
    i_sh, i_L = O.VAR_NAMES.index('shade_8th'), O.VAR_NAMES.index('L')
    seed_x = (b[:, 0] + b[:, 1]) / 2
    seed_x[i_sh] = 16                                     # a seed run at another shade thickness
    seed_x[i_L] = b[i_L, 1] + 1.0                         # and outside this run's bounds
    rows = [dict(feasible=True, lifetime_cost=1.0, design=O.decode(seed_x, opt), sizing_converged=True,
                 swing=500.0, volume_factor=1.0)]
    X = O.seed_population(opt, 10, rows)
    assert X.shape == (10 * (len(b) - 1), len(b))
    assert np.all(X[:, i_sh] == 24) and np.all(X[:, i_L] <= b[i_L, 1] + 1e-12)
    assert O.write_warm_seed(opt, str(tmp_path), rows) == 1
    u = O._unit(seed_x, opt)
    assert u[i_sh] == 0.0                                 # the pinned variable is not part of the distance


def test_matched_case_names_and_report_file():
    c = dict(scenario='Pilot', price=250.0, P_rated_MW=1, match='opt_runs/20261201_120921_p250_noak_25MW_all')
    assert B.as_case(('NOAK', 250)) == dict(scenario='NOAK', price=250.0)
    assert B.case_label(c, {'P_rated': 25e6}) == 'Pilot 1 MW $250/MWh matched to 20261201_120921_p250_noak_25MW_all'
    opt = O.build_opt({'P_rated': 1e6, 'economics': {'cost_scenario': 'Pilot', 'elec_price': 250.0},
                       'pinned': {'label': 'matched'}})
    assert R.report_filename(opt, 'opt_runs/20261202_120000_p250_pilot_1MW_matched') == \
        'report_Pilot_1MW_p250_matched_20261202.docx'
