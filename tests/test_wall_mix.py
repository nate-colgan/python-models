"""Petcoke + Thermax insulation wall study (thermal/wall_mix.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thermal import wall_mix as W  # noqa: E402
from thermal.properties import thermax_tcx, thermax_tcx_integral  # noqa: E402


def test_mixture_limits():
    """No petcoke = Thermax; more petcoke conducts more; mass fraction and cost per m3 at the ends."""
    T = np.array([400.0, 1500.0, 2600.0])
    p = W.DEFAULTS
    assert np.allclose(W.k_mix(T, 0.0, 5.0), thermax_tcx(T))
    assert np.allclose(W.k_mix(T, 1e-6, 5.0), thermax_tcx(T), rtol=2e-3)    # the unit cell's sqrt(phi) term
    k = [W.k_mix(T, ph, 5.0) for ph in (0.1, 0.3, 0.62)]
    assert np.all(np.diff(np.array(k), axis=0) > 0)
    assert W.mass_fraction(0.0, p) == 0.0 and abs(W.mass_fraction(0.62, p) - 899.0 / (899.0 + 0.38 * 640)) < 1e-12
    assert W.cost_per_m3(0.0, p) == 640 * 2.5


def test_thermax_wall_exact():
    """All-Thermax wall: thickness = exact Kirchhoff integral / q, cost = thickness x $/m3; the slice profiles join
    and run hot -> cold."""
    r = W.design_wall(dict(pure_bed=False, thermax_per_kg=1.0, tank=False), verbose=False)
    t_exact = float(thermax_tcx_integral(373.15, 2673.15)) / r['q']
    assert abs(r['refs']['thermax']['thickness'] - t_exact) / t_exact < 1e-3
    assert abs(r['thickness'] - t_exact) / t_exact < 1e-3                  # Thermax is cheapest here
    assert abs(r['cost_m2'] - r['thickness'] * 640.0) < 1e-6 * r['cost_m2']
    assert np.all(np.diff(r['x']) >= 0) and np.all(np.diff(r['T_C']) <= 0)
    assert abs(r['T_C'][0] - 2400) < 1e-9 and abs(r['T_C'][-1] - 100) < 1e-9
    for a, b in zip(r['slices'][:-1], r['slices'][1:]):
        assert abs(a['x_cold'] - b['x_hot']) < 1e-12


def test_flux_basis_and_price_switch():
    """q = 1.5 %/day of 2795 MWh over 3123 m2 (~559 W/m2); dear Thermax -> pure petcoke slices, and each slice
    is the cheaper of its options."""
    assert abs(W.flux(W.DEFAULTS) - 0.015 * 2795e6 * 3600 / 86400 / 3123) < 1e-9
    r = W.design_wall(dict(thermax_per_kg=10.0, tank=False), verbose=False)
    assert all(s['kind'] == 'pure bed' for s in r['slices'])
    for s in r['slices']:
        assert s['cost'] <= min(s['cost_mixture'], s['cost_pure']) + 1e-9


def test_tank_floor_cost():
    """The wall widens and heightens the reference tank (D = D_hot + 2 t + 2 c_shell, H grows 3 t: bottom, top and the
    withdrawal headspace); the cost grows with t; with the tank counted the cheapest wall is no thicker and its total
    is no more than the material-only optimum's or either reference's."""
    p = dict(W.DEFAULTS)
    a, b = W.tank_floor_cost(1.0, p), W.tank_floor_cost(2.0, p)
    assert abs(a['D_tank'] - (34.14 + 2.0 + 0.1)) < 1e-9 and abs((b['H_tank'] - a['H_tank']) - 3.0) < 1e-9
    assert b['total'] > a['total'] > 0 and W.tank_slope(1.0, p) > 0
    for price in (2.5, 3.5, 5.0):
        r = W.design_wall(dict(thermax_per_kg=price), verbose=False)
        assert r['thickness'] <= r['refs']['material_only']['thickness'] + 1e-9
        for k in ('thermax', 'pure', 'material_only'):
            assert r['total'] <= r['refs'][k]['total'] + 1e-6
