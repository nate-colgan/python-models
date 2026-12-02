"""2-D plan-view conduction (thermal/plan2d.py): geometry, view factors, conservation, simple exact cases."""
import math
import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from thermal import plan2d as P2  # noqa: E402
from thermal import layout as LY  # noqa: E402


@pytest.mark.parametrize('pattern', ['checkerboard', 'honeycomb', 'hex6', 'hex3'])
def test_unit_cell_matches_layout_density(pattern):
    """Heaters per stick and area per stick of the periodic cell match the layout's bulk values."""
    Lx, Ly, S, H = P2.unit_cell(pattern)
    p = LY.PATTERNS[pattern]
    assert len(H) / len(S) == pytest.approx(p['rho'])
    assert Lx * Ly / len(S) == pytest.approx(p['k'])
    d = min(math.hypot(*(h - s + [a * Lx, b * Ly])) for s in S for h in H for a in (-1, 0, 1) for b in (-1, 0, 1))
    assert d == pytest.approx(1.0)


@pytest.mark.parametrize('rot', [0.0, 45.0, 20.0])
def test_wall_lengths_are_true_perimeters(rot):
    """Staircase faces weighted 1 / (|nx| + |ny|) add up to the true (square) cavity perimeters."""
    S_cav, S_h = 0.8, 0.55
    g = P2.build_grid('checkerboard', 1.7, S_cav, S_h, rot, dx=0.01)
    for k, cav in enumerate(g['cavities']):
        L = sum(v[0] for v in g['walls'][k].values())
        assert L == pytest.approx(4 * cav['side'], rel=0.03)


def test_view_factor_exact_cases():
    """Point facing a circle head on: F = r / dist (2-D); a body filling the half-plane view: F -> 1."""
    p, n = np.array([0.0, 0.0]), np.array([0.0, 1.0])
    assert P2.view_factor(p, n, ('circle', np.array([0.0, 2.0]), 0.5)) == pytest.approx(0.25)
    big = np.array([[-1e4, 1.0], [1e4, 1.0], [1e4, 2.0], [-1e4, 2.0]])
    assert P2.view_factor(p, n, ('poly', big)) == pytest.approx(1.0, abs=1e-6)


def test_corners_see_less_of_the_stick_than_face_centres():
    """Wall-length-weighted view factor to the octagon, and lower at the corners of the cavity."""
    g = P2.build_grid('checkerboard', 1.7, 1.0, 0.6, 0.0, dx=0.01, l_oct=0.25, r_heater=0.12)
    k = next(i for i, c in enumerate(g['cavities']) if c['kind'] == 'stick')
    ii, ell, ellF = P2._arrays(g, k)
    F = ellF / ell
    c = g['cavities'][k]['c']
    yy, xx = np.nonzero(g['solid'])
    px, py = g['x'][xx[ii]], g['y'][yy[ii]]
    r = np.hypot(px - c[0], py - c[1])
    assert F[r > np.percentile(r, 90)].mean() < F[r < np.percentile(r, 10)].mean()
    assert 0.0 < F.min() and F.max() < 1.0


def test_matrices_conserve_energy():
    """Conduction and cavity-radiation matrices: zero row and column sums (no heat created)."""
    g = P2.build_grid('honeycomb', 1.6, 1.0, 0.6, 15.0, dx=0.03, l_oct=0.2, r_heater=0.12)
    K = P2._conduction(g, 20.0)
    R = P2._radiation(g, 2000.0, {'stick': True})
    for M in (K, R):
        assert np.abs(np.asarray(M.sum(axis=0))).max() < 1e-8
        assert np.abs(np.asarray(M.sum(axis=1))).max() < 1e-8
    assert P2._spread(g, 'stick').sum() == pytest.approx(2.0)
    assert P2._spread(g, 'heater', view=True).sum() == pytest.approx(2.0)
    T = np.random.default_rng(0).uniform(1800, 2200, int(g['solid'].sum()))
    dr = P2._Draw(g, 'stick')
    q = dr(T, 5e3, 0.7, False)                                       # 5 kW/m out of each of the 2 stick cavities
    assert q.sum() == pytest.approx(-1e4) and np.isfinite(dr.T_b)
    qh = P2._Draw(g, 'heater')(T, 3e3, 0.7, True)
    assert qh.sum() == pytest.approx(6e3)


def test_uniform_sink_cools_uniformly_and_heat_balances():
    """A uniform volume sink keeps the field uniform; a cavity heat input raises the mean by exactly
    Q dt / (rho c A) whatever the conduction and radiation do."""
    g = P2.build_grid('checkerboard', 1.7, 0.9, 0.6, 0.0, dx=0.03, l_oct=0.2, r_heater=0.12)
    n = int(g['solid'].sum())
    A = g['dx'] * g['dy']
    C, dt = 2.9e6 * A, 600.0
    M = (sp.identity(n, format='csc') * (C / dt) + P2._conduction(g, 20.0)
         + P2._radiation(g, 2000.0, {'heater': True})).tocsc()
    lu = splu(M)
    T = np.full(n, 2000.0)
    T = lu.solve(C / dt * T - 50.0 * A * np.ones(n))
    assert np.ptp(T) < 1e-8 and T.mean() == pytest.approx(2000.0 - 50.0 * dt / 2.9e6)
    T = np.full(n, 2000.0)
    Q = 1e4                                                          # W/m into each heater cavity
    T = lu.solve(C / dt * T + P2._Draw(g, 'heater')(T, Q, 0.7, True))
    assert T.mean() == pytest.approx(2000.0 + 2 * Q * dt / (2.9e6 * n * A), rel=1e-9)
    assert T.max() > T.min() + 1e-3                                  # heated near the heater cavities
