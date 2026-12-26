"""
2-D plan-view (x-y) transient conduction in one periodic cell of the hot-zone lattice: how evenly the
graphite between the cavities charges and discharges, which the 1-D annular cell model cannot show
(its cells are rings around round cavities of the squares' perimeters; the cavity orientation never
enters). Run once, on the optimum's detailed full cycle (cycle.run_cycle result), not in the search.

Model
  Domain   the smallest rectangular periodic cell of the layout (thermal/layout.py, spacing d as
           tank.size_hot_zone): checkerboard 2d x 2d (2 sticks + 2 heaters); triangular-based
           patterns sqrt3 d x 3d (honeycomb 2 + 2, hex6 2 + 4, hex3 4 + 2). Periodic on all sides, so
           it is a cell deep inside a large plant (no perimeter effects).
  Slice    depth-averaged over the block height H: every heat flow of the 1-D runs is applied per m
           of height (Q / H). Axial variation is not represented.
  Material the storage graphite as in the 1-D model (properties.storage_rho / cp / tcx: constant), so
           the conduction is linear: backward Euler with each phase's matrix factored once (splu).
  Cavities stick and heater cavities are squares of side pi r / 2 (r: the 1-D cells' perimeter-
           equivalent radii), turned together by `rot` deg. Inside: the stick's shade-vane octagon
           (regular, side l = shade_side_len / (1 + sqrt2), faces parallel to the cavity's) and the
           heater's round element (radius r_h), both centerd. Hairpin heater (heater.type 'hairpin'): the
           heater cavity is the rectangle a x b (heater.cavity) turned a further hrot (layout.webs_rect)
           with the two round legs at +-pitch / 2 along its long side. Staircase walls on a uniform grid;
           each wall face carries its true wall length 1 / (|n_x| + |n_y|) of its face length
           (n = the true wall normal), so heat per wall length is exact.
  View     every wall face's view factor to the inner body, exact for a 2-D convex body seen from a
           point: F = (sin phi_2 - sin phi_1) / 2, phi = the angles of the two tangent lines from
           the normal. Corners see less of the stick or heater than face centers.
  Boundary heat flows, from the 1-D runs of the same cycle (one-way: the 1-D run is not corrected):
           discharge  each stick cavity loses Q_rad(t) / H [W/m] (stick run) by radiation to the shade
                      octagon: q_i = sigma kappa ell_i F_i (T_i^4 - T_b^4) per wall face, T_b the octagon
                      temperature that makes the faces' total exactly the 1-D heat (wall temperatures of
                      the step before; kappa = eps_wall eps_RGF)
           charge     each heater cavity gains Q_heater(t) / H (heater run) the same way from the element
                      (T_b: the element temperature that delivers the 1-D heat; kappa = eps_wall
                      eps_heater; reported against the 1-D element temperature), until the 2-D mean
                      reaches the temperature the hold then brings back to the discharge start (the
                      1-D heater stops at T_max the same way); stick cavities closed
           hold       both closed
           losses     the roof / floor sinks of the 1-D runs (Q_sink, per cell volume) and the
                      plant's hold roof + floor loss (per graphite volume), as uniform volume sinks
           Cavity radiation: wall faces exchange heat across the cavity, evening the wall out.
           Each face exchanges with the cavity's wall-mean temperature (well-mixed enclosure) at
           h = 4 eps sigma T_ref^3 over the part of its view that is other wall, ell (1 - F) while
           the stick / hot heater is in, ell when the cavity is empty. eps = graphite gray model at T_ref, T_ref
           = mid-swing; linearized (h within ~+-30 % over the swing).
  Graphite since the layout counts the true square cavities (layout.spacing), the lattice holds the
           1-D stick cell's graphite per stick; match_1d_swing scales the stick / heater heat by any
           remaining ratio (runs made before that: ~1.11) so the 2-D mean follows the 1-D swing.
  Cycle    discharge from a uniform T_max (the 1-D start), then n_cycles x (charge, hold,
           discharge); results from the last cycle. frame_dt_h: also keep the temperature field
           every frame_dt_h hours of the last cycle (animate()).

Not modeled: axial variation, the 2-D wall temperature's effect on the 1-D totals, the shade
position (the vane octagon is taken as the stick's envelope throughout), temperature-dependent
properties, the perimeter cells of the plant.
"""
import math
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import layout as LY
from .properties import storage_rho, storage_cp, storage_tcx, graphite_emissivity

SIGMA = 5.670374419e-8
C2K = 273.15


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def unit_cell(pattern):
    """Smallest rectangular periodic cell at unit stick-heater spacing.
    -> (Lx, Ly, sticks (n, 2), heaters (m, 2))"""
    p = LY.pattern(pattern)
    if p == 'checkerboard':
        return 2.0, 2.0, np.array([[0.5, 0.5], [1.5, 1.5]]), np.array([[1.5, 0.5], [0.5, 1.5]])
    s3 = math.sqrt(3.0)
    # triangular lattice a1 = (s3, 0), a2 = (s3/2, 3/2); rectangle s3 x 3 holds 2 lattice points
    V = np.array([[0.0, 0.0], [s3 / 2, 1.5]])
    U = V + [s3 / 2, 0.5]
    D = V + [s3, 1.0]
    Lx, Ly = s3, 3.0
    off = np.array([s3 / 4, 0.25])                    # keep sites off the cell edges
    wrap = lambda P: np.mod(P + off, [Lx, Ly])
    S, H = {'hex6': (V, np.vstack([U, D])), 'honeycomb': (U, D), 'hex3': (np.vstack([U, D]), V)}[p]
    return Lx, Ly, wrap(S), wrap(H)


def _rotm(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def _in_square(X, Y, c, S, rot):
    t = math.radians(rot)
    u = (X - c[0]) * math.cos(t) + (Y - c[1]) * math.sin(t)
    v = -(X - c[0]) * math.sin(t) + (Y - c[1]) * math.cos(t)
    return (np.abs(u) <= S / 2) & (np.abs(v) <= S / 2)


def _in_rect(X, Y, c, a, b, rot):
    """Inside the rectangle a (along its x before turning) x b centerd at c, turned rot deg."""
    t = math.radians(rot)
    u = (X - c[0]) * math.cos(t) + (Y - c[1]) * math.sin(t)
    v = -(X - c[0]) * math.sin(t) + (Y - c[1]) * math.cos(t)
    return (np.abs(u) <= a / 2) & (np.abs(v) <= b / 2)


def _normal_rect(px, py, c, a, b, rot):
    """Unit normal of the rectangular cavity a x b centerd at c (turned rot) at a wall point, pointing into the
    graphite: the face with the larger of |u| / (a / 2) and |v| / (b / 2) (u, v: the point in the cavity frame)."""
    dx_, dy_ = px - c[0], py - c[1]
    t = math.radians(rot)
    u = dx_ * math.cos(t) + dy_ * math.sin(t)
    v = -dx_ * math.sin(t) + dy_ * math.cos(t)
    nu, nv = (math.copysign(1.0, u), 0.0) if abs(u) / a >= abs(v) / b else (0.0, math.copysign(1.0, v))
    return nu * math.cos(t) - nv * math.sin(t), nu * math.sin(t) + nv * math.cos(t)


def _normal(px, py, c, rot):
    """Unit normal of the square cavity centerd at c (turned rot) at a wall point, pointing into the
    graphite."""
    dx_, dy_ = px - c[0], py - c[1]
    t = math.radians(rot)
    u = dx_ * math.cos(t) + dy_ * math.sin(t)
    v = -dx_ * math.sin(t) + dy_ * math.cos(t)
    nu, nv = (math.copysign(1.0, u), 0.0) if abs(u) >= abs(v) else (0.0, math.copysign(1.0, v))
    return nu * math.cos(t) - nv * math.sin(t), nu * math.sin(t) + nv * math.cos(t)


def octagon(l, rot):
    """Regular octagon of side l about 0, faces parallel to a square turned rot (vertices (8, 2))."""
    R = l / (2.0 * math.sin(math.pi / 8))
    a = np.radians(rot + 22.5 + 45.0 * np.arange(8))
    return np.column_stack([R * np.cos(a), R * np.sin(a)])


def view_factor(p, n_in, body):
    """2-D view factor from a wall point p (unit normal n_in into the cavity) to a convex body:
    ('poly', vertices) or ('circle', center, radius), the body in front of the point; or several circles
    ('circles', [(center, radius), ...]) (the hairpin's two legs): each covers an angle interval, clipped to
    +-pi/2, and F is taken over their union (a nearer leg hides part of the farther one).
    F = (sin phi_2 - sin phi_1) / 2, phi = the tangent-line angles from the normal."""
    t = np.array([-n_in[1], n_in[0]])                        # tangent direction
    if body[0] == 'circles':
        iv = []
        for c, r in body[1]:
            v = np.asarray(c, float) - p
            dist = math.hypot(*v)
            if dist <= r:
                return 1.0
            phc = math.atan2(float(v @ t), float(v @ n_in))
            a = math.asin(r / dist)
            lo, hi = max(phc - a, -math.pi / 2), min(phc + a, math.pi / 2)
            if hi > lo:
                iv.append((lo, hi))
        F, cur = 0.0, None
        for lo, hi in sorted(iv):                            # union of the intervals
            if cur is None or lo > cur[1]:
                if cur is not None:
                    F += 0.5 * (math.sin(cur[1]) - math.sin(cur[0]))
                cur = [lo, hi]
            else:
                cur[1] = max(cur[1], hi)
        if cur is not None:
            F += 0.5 * (math.sin(cur[1]) - math.sin(cur[0]))
        return F
    if body[0] == 'circle':
        c, r = body[1], body[2]
        v = c - p
        dist = math.hypot(*v)
        if dist <= r:
            return 1.0
        phc = math.atan2(float(v @ t), float(v @ n_in))
        a = math.asin(r / dist)
        phis = [phc - a, phc + a]
    else:
        V = body[1] - p
        phis = np.arctan2(V @ t, V @ n_in)
    p1, p2 = np.clip(min(phis), -math.pi / 2, math.pi / 2), np.clip(max(phis), -math.pi / 2, math.pi / 2)
    return 0.5 * (math.sin(p2) - math.sin(p1))


def build_grid(pattern, d, S_cav, S_hcav, rot, dx=None, min_wall=None, l_oct=None, r_heater=None,
               hcav_ab=None, hrot=0.0, legs=None):
    """Periodic grid of one lattice cell. S_cav / S_hcav: stick / heater cavity sides; l_oct: the shade
    octagon side in the stick cavity; r_heater: the element radius in the heater cavity (None: no inner
    body, F = 0). dx: cell size [m] (default: 1/12 of the thinnest wall, within 1-4 cm).
    Hairpin heater: hcav_ab = (a, b) the rectangular heater cavity, turned rot + hrot; legs = dict(r, pitch): the
    two leg circles at +-pitch / 2 along its a side (r_heater is then not used).
    -> dict(x, y, dx, dy, solid (ny, nx) bool, idx (ny, nx) unknown index or -1, cavities
    [dict(kind, c, rot)], walls {cavity: {cell index: [true wall length ell, ell x F]}})"""
    Lx1, Ly1, S1, H1 = unit_cell(pattern)
    Lx, Ly = Lx1 * d, Ly1 * d
    if dx is None:
        wmin = min_wall if min_wall else 0.3
        dx = float(np.clip(wmin / 12.0, 0.01, 0.04))
    nx, ny = max(int(round(Lx / dx)), 8), max(int(round(Ly / dx)), 8)
    hx, hy = Lx / nx, Ly / ny
    x = (np.arange(nx) + 0.5) * hx
    y = (np.arange(ny) + 0.5) * hy
    X, Y = np.meshgrid(x, y)
    cav_id = -np.ones((ny, nx), int)
    cavities = []
    for kind, P, side in (('stick', S1 * d, S_cav), ('heater', H1 * d, S_hcav)):
        for c in P:
            cav = dict(kind=kind, c=np.array(c, float), rot=float(rot), side=float(side))
            if kind == 'heater' and hcav_ab is not None:          # hairpin: rectangle turned rot + hrot
                cav.update(a=float(hcav_ab[0]), b=float(hcav_ab[1]), rot=float(rot) + float(hrot),
                           side=float(max(hcav_ab)))
            cavities.append(cav)
    for k, cav in enumerate(cavities):
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                if 'a' in cav:
                    cav_id[_in_rect(X, Y, cav['c'] + [a * Lx, b * Ly], cav['a'], cav['b'], cav['rot'])] = k
                else:
                    cav_id[_in_square(X, Y, cav['c'] + [a * Lx, b * Ly], cav['side'], rot)] = k
    solid = cav_id < 0
    idx = -np.ones((ny, nx), int)
    idx[solid] = np.arange(int(solid.sum()))
    oct0 = octagon(l_oct, rot) if l_oct else None
    leg_off = ([_rotm(float(rot) + float(hrot)) @ np.array([s * 0.5 * float(legs['pitch']), 0.0]) for s in (1, -1)]
               if legs else None)
    walls = {k: {} for k in range(len(cavities))}
    for (di, dj), flen in (((0, 1), hy), ((0, -1), hy), ((1, 0), hx), ((-1, 0), hx)):
        nb = np.roll(np.roll(cav_id, -di, axis=0), -dj, axis=1)       # neighbor in direction (di, dj)
        for i, j in zip(*np.nonzero(solid & (nb >= 0))):
            k = int(nb[i, j])
            cav = cavities[k]
            px, py = x[j] + dj * hx / 2, y[i] + di * hy / 2           # face midpoint
            c = cav['c'] + [round((px - cav['c'][0]) / Lx) * Lx, round((py - cav['c'][1]) / Ly) * Ly]
            ng = (_normal_rect(px, py, c, cav['a'], cav['b'], cav['rot']) if 'a' in cav
                  else _normal(px, py, c, rot))
            ell = flen / (abs(ng[0]) + abs(ng[1]))
            if cav['kind'] == 'stick':
                body = ('poly', oct0 + c) if oct0 is not None else None
            elif legs:
                body = ('circles', [(c + o, legs['r']) for o in leg_off])
            else:
                body = ('circle', c, r_heater) if r_heater else None
            F = view_factor(np.array([px, py]), -np.array(ng), body) if body else 0.0
            w = walls[k].setdefault(int(idx[i, j]), [0.0, 0.0])
            w[0] += ell
            w[1] += ell * F
    return dict(x=x, y=y, dx=hx, dy=hy, Lx=Lx, Ly=Ly, solid=solid, idx=idx, cav_id=cav_id,
                cavities=cavities, walls=walls, S_cav=S_cav, S_hcav=S_hcav, rot=rot, d=d, pattern=pattern,
                l_oct=l_oct, r_heater=r_heater, hcav_ab=hcav_ab, hrot=hrot, legs=legs)


def _arrays(g, k):
    """Wall cells of cavity k: (indices, ell, ell F)."""
    w = g['walls'][k]
    ii = np.fromiter(w.keys(), int)
    a = np.array(list(w.values()), float).reshape(-1, 2)
    return ii, a[:, 0], a[:, 1]


def _conduction(g, k):
    """Conduction matrix K [W/K per m height] (positive semi-definite Laplacian) on the solid cells."""
    solid, idx = g['solid'], g['idx']
    n = int(solid.sum())
    rows, cols, vals = [], [], []
    for axis, G in ((1, k * g['dy'] / g['dx']), (0, k * g['dx'] / g['dy'])):
        nb_idx = np.roll(idx, -1, axis=axis)
        a = idx[(idx >= 0) & (nb_idx >= 0)]
        b = nb_idx[(idx >= 0) & (nb_idx >= 0)]
        rows += [a, b, a, b]
        cols += [a, b, b, a]
        vals += [np.full(a.size, G), np.full(a.size, G), np.full(a.size, -G), np.full(a.size, -G)]
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def _radiation(g, h, inner_in):
    """Cavity-radiation matrix: each wall face exchanges with its cavity's wall-mean temperature at
    conductance h x (ell (1 - F) if inner_in[kind] else ell); R = sum_k diag(g_k) - g_k g_k^T / sum g_k
    (no heat created)."""
    n = int(g['solid'].sum())
    rows, cols, vals = [], [], []
    for k, cav in enumerate(g['cavities']):
        if not g['walls'][k] or h <= 0:
            continue
        ii, ell, ellF = _arrays(g, k)
        gk = h * (ell - ellF if inner_in.get(cav['kind']) else ell)
        G = gk.sum()
        rows += [ii, np.repeat(ii, ii.size)]
        cols += [ii, np.tile(ii, ii.size)]
        vals += [gk, -np.outer(gk, gk).ravel() / G]
    if not rows:
        return sp.csc_matrix((n, n))
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def _spread(g, kind, view=False):
    """Fixed heat-spreading vector: each cavity of `kind` gets weight 1, spread over its wall length
    (view: weighted by the view factor to the inner body). -> (n,) array."""
    u = np.zeros(int(g['solid'].sum()))
    for k, cav in enumerate(g['cavities']):
        if cav['kind'] != kind or not g['walls'][k]:
            continue
        ii, ell, ellF = _arrays(g, k)
        w = ellF if view else ell
        u[ii] += w / w.sum()
    return u


class _Draw:
    """Radiation between the walls of each cavity of one kind and the body inside it (stick shade
    octagon or heater element) carrying a given total Q [W/m per cavity]: the body temperature T_b is
    the one that exchanges exactly Q with the current walls, q_i = sigma kappa ell_i F_i (T_b^4 - T_i^4)
    into wall face i, sum = +Q (into_wall: heater) or -Q (stick), so the split follows the view and
    the local wall temperature, with no 1-D body temperature needed. kappa: the gray exchange factor
    (eps_wall eps_body). Falls back to the view weights when there is no view (F = 0)."""

    def __init__(self, g, kind):
        self.parts = [(_arrays(g, k)) for k, cav in enumerate(g['cavities']) if cav['kind'] == kind and g['walls'][k]]
        self.n = int(g['solid'].sum())
        self.T_b = np.nan

    def __call__(self, T, Q, kappa, into_wall):
        """-> heat into each cell [W/m] (n,); self.T_b = the mean implied body temperature [K]."""
        q = np.zeros(self.n)
        Tbs = []
        for ii, ell, ellF in self.parts:
            a = ellF.sum()
            if a <= 0 or Q == 0:
                q[ii] += (1 if into_wall else -1) * Q * ell / ell.sum()
                continue
            T4 = T[ii] ** 4
            m4 = float(ellF @ T4) / a
            Tb4 = m4 + (Q if into_wall else -Q) / (SIGMA * kappa * a)
            if Tb4 <= 0:                                  # sink colder than 0 K would be needed: split by T^4
                q[ii] -= Q * ellF * T4 / float(ellF @ T4)
                Tbs.append(0.0)
                continue
            q[ii] += SIGMA * kappa * ellF * (Tb4 - T4)
            Tbs.append(Tb4 ** 0.25)
        self.T_b = float(np.mean(Tbs)) if Tbs else np.nan
        return q


# --------------------------------------------------------------------------
# heat-flow histories from the 1-D runs
# --------------------------------------------------------------------------
class _History:
    """Piecewise-constant power history P (value i on (t[i-1], t[i]]), integrated exactly:
    mean(t0, t1) = energy / (t1 - t0); held at `tail` past the end."""

    def __init__(self, t, P, t_end=None, tail=0.0):
        t = np.asarray(t, float)
        P = np.asarray(P, float)
        if t_end is not None:
            keep = t <= t_end + 1e-9
            t, P = t[keep], P[keep]
        self.t = t
        self.E = np.concatenate([[0.0], np.cumsum(P[1:] * np.diff(t))])
        self.tail = float(tail)

    def energy(self, t):
        t = np.asarray(t, float)
        inside = np.interp(np.minimum(t, self.t[-1]), self.t, self.E)
        return inside + self.tail * np.maximum(t - self.t[-1], 0.0)

    def mean(self, t0, t1):
        return float(self.energy(t1) - self.energy(t0)) / (t1 - t0)


def _series(r, key, n=None):
    """1-D run series [K] per time (block-height mean if 2-D), or None."""
    a = np.asarray(r.get(key, []), float)
    if not a.size or (n is not None and a.shape[0] != n):
        return None
    a = np.nanmean(a, axis=1) if a.ndim == 2 else a
    return a if np.isfinite(a).any() else None


def _wall_series(rd):
    """1-D stick-cavity wall temperature [K] per time: the block-height mean of T_wall (or T_inner)."""
    for key in ('T_wall', 'T_inner'):
        a = _series(rd, key)
        if a is not None:
            return a
    return np.array([])


# --------------------------------------------------------------------------
# solver
# --------------------------------------------------------------------------
def run_plan2d(res, rotations=None, dx=None, dt=300.0, n_cycles=3, cavity_radiation=True, match_1d_swing=True,
               frame_dt_h=None, hold_frame_dt_h=1.0, verbose=True):
    """2-D plan-view transient of the cycle `res` (cycle.run_cycle result of the optimum), for each
    cavity rotation in `rotations` [deg] (None: the layout's own and the alternative 45 deg away).
    match_1d_swing: scale the stick and heater heat by the lattice cell's graphite / the 1-D cell's so
    the 2-D mean follows the 1-D swing (1 for designs sized with the true square cavities).
    frame_dt_h: keep the field every frame_dt_h hours of the last cycle (for animate(); the time step
    is shortened to divide it), every hold_frame_dt_h hours during the hold (Nate: 1 h).
    -> dict(cases {rot: case}, info) with per case: grid, snapshots (T fields [C], NaN in the
    cavities), series (time [h], phase, mean / min / max [C], stick and heater wall min / max [C]),
    metrics, frames (t_h, phase, fields float32 [C]) if asked, seconds."""
    m, hm = res.m, res.hm
    pattern = getattr(res, 'layout', None) or res.cfg['tank'].get('layout', 'checkerboard')
    H = float(m.H_block)
    S_cav = LY.square_side(m.r_in)
    el = hm.element
    hairpin = el.get('type') == 'hairpin'
    if hairpin:                                  # rectangular heater cavity, two legs (thermal/heater.py)
        from .heater import cavity as heater_cavity
        hcav = heater_cavity(el, hm.r_in)
        hcav_ab = (hcav['a'], hcav['b'])
        S_h = max(hcav_ab)
        d = LY.spacing(pattern, float(m.r_out), float(m.r_in), hcav['A'])
        rot0, hrot, webs0 = LY.webs_rect(pattern, S_cav, hcav['a'], hcav['b'], d)
        legs = dict(r=0.5 * float(el['D']), pitch=float(el['pitch']))
    else:
        S_h = LY.square_side(hm.r_in)
        hcav_ab, hrot, legs = None, 0.0, None
        d = LY.spacing(pattern, float(m.r_out), float(m.r_in), S_h ** 2)
        rot0, webs0 = LY.webs(pattern, S_cav, S_h, d)
    if rotations is None:
        rotations = [rot0, (rot0 + 45.0) % 90.0]
    if frame_dt_h:
        dt = frame_dt_h * 3600.0 / math.ceil(frame_dt_h * 3600.0 / dt)
    rd, rc = res.r_dis, res.r_chg
    T0 = float(np.asarray(rd['T_avg'])[0])                           # K, uniform start of the discharge
    T_ref = 0.5 * ((res.T_max_C + C2K) + (res.T_min_C + C2K))
    mat = m.storage.mat                                              # storage medium (constant at T_ref)
    rho, cp, k = float(mat.rho(T_ref)), float(mat.cp(T_ref)), float(mat.k(T_ref))
    rc_v = rho * cp                                                  # J/m3K
    t_dis, t_ch, t_hold = res.t_discharge_hr * 3600, res.t_charge_hr * 3600, res.t_hold_hr * 3600

    # heat flows per m of height, temperatures of the bodies the walls exchange with
    V_s = math.pi * (m.r_out ** 2 - m.r_in ** 2) * H                 # stick cell graphite (1-D)
    V_h = math.pi * (hm.r_out ** 2 - hm.r_in ** 2) * H               # heater cell graphite (1-D)
    on = np.asarray(rd.get('ps_active', np.ones(len(rd['time']))), float)
    Q_stick = _History(rd['time'], np.asarray(rd['Q_rad']) * on, t_end=t_dis)
    s_dis = _History(rd['time'], np.asarray(rd['Q_sink'], float) / V_s, t_end=t_dis)          # W/m3
    Q_heat = _History(rc['time'], rc['Q_heater'], tail=float(np.asarray(rc['Q_heater'])[-1]))
    s_chg = _History(rc['time'], np.asarray(rc['Q_sink'], float) / V_h,
                     tail=float(np.asarray(rc['Q_sink'])[-1]) / V_h)
    t_rd, t_rc = np.asarray(rd['time'], float), np.asarray(rc['time'], float)
    T_htr_1d = _series(rc, 'T_heater', len(rc['time']))             # K, the 1-D heater element (comparison)
    E_rf = sum(v for g_, lab, v in res.ledger if g_ == 'insulation: hold' and lab in ('roof', 'floor'))
    V_plant = float(res.tank.hz.m_graphite) / rho
    s_hold = E_rf / t_hold / V_plant if t_hold > 0 else 0.0           # W/m3
    dT_hold = s_hold * t_hold / rc_v                                  # K the hold takes off the mean

    gray = graphite_emissivity(res.cfg).gray                          # graphite_emissivity.gray
    eps = float(gray(T_ref))
    h0 = 4.0 * eps * SIGMA * T_ref ** 3 if cavity_radiation else 0.0
    kap_s = eps * float(res.cfg.get('shade', {}).get('surface_emissivity', 0.9) or 0.9)   # wall - RGF vanes
    eps_el = res.cfg['heater'].get('emissivity')                                         # None: graphite gray
    kap_h = eps * (float(gray(T_ref)) if eps_el is None else float(eps_el))               # wall - element
    l_oct = float(getattr(m, 'shade_side_len', 0.0) or 0.0) / (1.0 + math.sqrt(2.0)) or None
    r_el = None if hairpin else float(hm.r_heater)   # hairpin: r_heater is the 1-D equivalent, not a body

    out = dict(cases={}, info=dict(
        pattern=pattern, d=d, S_cav=S_cav, S_hcav=S_h, heater_cavity_ab=hcav_ab, hrot=hrot, legs=legs,
        H=H, rho=rho, cp=cp, k=k, T_ref_C=T_ref - C2K,
        h_rad=h0, l_oct=l_oct, r_heater=r_el, dt=dt, n_cycles=n_cycles, rot_layout=rot0, webs_layout=webs0,
        t_dis_h=t_dis / 3600, t_ch_h=t_ch / 3600, t_hold_h=t_hold / 3600, dT_hold=dT_hold,
        T_start_C=T0 - C2K, kappa_stick=kap_s, kappa_heater=kap_h,
        one_d=dict(t_h=t_rd / 3600, T_avg_C=np.asarray(rd['T_avg']) - C2K, T_wall_C=_wall_series(rd) - C2K,
                   t_ch_h=t_rc / 3600, T_avg_ch_C=np.asarray(rc['T_avg']) - C2K,
                   T_heater_max_C=float(np.nanmax(T_htr_1d)) - C2K if T_htr_1d is not None else np.nan)))
    for rot in rotations:
        t_run = time.perf_counter()
        g = build_grid(pattern, d, S_cav, S_h, rot, dx=dx, min_wall=min(res.webs.values()) if res.webs else None,
                       l_oct=l_oct, r_heater=r_el, hcav_ab=hcav_ab, hrot=hrot, legs=legs)
        n = int(g['solid'].sum())
        A_cell = g['dx'] * g['dy']
        C = rc_v * A_cell                                             # J/K per m height, per cell
        K = _conduction(g, k)
        n_s = sum(c_['kind'] == 'stick' for c_ in g['cavities'])
        n_h = len(g['cavities']) - n_s
        draw_s, draw_h = _Draw(g, 'stick'), _Draw(g, 'heater')
        A_g = n * A_cell
        f_s = (A_g / n_s) / (V_s / H) if match_1d_swing else 1.0
        f_h = (A_g / n_h) / (V_h / H) if match_1d_swing else 1.0
        inner = {'discharge': {'stick': True}, 'charge': {'heater': True}, 'hold': {}}
        R = {ph: _radiation(g, h0, inner[ph]) for ph in inner}

        def matrix(phase, h):
            return splu((sp.identity(n, format='csc') * (C / h) + K + R[phase]).tocsc())
        lu = {ph: matrix(ph, dt) for ph in inner}

        T = np.full(n, T0)
        ser = {kk: [] for kk in ('t_h', 'phase', 'mean', 'min', 'max', 'stick_wall_min', 'stick_wall_max',
                                 'heater_wall_min', 'heater_wall_max', 'T_body')}
        ws = np.unique(np.concatenate([_arrays(g, kk)[0] for kk, c_ in enumerate(g['cavities']) if c_['kind'] == 'stick']))
        wh = np.unique(np.concatenate([_arrays(g, kk)[0] for kk, c_ in enumerate(g['cavities']) if c_['kind'] == 'heater']))
        clock = [0.0]
        body = [np.nan]                                               # implied stick / heater temperature [K]
        snaps, notes = {}, []
        fr = dict(on=False, next=0.0, t0=0.0, t_h=[], phase=[], fields=[])

        def field(dtype=float):
            F = np.full(g['solid'].shape, np.nan, dtype)
            F[g['solid']] = T - C2K
            return F

        def record(phase):
            ser['t_h'].append(clock[0] / 3600)
            ser['phase'].append(phase)
            ser['mean'].append(T.mean() - C2K)
            ser['min'].append(T.min() - C2K)
            ser['max'].append(T.max() - C2K)
            ser['stick_wall_min'].append(T[ws].min() - C2K)
            ser['stick_wall_max'].append(T[ws].max() - C2K)
            ser['heater_wall_min'].append(T[wh].min() - C2K)
            ser['heater_wall_max'].append(T[wh].max() - C2K)
            ser['T_body'].append(body[0] - C2K)
            if fr['on'] and (clock[0] - fr['t0'] >= fr['next'] - 1e-6 or (phase != fr.get('last') and phase != 'hold')):
                fr['t_h'].append((clock[0] - fr['t0']) / 3600)          # every frame_dt_h; the hold every hold_frame_dt_h
                fr['phase'].append(phase)
                fr['fields'].append(field(np.float32))
                fr['next'] = clock[0] - fr['t0'] + (max(hold_frame_dt_h, frame_dt_h) if phase == 'hold' else frame_dt_h) * 3600
            fr['last'] = phase

        def advance(phase, q, h):
            nonlocal T
            solver = lu[phase] if abs(h - dt) < 1e-6 else matrix(phase, h)   # short last step: own factor
            T = solver.solve(C / h * T + q)
            clock[0] += h
            record(phase)

        def discharge():
            t = 0.0
            while t < t_dis - 1e-6:
                h = min(dt, t_dis - t)
                q = draw_s(T, Q_stick.mean(t, t + h) / H * f_s, kap_s, False) - s_dis.mean(t, t + h) * A_cell
                body[0] = draw_s.T_b
                advance('discharge', q, h)
                t += h

        def charge(target):
            t, t_end = 0.0, max(t_ch * 1.5, t_ch + 6 * 3600)
            reached = False
            while t < t_end - 1e-6:
                h = min(dt, t_end - t)
                sv = s_chg.mean(t, t + h)
                if reached:
                    body[0] = np.nan
                    advance('charge', -sv * A_cell * np.ones(n), h)
                else:
                    Qh = Q_heat.mean(t, t + h) / H
                    need = (target - T.mean()) * rc_v * n * A_cell + sv * n * A_cell * h   # J/m over the cell
                    give = Qh * n_h * f_h * h
                    if give >= need:
                        Qh *= max(need, 0.0) / give if give > 0 else 0.0
                        reached = True
                    q = draw_h(T, Qh * f_h, kap_h, True) - sv * A_cell
                    body[0] = draw_h.T_b
                    advance('charge', q, h)
                t += h
                if reached and t >= t_ch - 1e-6:
                    break
            if not reached:
                notes.append(f"charge: 2-D mean {T.mean() - C2K:.0f} C short of the target {target - C2K:.0f} C "
                             f"after {t / 3600:.1f} h")

        def hold():
            t = 0.0
            while t < t_hold - 1e-6:
                h = min(dt, t_hold - t)
                advance('hold', -s_hold * A_cell * np.ones(n), h)
                t += h

        record('start')
        discharge()
        i_cycle, t_dis0 = 0, 0.0
        for cyc in range(n_cycles):
            last = cyc == n_cycles - 1
            if last:
                i_cycle = len(ser['t_h'])
                fr.update(on=bool(frame_dt_h), next=0.0, t0=clock[0])
                if fr['on']:
                    fr['t_h'].append(0.0); fr['phase'].append('charge'); fr['fields'].append(field(np.float32))
                    fr['next'] = frame_dt_h * 3600
                snaps['start of charge'] = field()
            charge(T0 + dT_hold)
            if last:
                snaps['end of charge'] = field()
            body[0] = np.nan
            hold()
            if last:
                snaps['start of discharge'] = field()
                t_dis0 = clock[0] - fr['t0']
            discharge()
            if last:
                snaps['end of discharge'] = field()
        s = {kk: np.asarray(v) if kk != 'phase' else v for kk, v in ser.items()}
        lc = slice(i_cycle, None)                                     # last cycle
        dT = s['max'][lc] - s['min'][lc]
        i_dis = [i for i in range(i_cycle, len(s['t_h'])) if s['phase'][i] == 'discharge']
        i_chg = [i for i in range(i_cycle, len(s['t_h'])) if s['phase'][i] == 'charge']
        ws_end = s['stick_wall_min'][i_dis[-1]] if i_dis else np.nan
        i1 = max(np.searchsorted(t_rd, t_dis) - 1, 0)
        od = out['info']['one_d']
        Fm = {kind: float(np.sum([_arrays(g, kk)[2].sum() for kk, c_ in enumerate(g['cavities']) if c_['kind'] == kind])
                          / np.sum([_arrays(g, kk)[1].sum() for kk, c_ in enumerate(g['cavities']) if c_['kind'] == kind]))
              for kind in ('stick', 'heater')}
        metrics = dict(
            dT_max=float(dT.max()), dT_max_at_h=float(s['t_h'][lc][int(np.argmax(dT))] - s['t_h'][i_cycle]),
            dT_discharge_mean=float(np.mean(dT[[i - i_cycle for i in i_dis]])) if i_dis else np.nan,
            dT_end_discharge=float(dT[-1]), dT_end_charge=float((s['max'] - s['min'])[i_chg[-1]]) if i_chg else np.nan,
            T_peak=float(s['max'][lc].max()), T_low=float(s['min'][lc].min()),
            stick_wall_min_end=float(ws_end),
            stick_wall_spread_end=float(s['stick_wall_max'][i_dis[-1]] - ws_end) if i_dis else np.nan,
            heater_wall_max=float(s['heater_wall_max'][lc].max()),
            one_d_wall_end=float(od['T_wall_C'][i1]) if len(od['T_wall_C']) else np.nan,
            mean_end_discharge=float(s['mean'][-1]), one_d_T_avg_end=float(od['T_avg_C'][i1]),
            cycle_drift=float(s['mean'][-1] - s['mean'][i_cycle - 1]) if i_cycle > 0 else np.nan,
            n_cells=n, dx=g['dx'], graphite_per_stick_m2=n * A_cell / n_s,
            one_d_graphite_per_stick_m2=V_s / H, heat_scale_stick=f_s, heat_scale_heater=f_h,
            F_stick_mean=Fm['stick'], F_heater_mean=Fm['heater'],
            webs=(LY.webs_rect(pattern, S_cav, hcav_ab[0], hcav_ab[1], d, rot=rot, hrot=hrot)[2] if hairpin
                  else LY.webs(pattern, S_cav, S_h, d, rot=rot)[1]),
            T_heater_implied_max=float(np.nanmax([s['T_body'][i] for i in i_chg])) if i_chg else np.nan,
            T_heater_1d_max=out['info']['one_d']['T_heater_max_C'],
            notes=notes)
        case = dict(grid=g, snapshots=snaps, series=s, metrics=metrics, i_cycle=i_cycle, t_dis0_h=t_dis0 / 3600,
                    seconds=time.perf_counter() - t_run)
        if frame_dt_h:
            case['frames'] = dict(t_h=np.asarray(fr['t_h']), phase=fr['phase'], fields=np.asarray(fr['fields']))
        out['cases'][float(rot)] = case
        if verbose:
            print(f"2-D plan view, cavities at {rot:g} deg: {n} cells ({g['dx'] * 1e3:.0f} mm), "
                  f"last-cycle spread max {metrics['dT_max']:.0f} K, through discharge {metrics['dT_discharge_mean']:.0f} K, "
                  f"peak {metrics['T_peak']:.0f} C; {case['seconds']:.1f} s"
                  + ('; ' + '; '.join(notes) if notes else ''), flush=True)
    return out


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
def summary(out):
    """Text summary of run_plan2d."""
    i = out['info']
    hab = i.get('heater_cavity_ab')
    L = [f"2-D plan view ({i['pattern']}, spacing {i['d']:.3f} m, "
         + (f"cavities: stick {i['S_cav'] * 1e3:.0f} mm square, heater {hab[0] * 1e3:.0f} x {hab[1] * 1e3:.0f} mm "
            f"(hairpin, turned {i.get('hrot', 0.0):g} deg more, 2 legs {2e3 * i['legs']['r']:.0f} mm at "
            f"{i['legs']['pitch'] * 1e3:.0f} mm pitch)" if hab else
            f"square cavities: stick {i['S_cav'] * 1e3:.0f} mm, heater {i['S_hcav'] * 1e3:.0f} mm")
         + f"; k {i['k']:g} W/mK, rho cp {i['rho'] * i['cp'] / 1e6:.2f} MJ/m3K; "
         f"cavity radiation h {i['h_rad']:,.0f} W/m2K; stick / heater heat by radiation (view factor x T^4) to / "
         f"from the body temperature that carries the 1-D heat; dt {i['dt']:g} s, {i['n_cycles']} cycles)"]
    for rot, c in out['cases'].items():
        mt = c['metrics']
        L.append(f"  cavities at {rot:g} deg{' (layout)' if abs(rot - i['rot_layout']) < 1e-6 else ''}: "
                 f"thinnest wall {min(mt['webs'].values()) * 1e3:.0f} mm; spread max {mt['dT_max']:.0f} K, end of charge "
                 f"{mt['dT_end_charge']:.0f} K, through discharge {mt['dT_discharge_mean']:.0f} K (end "
                 f"{mt['dT_end_discharge']:.0f} K); peak {mt['T_peak']:.0f} C; stick wall at the end of discharge "
                 f"{mt['stick_wall_min_end']:.0f} C min (spread {mt['stick_wall_spread_end']:.0f} K; 1-D wall "
                 f"{mt['one_d_wall_end']:.0f} C); mean {mt['mean_end_discharge']:.0f} C (1-D {mt['one_d_T_avg_end']:.0f} C); "
                 f"view factor to the stick {mt['F_stick_mean']:.2f}, heater {mt['F_heater_mean']:.2f} (wall means); "
                 f"heater element implied max {mt['T_heater_implied_max']:.0f} C (1-D {mt['T_heater_1d_max']:.0f} C); "
                 f"heat x {mt['heat_scale_stick']:.3f} / {mt['heat_scale_heater']:.3f}; {c['seconds']:.1f} s")
    return '\n'.join(L)


def _outline(ax, g, color='k'):
    from matplotlib.patches import Polygon, Circle
    Lx, Ly = g['Lx'], g['Ly']
    oct0 = octagon(g['l_oct'], g['rot']) if g.get('l_oct') else None
    for cav in g['cavities']:
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                c = cav['c'] + [a * Lx, b * Ly]
                P = LY._rect(cav['a'], cav['b'], cav['rot']) if 'a' in cav else LY._square(cav['side'], cav['rot'])
                ax.add_patch(Polygon(P + c, fc='white', ec=color, lw=.8,
                                     ls='-' if cav['kind'] == 'stick' else '--'))
                if cav['kind'] == 'stick' and oct0 is not None:
                    ax.add_patch(Polygon(oct0 + c, fc='#c8d6f0', ec='#3a6fc4', lw=.6))
                elif cav['kind'] == 'heater' and g.get('legs'):          # hairpin: the two legs
                    for s in (1, -1):
                        o = _rotm(cav['rot']) @ np.array([s * 0.5 * g['legs']['pitch'], 0.0])
                        ax.add_patch(Circle(c + o, g['legs']['r'], fc='#f2c4bf', ec='#d43c2c', lw=.6))
                elif cav['kind'] == 'heater' and g.get('r_heater'):
                    ax.add_patch(Circle(c, g['r_heater'], fc='#f2c4bf', ec='#d43c2c', lw=.6))


def plot_maps(out, keys=('end of charge', 'end of discharge')):
    """Temperature maps of the last cycle, one row per rotation, shared color scale per column."""
    import matplotlib.pyplot as plt
    rots = list(out['cases'])
    fig, axes = plt.subplots(len(rots), len(keys), figsize=(4.2 * len(keys), 3.9 * len(rots)), squeeze=False)
    for j, key in enumerate(keys):
        vals = np.concatenate([out['cases'][r]['snapshots'][key][~np.isnan(out['cases'][r]['snapshots'][key])]
                               for r in rots])
        vmin, vmax = float(vals.min()), float(vals.max())
        for i, r in enumerate(rots):
            c = out['cases'][r]
            g, F = c['grid'], c['snapshots'][key]
            ax = axes[i, j]
            im = ax.imshow(F, origin='lower', extent=[0, g['Lx'], 0, g['Ly']], cmap='inferno', vmin=vmin, vmax=vmax,
                           interpolation='nearest')
            _outline(ax, g)
            ax.set_xlim(0, g['Lx']); ax.set_ylim(0, g['Ly']); ax.set_aspect('equal')
            ax.set_title(f"{key}, cavities at {r:g} deg\n{np.nanmin(F):.0f}-{np.nanmax(F):.0f} C "
                         f"(spread {np.nanmax(F) - np.nanmin(F):.0f} K)", fontsize=9)
            ax.set_xlabel('x [m]', fontsize=8); ax.set_ylabel('y [m]', fontsize=8); ax.tick_params(labelsize=7)
            fig.colorbar(im, ax=ax, shrink=0.8, label='T [C]')
    fig.suptitle(f"2-D plan view, one periodic {out['info']['pattern']} cell (solid squares: stick cavities with the "
                 "shade octagon; dashed: heater cavities with the element)", fontsize=10)
    fig.tight_layout()
    return fig


def plot_series(out):
    """Last cycle. Left: graphite mean (band: min-max) and the stick-cavity wall minimum per rotation,
    with the 1-D cell's block average and cavity wall on the discharge. Right: the spreads [K]
    (graphite max - min, stick-cavity wall max - min)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    cols = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd']
    i0 = out['info']
    for (r, c), col in zip(out['cases'].items(), cols):
        s, ic = c['series'], c['i_cycle']
        t = s['t_h'][ic:] - s['t_h'][ic]
        axes[0].fill_between(t, s['min'][ic:], s['max'][ic:], color=col, alpha=.15, lw=0)
        axes[0].plot(t, s['mean'][ic:], color=col, lw=1.4, label=f"{r:g} deg: graphite mean (band: min-max)")
        axes[0].plot(t, s['stick_wall_min'][ic:], color=col, lw=.9, ls='--', label=f"{r:g} deg: stick wall min")
        axes[1].plot(t, s['max'][ic:] - s['min'][ic:], color=col, lw=1.4, label=f"{r:g} deg: graphite")
        axes[1].plot(t, s['stick_wall_max'][ic:] - s['stick_wall_min'][ic:], color=col, lw=.9, ls='--',
                     label=f"{r:g} deg: stick cavity wall")
    t_dis0 = list(out['cases'].values())[0]['t_dis0_h']               # discharge start, h into the cycle
    od = i0['one_d']
    sel = od['t_h'] <= i0['t_dis_h'] + 1e-9
    axes[0].plot(t_dis0 + od['t_h'][sel], od['T_avg_C'][sel], color='k', lw=1, ls=':', label='1-D block average')
    if len(od['T_wall_C']):
        axes[0].plot(t_dis0 + od['t_h'][sel], od['T_wall_C'][sel], color='k', lw=.8, ls='-.', label='1-D cavity wall')
    for ax in axes:
        ax.axvspan(0, i0['t_ch_h'], color='#fdd', alpha=.4, lw=0)
        ax.axvspan(t_dis0, t_dis0 + i0['t_dis_h'], color='#ddf', alpha=.4, lw=0)
        ax.set_xlabel('h into the cycle (red: charge, blue: discharge)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
    axes[0].set_ylabel('T [C]', fontsize=8)
    axes[1].set_ylabel('spread max - min [K]', fontsize=8)
    fig.tight_layout()
    return fig


def animate(out, path, fps=30, dpi=80, vmin=None, vmax=None, relative=False):
    """Animation of the last cycle's temperature field, the rotations side by side, one fixed color
    scale for the whole cycle (default: the min / max over every frame of every rotation). relative:
    show each frame's deviation from its own cell mean instead (fixed symmetric scale), which makes
    the spread visible when the swing is much larger. Needs run_plan2d(..., frame_dt_h=...). Writes
    MP4 (ffmpeg from the imageio-ffmpeg package, in requirements.txt; Nate: MP4), else a GIF next to
    `path` with a warning. -> path written"""
    import os
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import animation
    cases = [(r, c) for r, c in out['cases'].items() if c.get('frames') is not None]
    if not cases:
        raise ValueError("no frames: run run_plan2d(..., frame_dt_h=0.1) first")
    n_fr = min(len(c['frames']['t_h']) for _, c in cases)

    def data(c, i):
        F = c['frames']['fields'][i]
        return F - np.nanmean(F) if relative else F
    if vmin is None or vmax is None:
        if relative:
            a = max(float(np.nanmax(np.abs(data(c, i)))) for _, c in cases for i in range(n_fr))
            lo, hi = -a, a
        else:
            lo = min(float(np.nanmin(c['frames']['fields'][:n_fr])) for _, c in cases)
            hi = max(float(np.nanmax(c['frames']['fields'][:n_fr])) for _, c in cases)
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax
    fig, axes = plt.subplots(1, len(cases), figsize=(3.9 * len(cases) + 1.1, 4.1), squeeze=False)
    fig.subplots_adjust(left=0.02, right=0.86, bottom=0.03, top=0.86, wspace=0.06)
    ims, titles = [], []
    for ax, (r, c) in zip(axes[0], cases):
        g = c['grid']
        im = ax.imshow(data(c, 0), origin='lower', extent=[0, g['Lx'], 0, g['Ly']],
                       cmap='RdBu_r' if relative else 'inferno', vmin=vmin, vmax=vmax, interpolation='nearest')
        _outline(ax, g)
        ax.set_xlim(0, g['Lx']); ax.set_ylim(0, g['Ly']); ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        ims.append(im)
        titles.append(ax.set_title('', fontsize=9))
    cax = fig.add_axes([0.88, 0.1, 0.025, 0.7])
    fig.colorbar(ims[-1], cax=cax, label='T - cell mean [K]' if relative else 'block T [C]')
    sup = fig.suptitle('', fontsize=10)

    def update(i):
        for (r, c), im, tt in zip(cases, ims, titles):
            F = c['frames']['fields'][i]
            im.set_data(data(c, i))
            tt.set_text(f"cavities at {r:g} deg: {np.nanmin(F):.0f}-{np.nanmax(F):.0f} C "
                        f"(spread {np.nanmax(F) - np.nanmin(F):.0f} K)")
        f0 = cases[0][1]['frames']
        sup.set_text(f"{out['info']['pattern']} cell, {f0['t_h'][i]:6.1f} h into the cycle: {f0['phase'][i]}"
                     + (f" (cell mean {np.nanmean(cases[0][1]['frames']['fields'][i]):.0f} C)" if relative else ''))
        return ims + titles + [sup]

    try:                                                              # ffmpeg from imageio-ffmpeg if installed
        import imageio_ffmpeg
        matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    anim = animation.FuncAnimation(fig, update, frames=n_fr, blit=False)
    if animation.writers.is_available('ffmpeg'):
        path = os.path.splitext(path)[0] + '.mp4'
        anim.save(path, writer=animation.FFMpegWriter(fps=fps, bitrate=2400), dpi=dpi)
    else:                                                             # no ffmpeg: pip install imageio-ffmpeg
        path = os.path.splitext(path)[0] + '.gif'
        print("WARNING: no ffmpeg (pip install imageio-ffmpeg): writing a GIF instead of the MP4", flush=True)
        anim.save(path, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return path
