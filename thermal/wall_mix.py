"""Insulation wall of petcoke particles mixed into Thermax: lowest cost for a fixed heat flux (Nate, 2026-12-22).
A study on its own; the system optimizer does not use it.

Wall: planar, steady, 1-D. Hot face T_hot, cold face T_cold, a fixed heat flux q [W/m2] through it (q = the
standing loss to hold, e.g. 1.5 %/day of a NOAK plant's stored heat over its hot-zone envelope area).
The wall is N slices, each covering an equal share of the temperature drop, dT = (T_hot - T_cold) / N. Each
slice has its own petcoke fraction. With q fixed, a slice's thickness follows exactly from its conductivity
(Kirchhoff integral; no iteration):

    t_i = (1 / q) * integral of k(T, f_i) dT over the slice's temperature band
    material cost_i = t_i * c(f_i)      [$/m2],   c = material cost per m3 of the slice

The temperature profile inside a slice comes from the same integral: x(T) = x_slice_start + int k dT / q.

Slice materials:
  mixture   petcoke spheres in a Thermax matrix, petcoke solid volume fraction phi from 0 to phi_max (0.62,
            poured random packing of one size). Conductivity: the bed model's unit cell (thermal/bed.py zbs_k,
            VDI Heat Atlas D6.3) with Thermax as the medium filling the voids between the particles, its
            measured k(T) as the "fluid" k, no radiation or gas-gap term of its own (Thermax's measured k
            already includes its internal radiation). This is the coarse step of the 25 + 2 mm bed model
            (bed.bed_k, kind 'binary') with Thermax in place of the fine bed. Without radiation the result does
            not depend on the particle size. phi = 0 is plain Thermax.
            Petcoke particle conductivity k_particle (Nate: 5 W/m-K; the storage bed uses 20, the carbon block).
            Thermax fills the voids at its board density (640 kg/m3).
  pure bed  petcoke alone, argon in the voids: Nate's 1 mm coke conductivity table (docs/petcoke_k_table.csv,
            a model curve digitized from his plot, 25-2400 C), bulk density = particle density x pure_fill.
Mass fraction of petcoke in a mixture slice: phi rho_p / (phi rho_p + (1 - phi) rho_thermax); 1 for the pure bed.

Tank and floor (tank=True): the same wall thickness t on the side, the top and the bottom of the hot zone of a
reference plant (default: the 2026-12-11 NOAK optimum). A thicker wall makes the tank wider (D = D_hot + 2 t +
2 c_shell) and taller (bottom stack, top insulation and the stick-withdrawal headspace above it, L_stick + t_top),
so the shell, tank bottom, roof, deck and the floor and foundation (floor plate and fins, HT slab, cellular glass,
structural mat) grow. These are costed with the tank model's own rates (thermal/tank.py costs(), central values,
the cost scenario's tank_costs applied). Not counted: the support columns (longer with a thicker bottom), the
floor fans (the floor heat is fixed by q), the extra weight on the foundation, soft costs.
The tank cost depends on the total thickness only, so the slices are still chosen one by one with an added
cost per m3, lambda / A_env (lambda = the tank and floor cost of one more meter of wall): for a given lambda each
slice takes the material with the lowest (c + lambda / A_env) x thickness. lambda is scanned and the design with
the lowest material + tank and floor cost kept.
"""
import csv
import datetime as _dt
import io
import math
import os

import numpy as np
from scipy.optimize import minimize_scalar

from . import bed as B
from .properties import thermax_tcx

C2K = 273.15
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PETCOKE_TABLE = os.path.join(ROOT, 'docs', 'petcoke_k_table.csv')
PURE_CURVES = ('virgin', 'aged_pore1mm', 'aged_pore1p5mm', 'aged_pore2mm')
# tank-model cost lines that grow with the wall thickness (thermal/tank.py costs())
TANK_LINES = ('tank shell', 'tank bottom', 'roof, ring girder, wind girders', 'deck trusses')
FLOOR_LINES = ('floor plate, fins, welds', 'HT slab, rails, firebrick', 'cellular glass', 'structural mat')

DEFAULTS = dict(
    T_hot_C=2400.0, T_cold_C=100.0,
    q=None,                    # W/m2; None -> loss_pct_day x E_th_MWh / 24 h / A_env_m2
    loss_pct_day=1.5,          # %/day of the stored heat
    E_th_MWh=2795.0,           # MWh_th stored (2026-12-11 NOAK optimum, 25 MW x 50 h)
    A_env_m2=3123.0,           # m2 hot-zone envelope: side + top + bottom (34.14 m dia x 12.05 m)
    N=10,                      # slices, equal temperature drop each
    n_sub=40,                  # temperature sub-steps per slice (integral and profile)
    k_particle=5.0,            # W/m-K petcoke particle (solid) conductivity in the mixture (Nate 2026-12-22)
    phi_max=0.62,              # petcoke solid volume fraction at packing (one size, poured)
    rho_particle=1450.0,       # kg/m3 petcoke particle density (properties.storage_rho)
    rho_thermax=640.0,         # kg/m3 Thermax board
    petcoke_per_kg=0.25,       # $/kg (Nate 2026-12-08)
    thermax_per_kg=2.5,        # $/kg (tank costs central value; the NOAK scenario does not change it)
    pure_bed=True,             # allow a slice of petcoke alone (argon voids)
    pure_curve='aged_pore1mm', # column of the 1 mm coke table: virgin | aged_pore1mm | aged_pore1p5mm | aged_pore2mm
    pure_fill=0.62,            # solid fraction of the pure bed (bulk density = rho_particle x this)
    n_grid=63,                 # phi grid for the search (then a bounded refine around the best point)
    # tank and floor cost of the wall thickness (False: material only)
    tank=True,
    tank_ref=dict(D_hot=34.14, H_block=12.05, L_ps=8.99, N_ps=61, N_h=150,
                  label='2026-12-11 NOAK optimum (25 MW x 50 h)'),
    tank_scenario='noak',      # cost scenario whose tank_costs apply (None: tank-model central values)
    n_lambda=41,               # lambda scan points
)


def flux(p):
    """Wall heat flux [W/m2]: p['q'], else loss_pct_day % of E_th per day over the envelope area."""
    if p.get('q'):
        return float(p['q'])
    return p['loss_pct_day'] / 100.0 * p['E_th_MWh'] * 3.6e9 / 86400.0 / p['A_env_m2']


def _pure_table(curve):
    with open(PETCOKE_TABLE) as fh:
        rows = list(csv.DictReader(fh))
    return (np.array([float(r['T_K']) for r in rows]), np.array([float(r['k_' + curve]) for r in rows]))


def k_pure(T, curve='aged_pore1mm'):
    """1 mm coke bed in argon [W/m-K] at T [K] (Nate's table; linear, clamped to 25-2400 C)."""
    if curve not in PURE_CURVES:
        raise ValueError(f"pure_curve must be one of {PURE_CURVES}, not {curve!r}")
    Tt, kt = _pure_table(curve)
    return np.interp(np.asarray(T, float), Tt, kt)


def k_mix(T, phi, k_particle):
    """Petcoke spheres (solid volume fraction phi, particle k k_particle) in a Thermax matrix [W/m-K], T [K]."""
    T = np.asarray(T, float)
    k_t = thermax_tcx(T)
    if phi <= 1e-9:
        return k_t
    return B.zbs_k(T, 0.01, 1.0 - phi, k_particle, 1.0, k_t, radiation=False, smoluchowski=False)


def mass_fraction(phi, p):
    """Petcoke mass fraction of a mixture slice at solid volume fraction phi."""
    mp = phi * p['rho_particle']
    return mp / (mp + (1.0 - phi) * p['rho_thermax'])


def cost_per_m3(phi, p):
    """Material cost [$/m3] of a mixture slice."""
    return phi * p['rho_particle'] * p['petcoke_per_kg'] + (1.0 - phi) * p['rho_thermax'] * p['thermax_per_kg']


def pure_cost_per_m3(p):
    return p['pure_fill'] * p['rho_particle'] * p['petcoke_per_kg']


# --------------------------------------------------------------------------
# tank and floor
# --------------------------------------------------------------------------
def tank_config(p):
    """Tank-model config (thermal/tank.py merge_defaults) with the cost scenario's tank_costs, central rates."""
    from . import tank as T
    c = T.merge_defaults({})
    if p.get('tank_scenario'):
        from .cost_scenarios import SCENARIOS
        for k, v in (SCENARIOS[p['tank_scenario'].lower()].get('tank_costs') or {}).items():
            if k in c['costs']:
                c['costs'][k] = v
    return c


def tank_floor_cost(t, p, c=None):
    """Tank and floor of the reference plant with a wall of thickness t [m] on the side, top and bottom.
    -> dict(total [$], tank [$], floor [$], lines {name: $}, D_tank, H_tank, A_tank) (central rates)."""
    from . import tank as T
    c = c or tank_config(p)
    r = p['tank_ref']
    c = dict(c, t_side=float(t), t_top=float(t), L_bot=float(t))
    hz = T.HotZone(N_ps=int(r['N_ps']), N_h=int(r['N_h']), D_hot=float(r['D_hot']), H_block=float(r['H_block']),
                   m_graphite=0.0, E_th=0.0, L_ps=float(r['L_ps']))
    geo = T.tank_geometry(hz, c)
    cd = type('NoColumns', (), dict(N_col=0, V_g=0.0, V_ox=0.0))()
    out = T.costs(hz, geo, cd, dict(Vdot=0.0), c)
    lines = {n: float(np.asarray(out['lines'][n]['cost'])[1]) for n in TANK_LINES + FLOOR_LINES}
    tk, fl = sum(lines[n] for n in TANK_LINES), sum(lines[n] for n in FLOOR_LINES)
    return dict(total=tk + fl, tank=tk, floor=fl, lines=lines, D_tank=geo.D_tank, H_tank=geo.H_tank,
                A_tank=geo.A_tank)


def tank_slope(t, p, c=None, dt=0.01):
    """Tank and floor cost of one more meter of wall at thickness t [$/m]."""
    c = c or tank_config(p)
    return (tank_floor_cost(t + dt, p, c)['total'] - tank_floor_cost(max(t - dt, 0.0), p, c)['total']) / (
        t + dt - max(t - dt, 0.0))


# --------------------------------------------------------------------------
# slices
# --------------------------------------------------------------------------
def _tgrid(T_a, T_b, n):
    return np.linspace(T_a, T_b, n + 1)


def _cum(T, k):
    """Cumulative trapezoid integral of k over T (same length, starting at 0)."""
    return np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(T))])


def slice_options(T_a, T_b, p, q, c_add=0.0):
    """Best material for one slice between T_a and T_b [K] (T_a hotter) with c_add [$/m3] added to every
    material (the tank and floor cost of thickness, lambda / A_env): the cheapest mixture (phi search) and, if
    allowed, the pure bed. -> dict(best, mixture, pure, thermax), each dict(kind, phi, w, k_int [W/m], t [m],
    cost [$/m2 material], eff [$/m2 material + c_add], c_m3)."""
    Tg = _tgrid(T_b, T_a, p['n_sub'])

    def mix(phi):
        kint = float(_cum(Tg, k_mix(Tg, phi, p['k_particle']))[-1])
        c = cost_per_m3(phi, p)
        return dict(kind='mixture', phi=float(phi), w=float(mass_fraction(phi, p)), k_int=kint, t=kint / q,
                    cost=kint / q * c, eff=kint / q * (c + c_add), c_m3=c)

    grid = np.linspace(0.0, p['phi_max'], int(p['n_grid']))
    vals = [mix(ph) for ph in grid]
    i = int(np.argmin([v['eff'] for v in vals]))
    best = vals[i]
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    if hi > lo:
        r = minimize_scalar(lambda ph: mix(ph)['eff'], bounds=(lo, hi), method='bounded', options=dict(xatol=1e-5))
        cand = mix(float(r.x))
        if cand['eff'] < best['eff']:
            best = cand
    out = dict(mixture=best, thermax=vals[0], pure=None)
    if p['pure_bed']:
        kint = float(_cum(Tg, k_pure(Tg, p['pure_curve']))[-1])
        c = pure_cost_per_m3(p)
        out['pure'] = dict(kind='pure bed', phi=float(p['pure_fill']), w=1.0, k_int=kint, t=kint / q,
                           cost=kint / q * c, eff=kint / q * (c + c_add), c_m3=c)
    out['best'] = min((v for v in (out['mixture'], out['pure']) if v), key=lambda v: v['eff'])
    return out


def _profile(T_a, T_b, opt_, p, q, x0):
    """(x [m], T [C]) through one slice from its hot face (x0) to its cold face."""
    Tg = _tgrid(T_b, T_a, p['n_sub'])[::-1]            # hot -> cold
    k = k_pure(Tg, p['pure_curve']) if opt_['kind'] == 'pure bed' else k_mix(Tg, opt_['phi'], p['k_particle'])
    x = x0 - _cum(Tg, k) / q                            # dT < 0 along x, so the integral is negative
    return x, Tg - C2K


def _wall(p, q, lam, choose=None):
    """Wall for one lambda [$/m]: each slice the cheapest of its options at c + lambda / A_env. choose: 'thermax' /
    'pure' forces every slice (references)."""
    N = int(p['N'])
    edges = np.linspace(p['T_hot_C'] + C2K, p['T_cold_C'] + C2K, N + 1)
    slices, xs, Ts, x0 = [], [], [], 0.0
    for i in range(N):
        o = slice_options(edges[i], edges[i + 1], p, q, c_add=lam / p['A_env_m2'])
        b = o[choose] if choose else o['best']
        x, T = _profile(edges[i], edges[i + 1], b, p, q, x0)
        slices.append(dict(i=i + 1, T_hot_C=edges[i] - C2K, T_cold_C=edges[i + 1] - C2K, x_hot=x0, x_cold=float(x[-1]),
                           k_mean=b['k_int'] / (edges[i] - edges[i + 1]), **b,
                           cost_mixture=o['mixture']['cost'], cost_pure=o['pure']['cost'] if o['pure'] else None,
                           cost_thermax=o['thermax']['cost']))
        xs.append(x)
        Ts.append(T)
        x0 = float(x[-1])
    t = sum(s['t'] for s in slices)
    m2 = sum(s['cost'] for s in slices)
    return dict(slices=slices, thickness=t, cost_m2=m2, material=m2 * p['A_env_m2'], lam=lam,
                x=np.concatenate(xs), T_C=np.concatenate(Ts))


def _with_tank(w, p, c):
    if p['tank']:
        tf = tank_floor_cost(w['thickness'], p, c)
        w.update(tank_floor=tf, total=w['material'] + tf['total'])
    else:
        w.update(tank_floor=None, total=w['material'])
    return w


def design_wall(params=None, verbose=True):
    """Cheapest wall for the inputs (DEFAULTS < params): material, plus the tank and floor when params tank.
    -> dict(params, q, slices, thickness [m], cost_m2 [$/m2 material], material [$], tank_floor (dict or None),
    total [$], lam [$/m], x / T_C (profile), refs: thermax / pure / material_only (same dicts))."""
    p = dict(DEFAULTS, **(params or {}))
    q = flux(p)
    c = tank_config(p) if p['tank'] else None
    refs = dict(thermax=_with_tank(_wall(p, q, 0.0, 'thermax'), p, c))
    if p['pure_bed']:
        refs['pure'] = _with_tank(_wall(p, q, 0.0, 'pure'), p, c)
    best = _with_tank(_wall(p, q, 0.0), p, c)
    refs['material_only'] = best
    if p['tank']:
        lam0 = tank_slope(refs['thermax']['thickness'], p, c)
        for lam in np.linspace(0.0, 3.0 * lam0, int(p['n_lambda']))[1:]:
            w = _with_tank(_wall(p, q, float(lam)), p, c)
            if w['total'] < best['total'] - 1e-6:
                best = w
        best['lam_ref'] = lam0
    res = dict(best, params=p, q=q, refs=refs)
    if verbose:
        for s in res['slices']:
            print(f"slice {s['i']:2d}/{p['N']}: {s['T_hot_C']:6.0f} -> {s['T_cold_C']:6.0f} C  {s['kind']:8s} "
                  f"petcoke {s['w'] * 100:5.1f} wt% ({s['phi'] * 100:4.1f} vol%)  k {s['k_mean']:.3f} W/m-K  "
                  f"t {s['t'] * 1e3:6.1f} mm  ${s['cost']:7.1f}/m2", flush=True)
    return res


def _line(name, w, A):
    tf = w.get('tank_floor')
    return (f"  {name}: {w['thickness']:.3f} m, material ${w['cost_m2']:,.0f}/m2 = ${w['material'] / 1e6:,.2f}M"
            + (f", tank + floor ${tf['total'] / 1e6:,.2f}M (tank {tf['D_tank']:.1f} m dia x {tf['H_tank']:.1f} m), "
               f"total ${w['total'] / 1e6:,.2f}M" if tf else ''))


def summary(res):
    """Printable result."""
    p, q = res['params'], res['q']
    A = p['A_env_m2']
    L = [f"Wall {p['T_hot_C']:.0f} -> {p['T_cold_C']:.0f} C at q = {q:.0f} W/m2"
         + (f" ({p['loss_pct_day']:g} %/day of {p['E_th_MWh']:,.0f} MWh_th over {A:,.0f} m2)" if not p.get('q') else ''),
         _line('cheapest', res, A), _line('Thermax only', res['refs']['thermax'], A)]
    if res['refs'].get('pure'):
        L.append(_line(f"pure petcoke bed only ({p['pure_curve']})", res['refs']['pure'], A))
    if p['tank']:
        L.append(_line('cheapest on material alone', res['refs']['material_only'], A))
        L.append(f"  tank + floor cost of one more meter of wall (at the Thermax-only wall): "
                 f"${res['lam_ref'] / 1e3:,.0f}k/m")
    return '\n'.join(L)


# --------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------
INK, MUTE, LINE, GRID = '#222222', '#666666', '#2a6fb0', '#e6e6e6'
SERIES = ('#2a6fb0', '#d9822b', '#3a9a5b', '#8e5fb5')


def _style(a):
    a.grid(color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)
    a.tick_params(colors=MUTE)


def plot(res, axes=None):
    """Temperature and petcoke mass fraction against the distance from the hot face. -> figure."""
    import matplotlib.pyplot as plt
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    else:
        fig = axes[0].figure
    a0, a1 = axes
    a0.plot(res['x'] * 1e3, res['T_C'], color=LINE, lw=2)
    for s in res['slices'][1:]:
        a0.axvline(s['x_hot'] * 1e3, color='#cccccc', lw=0.8, zorder=0)
    a0.set_xlabel('distance from the hot face [mm]', color=INK)
    a0.set_ylabel('temperature [C]', color=INK)
    a0.set_title(f"Temperature ({res['params']['N']} slices, equal temperature drop)", color=INK, fontsize=10)
    xe = [res['slices'][0]['x_hot']] + [s['x_cold'] for s in res['slices']]
    a1.stairs([s['w'] * 100 for s in res['slices']], np.array(xe) * 1e3, color=LINE, lw=2, baseline=None)
    a1.set_ylim(-3, 105)
    a1.set_xlabel('distance from the hot face [mm]', color=INK)
    a1.set_ylabel('petcoke mass fraction [%]\n(100 = petcoke bed alone)', color=INK)
    a1.set_title('Petcoke in each slice (rest Thermax)', color=INK, fontsize=10)
    for a in axes:
        _style(a)
    tot = res['total'] if res.get('tank_floor') else res['material']
    fig.suptitle(f"Cheapest wall: {res['thickness']:.2f} m, \\${tot / 1e6:,.2f}M"
                 + (" incl. tank and floor" if res.get('tank_floor') else " material")
                 + f" (Thermax only {res['refs']['thermax']['thickness']:.2f} m)", fontsize=10, color=INK)
    fig.tight_layout()
    return fig


def plot_k(p=None):
    """Conductivity against temperature: Thermax, petcoke-in-Thermax mixtures, the pure petcoke bed. -> figure."""
    import matplotlib.pyplot as plt
    p = dict(DEFAULTS, **(p or {}))
    T = np.linspace(p['T_cold_C'], p['T_hot_C'], 200) + C2K
    fig, a = plt.subplots(figsize=(6.5, 4))
    a.plot(T - C2K, thermax_tcx(T), color=SERIES[0], lw=2, label='Thermax')
    for ph, col in ((0.30, SERIES[1]), (p['phi_max'], SERIES[2])):
        a.plot(T - C2K, k_mix(T, ph, p['k_particle']), color=col, lw=2,
               label=f"{ph * 100:.0f} vol% petcoke in Thermax ({mass_fraction(ph, p) * 100:.0f} wt%)")
    a.plot(T - C2K, k_pure(T, p['pure_curve']), color=SERIES[3], lw=2, label=f"petcoke bed alone ({p['pure_curve']})")
    a.set_xlabel('temperature [C]', color=INK)
    a.set_ylabel('conductivity [W/m-K]', color=INK)
    a.legend(frameon=False, fontsize=8)
    _style(a)
    fig.tight_layout()
    return fig


def price_sweep(params=None, prices=(1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)):
    """The cheapest wall at several Thermax prices, with and without the tank and floor. -> list of dicts."""
    out = []
    for pr in prices:
        base = dict(params or {}, thermax_per_kg=pr)
        wt = design_wall(dict(base, tank=True), verbose=False)
        wm = design_wall(dict(base, tank=False), verbose=False)
        out.append(dict(price=pr, with_tank=wt, material_only=wm))
    return out


def _kinds(w):
    return ''.join('P' if s['kind'] == 'pure bed' else ('M' if s['w'] > 1e-3 else 'T') for s in w['slices'])


def plot_sweep(sw):
    """Total cost against the Thermax price: cheapest wall, all Thermax, all petcoke (incl. tank and floor)."""
    import matplotlib.pyplot as plt
    pr = [s['price'] for s in sw]
    fig, a = plt.subplots(figsize=(6.5, 4))
    a.plot(pr, [s['with_tank']['refs']['thermax']['total'] / 1e6 for s in sw], color=SERIES[0], lw=2, marker='o',
           ms=5, label='all Thermax')
    if sw[0]['with_tank']['refs'].get('pure'):
        a.plot(pr, [s['with_tank']['refs']['pure']['total'] / 1e6 for s in sw], color=SERIES[3], lw=2, marker='o',
               ms=5, label='all petcoke bed')
    a.plot(pr, [s['with_tank']['total'] / 1e6 for s in sw], color=SERIES[2], lw=2, ls='--', marker='o', ms=5,
           label='cheapest wall')
    a.set_xlabel('Thermax price [$/kg]', color=INK)
    a.set_ylabel('wall material + tank and floor [$M]', color=INK)
    a.legend(frameon=False, fontsize=8)
    _style(a)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def _png(fig, dpi=150):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()


def _M(v):
    return f"${v / 1e6:,.2f}M"


def write_report(params=None, path=None, sweep_prices=(1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)):
    """Word report of the wall study for the inputs (DEFAULTS < params) -> path
    (default docs/insulation_wall_study_<date>.docx)."""
    import sys
    import matplotlib
    if 'ipykernel' not in sys.modules:
        matplotlib.use('Agg', force=False)
    from .report import _Doc
    p = dict(DEFAULTS, **(params or {}))
    p['tank'] = True
    res = design_wall(p, verbose=False)
    sw = price_sweep(p, sweep_prices)
    q, A, ref = res['q'], p['A_env_m2'], p['tank_ref']
    rt, rp, rm = res['refs']['thermax'], res['refs'].get('pure'), res['refs']['material_only']
    path = path or os.path.join(ROOT, 'docs', f"insulation_wall_study_{_dt.date.today():%Y%m%d}.docx")
    Tr = np.linspace(p['T_cold_C'], p['T_hot_C'], 50) + C2K
    r30 = k_mix(Tr, 0.30, p['k_particle']) / thermax_tcx(Tr)          # 30 vol% mixture / Thermax
    rpb = k_pure(Tr, p['pure_curve']) / thermax_tcx(Tr)               # petcoke bed / Thermax
    rng = lambda r: f"{r.min():.1f}-{r.max():.1f}"
    prices = ', '.join(f"{s_['price']:g}" for s_ in sw)
    d = _Doc()
    d.title('Petcoke and Thermax insulation wall: cheapest wall for a fixed heat loss',
            f"Wall {p['T_hot_C']:.0f} -> {p['T_cold_C']:.0f} C at {q:.0f} W/m2 ({p['loss_pct_day']:g} %/day standing "
            f"loss, {ref['label']}). Generated {_dt.datetime.now():%Y-%m-%d %H:%M} by thermal/wall_mix.py.")

    # summary
    d.h1('Summary')
    pc_all = [s for s in sw if 'P' in _kinds(s['with_tank']) or 'M' in _kinds(s['with_tank'])]
    pc_mat = [s for s in sw if 'P' in _kinds(s['material_only']) or 'M' in _kinds(s['material_only'])]
    first = lambda L: f"${L[0]['price']:g}/kg" if L else f"above ${sw[-1]['price']:g}/kg (not reached)"
    d.bullets([
        f"Cheapest wall at the central Thermax price (${p['thermax_per_kg']:g}/kg): "
        + ('all Thermax' if _kinds(res) == 'T' * p['N'] else f"slices hot -> cold {_kinds(res)}")
        + f", {res['thickness']:.2f} m thick. Material {_M(res['material'])} ({res['cost_m2']:,.0f} $/m2 over "
        f"{A:,.0f} m2) plus {_M(res['tank_floor']['total'])} of tank and floor: {_M(res['total'])}.",
        f"Mixing petcoke into Thermax never pays. Petcoke conducts much better than Thermax, so even a little of it "
        f"raises the wall's conductivity (30 vol% raises it {rng(r30)} times) faster than it cuts the material cost "
        f"per m3 (30 vol% cuts it {100 * (1 - cost_per_m3(0.3, p) / cost_per_m3(0.0, p)):.0f} %). The wall must "
        "then be thicker by more than it saves.",
        f"A wall of petcoke bed alone (1 mm coke, argon voids) is {rp['thickness']:.1f} m thick against "
        f"{rt['thickness']:.2f} m of Thermax. Its material is cheap per m3 ({pure_cost_per_m3(p):,.0f} vs "
        f"{cost_per_m3(0.0, p):,.0f} $/m3) but it conducts {rng(rpb)} times better, and the much larger tank costs more "
        f"again: {_M(rp['total'])} in all against {_M(rt['total'])} for Thermax." if rp else '',
        f"Petcoke starts to pay from a Thermax price of {first(pc_mat)} counting the material alone, and "
        f"{first(pc_all)} counting the bigger tank and floor too (prices tried: {prices} $/kg).",
        f"The tank and floor cost of one more meter of wall is about ${res['lam_ref'] / 1e3:,.0f}k "
        f"(tank {res['tank_floor']['D_tank']:.1f} m dia x {res['tank_floor']['H_tank']:.1f} m at the cheapest wall); "
        f"one more meter of Thermax over the envelope costs ${cost_per_m3(0.0, p) * A / 1e3:,.0f}k.",
    ] if rp else [])

    # basis
    d.h1('Basis')
    d.kv([
        ('Hot / cold face', f"{p['T_hot_C']:.0f} C / {p['T_cold_C']:.0f} C"),
        ('Heat flux q', f"{q:.0f} W/m2 = {p['loss_pct_day']:g} %/day of {p['E_th_MWh']:,.0f} MWh_th stored, over the "
                        f"{A:,.0f} m2 hot-zone envelope (side + top + bottom)"),
        ('Reference plant', f"{ref['label']}: hot zone {ref['D_hot']:.2f} m dia x {ref['H_block']:.2f} m, sticks "
                            f"{ref['L_ps']:.2f} m long, {ref['N_ps']} sticks + {ref['N_h']} heaters"),
        ('Slices', f"{p['N']} of equal temperature drop ({(p['T_hot_C'] - p['T_cold_C']) / p['N']:.0f} K each)"),
        ('Thermax', f"{p['rho_thermax']:.0f} kg/m3, ${p['thermax_per_kg']:g}/kg (tank model central value; low / high "
                    f"1.5 / 4.0) = {cost_per_m3(0.0, p):,.0f} $/m3; k = 0.0492 exp(0.0011 T[C]) W/m-K (measured)"),
        ('Petcoke', f"particles {p['rho_particle']:.0f} kg/m3, ${p['petcoke_per_kg']:g}/kg, particle conductivity "
                    f"{p['k_particle']:g} W/m-K; at most {p['phi_max'] * 100:.0f} vol% in Thermax "
                    f"({mass_fraction(p['phi_max'], p) * 100:.0f} wt%)"),
        ('Petcoke bed alone', f"1 mm coke in argon, curve {p['pure_curve']} (Nate's table, docs/petcoke_k_table.csv), "
                              f"solid fraction {p['pure_fill']:g}: {pure_cost_per_m3(p) / p['petcoke_per_kg']:.0f} "
                              f"kg/m3 = {pure_cost_per_m3(p):,.0f} $/m3"),
        ('Tank and floor rates', f"tank model (thermal/tank.py) central values"
                                 + (f", {p['tank_scenario'].upper()} tank costs (steel and deck ${tank_config(p)['costs']['steel_per_t']:,.0f}/t)"
                                    if p.get('tank_scenario') else '') + "; before soft costs"),
    ])

    # method
    d.h1('Method')
    d.para("The wall is flat and steady, with the fixed heat flux q passing through every layer. It is split into "
           f"{p['N']} slices, each taking an equal share of the temperature drop. Because q is fixed, a slice's "
           "thickness follows directly from its conductivity, with no iteration: t = (integral of k dT over the "
           "slice's temperature range) / q. The temperature profile inside a slice comes from the same integral, "
           "so the plotted profile is exact.")
    d.para("Each slice is either a mixture of petcoke spheres in Thermax or a bed of petcoke alone:")
    d.bullets([
        "Mixture: petcoke spheres at a solid volume fraction from 0 to 62 % (poured packing of one size), with "
        "Thermax filling the space between them. The conductivity uses the packed-bed unit cell of the storage "
        "model (VDI Heat Atlas D6.3, thermal/bed.py), with Thermax's measured conductivity in place of the gas. "
        "This is the same step the 25 + 2 mm petcoke bed uses for its fine particles. Thermax's measured value "
        "already includes radiation inside it, so the model adds none, and the particle size then drops out.",
        "Petcoke bed alone: 1 mm coke in argon, from Nate's conductivity table (a model curve, digitized; aged, "
        "1 mm pores by default).",
    ])
    d.para("Tank and floor. The same wall thickness goes on the side, top and bottom of the reference plant's hot "
           "zone. A thicker wall makes the tank wider (diameter = hot zone + 2 x wall + clearance) and taller (bottom "
           "stack, top insulation, and the stick-withdrawal headspace above it, which is a stick length plus the top "
           "insulation). The shell, tank bottom, roof, deck, floor plate and fins, high-temperature slab, cellular "
           "glass and structural mat are costed with the tank model's own rates. Left out: the support columns "
           "(longer with a thicker bottom), the floor fans (the floor heat is fixed by q), the extra weight on the "
           "foundation, and soft costs.")
    d.para("The tank cost depends only on the total wall thickness, so the slices can still be chosen one by one. "
           "Each meter of wall gets a cost lambda (the tank and floor cost of one more meter, spread over the "
           "envelope area), and each slice takes the material with the lowest (material + lambda / area) x "
           "thickness. A scan over lambda keeps the design with the lowest material + tank and floor cost.")
    d.figure(_png(plot_k(p)), 'Conductivity of the slice materials. Any petcoke in Thermax raises the conductivity '
             f'well above Thermax alone; the petcoke bed alone conducts {rng(rpb)} times better than Thermax.',
             'Figure 1')

    # results
    d.h1('Results')
    rows = []
    for nm, w in (('cheapest (incl. tank and floor)', res), ('cheapest on material alone', rm), ('all Thermax', rt),
                  ('all petcoke bed', rp)):
        if w is None:
            continue
        tf = w['tank_floor']
        rows.append([nm, _kinds(w), f"{w['thickness']:.2f}", f"{w['cost_m2']:,.0f}", _M(w['material']),
                     f"{tf['D_tank']:.1f} x {tf['H_tank']:.1f}", _M(tf['total']), (_M(w['total']), {'bold': True})])
    d.table(['wall', 'slices hot -> cold', 'thickness [m]', 'material [$/m2]', 'material', 'tank dia x height [m]',
             'tank + floor', 'total'], rows, widths=[1.6, 1.0, 0.7, 0.7, 0.75, 0.9, 0.75, 0.7], size=8)
    d.para("Slices: T = Thermax, M = petcoke in Thermax, P = petcoke bed alone.", size=8.5, color='666666')
    d.h2('Cheapest wall, slice by slice')
    d.table(['slice', 'T [C]', 'material', 'petcoke [wt% / vol%]', 'mean k [W/m-K]', 'thickness [mm]',
             'material [$/m2]', 'Thermax would cost [$/m2]', 'petcoke bed would cost [$/m2]'],
            [[str(s['i']), f"{s['T_hot_C']:.0f}-{s['T_cold_C']:.0f}", 'Thermax' if s['kind'] == 'mixture' and s['w'] < 1e-3
              else s['kind'], f"{s['w'] * 100:.0f} / {s['phi'] * 100:.0f}", f"{s['k_mean']:.3f}", f"{s['t'] * 1e3:,.0f}",
              f"{s['cost']:,.0f}", f"{s['cost_thermax']:,.0f}", f"{s['cost_pure']:,.0f}" if s['cost_pure'] is not None else '']
             for s in res['slices']], widths=[0.4, 0.8, 0.7, 0.8, 0.7, 0.7, 0.75, 0.9, 0.9], size=8)
    d.figure(_png(plot(res)), 'Temperature through the cheapest wall and the petcoke fraction of each slice '
             '(slice boundaries in gray).', 'Figure 2')
    tf = res['tank_floor']
    d.h2('Tank and floor of the cheapest wall')
    d.table(['line', 'cost'], [[n, _M(v)] for n, v in tf['lines'].items()] + [[('total', {'bold': True}),
                                                                               (_M(tf['total']), {'bold': True})]],
            widths=[3.0, 1.2], size=8.5)

    d.h2('Thermax price')
    d.table(['Thermax [$/kg]', 'slices, incl. tank', 'thickness [m]', 'total incl. tank', 'slices, material only',
             'thickness [m]', 'material only'],
            [[f"{s['price']:g}", _kinds(s['with_tank']), f"{s['with_tank']['thickness']:.2f}", _M(s['with_tank']['total']),
              _kinds(s['material_only']), f"{s['material_only']['thickness']:.2f}", _M(s['material_only']['material'])]
             for s in sw], widths=[0.8, 1.2, 0.8, 1.0, 1.2, 0.8, 1.0], size=8)
    d.figure(_png(plot_sweep(sw)), 'Wall material plus tank and floor against the Thermax price.', 'Figure 3')

    d.h1('Limits')
    d.bullets([
        "Flat wall: the side wall is really a cylinder, whose outer layers have more area. For a 1 m wall on the "
        "17 m radius hot zone that is a few percent more material; for a 7-8 m petcoke wall it is about 25 % more, "
        "which makes petcoke look worse still.",
        "The mixture model assumes evenly spread spheres touching as in a packed bed, with Thermax filling the gaps. "
        "Whether Thermax can be made around loose petcoke this way is not considered.",
        "The petcoke bed curve is a model curve from Nate's plot (25-2400 C), not measured data.",
        "Tank and floor only: the support columns, the extra foundation load, the floor fans and soft costs are "
        "left out; the bottom stack in the plant also carries the columns.",
        f"The petcoke particle conductivity ({p['k_particle']:g} W/m-K) matters only for the mixtures. A lower value "
        "makes them conduct less, but any particle that conducts better than Thermax still raises the mixture's "
        "conductivity, so the mixtures keep losing.",
    ])
    d.save(path)
    return path
