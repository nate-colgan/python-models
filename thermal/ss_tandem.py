"""
Sylvia Spruytte's tandem TPV cell model (contractor, Dec 2026) and the lookup table built from it: the 2J_SS
cell case (thermal/cells.py). Spec: docs/tpv_ss_tandem_cell_spec.md.

Her assumptions live in one parameter file (data/ss_tandem_params.json). tools/generate_ss_tandem_table.py turns
that file into a lookup table (data/ss_tandem_2J.npz), and the optimizer reads the table. To update when she
revises her model: edit the parameter file, rerun the generator (new file name), point the case at the new table.
No refitting by hand.

Model (per cm2 of cell; her figure titles):
  - incident spectrum: hemispherical blackbody (emitter 'blackbody') or gray body of the given emissivity
    (emitter 'gray', emissivity) at the emitter temperature, view factor 1;
  - a fraction a_above of the photons above the bottom gap is absorbed (the rest reflected / shaded: in the plant
    model it goes back to the emitter); 10 % of the absorbed ones make no current (f_parasitic: free-carrier and
    doping absorption, alloy disorder, dislocations; their energy stays in the cell as heat);
  - below the bottom gap 98 % is reflected back to the emitter (R_sub), the rest is absorbed as heat;
  - series-connected junctions, top first; each Voc = Eg/q - W_oc at 25 C, -2 mV/K per junction;
  - power: diode n = 1 maximum power point, no series resistance (fill_factor absent / 0), or a fixed fill
    factor: P = Jsc x sum Voc x FF, Jsc = the smallest junction photocurrent (fill_factor, e.g. 0.85);
  - cell temperature = 25 C sink + R_th (0.5 K cm2/W) x cell heat flux (fixed point).
Versions (parameter files in data/; Nate 2026-12-11):
  'bull' = her Dec 7 model (ss_tandem_params.json: blackbody, a_above 1, W_oc 0.2 V, diode MPP; ss_tandem_2J.npz)
  'bear' = her v4 of Dec 9 (ss_tandem_params_bear.json: gray 0.88, 10 % above-gap reflection / shading,
           W_oc 0.3 V, FF 0.85; ss_tandem_2J_bear.npz)
eta_inband = P_max / Q_above (Q_above includes the 10 % lost in the cell) is what the optimizer multiplies by
its own above-gap absorbed power; the table stores it.

Design rule (2 junctions): a real cell has fixed gaps, chosen for a design emitter temperature T_design: the
bottom gap maximizes total efficiency there (top gap re-optimized for each trial bottom gap), optionally lowered
by |dEg| for more power density (top gap re-optimized). Off-design the cell keeps both gaps.
"""
import datetime as _dt
import functools
import json
import os
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize_scalar

KB = 8.617333262e-5          # eV/K
Q = 1.602176634e-19          # C
H = 4.135667696e-15          # eV s
C = 2.99792458e8             # m/s
CPH = 2 * np.pi / (H ** 3 * C ** 2)                 # photons / (s m2 eV3), hemispherical
E = np.linspace(0.005, 8.0, 16000)                  # eV (the grid matters at the test tolerances)
HC_EV_UM = 1.239841984
GENERATOR_VERSION = '1.0'

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARAMS_FILE = os.path.join(REPO, 'data', 'ss_tandem_params.json')
TABLE_FILE = os.path.join(REPO, 'data', 'ss_tandem_2J.npz')
PARAMS_FILE_BEAR = os.path.join(REPO, 'data', 'ss_tandem_params_bear.json')
TABLE_FILE_BEAR = os.path.join(REPO, 'data', 'ss_tandem_2J_bear.npz')

# parameter-file key -> SSParams field
_KEYS = {'n_junctions': 'n_junctions', 'R_sub': 'R_sub', 'a_above': 'a_above', 'f_parasitic': 'f_parasitic',
         'W_oc_V': 'W_oc', 'T_ref_C': 'T_ref_C', 'dVoc_dT_V_per_K': 'dVoc_dT', 'n_ideal': 'n_ideal',
         'Rs_ohm_cm2': 'Rs', 'R_th_K_cm2_per_W': 'R_th', 'T_sink_C': 'T_sink_C', 'emissivity': 'emissivity',
         'fill_factor': 'ff'}


@dataclass(frozen=True)
class SSParams:
    """Her assumptions (defaults = the Dec 2026 parameter file)."""
    n_junctions: int = 2
    R_sub: float = 0.98
    a_above: float = 1.0
    f_parasitic: float = 0.10
    W_oc: float = 0.200
    T_ref_C: float = 25.0
    dVoc_dT: float = -0.002
    n_ideal: float = 1.0
    Rs: float = 0.0
    R_th: float = 0.5
    T_sink_C: float = 25.0
    emissivity: float = 1.0      # emitter: 1 = blackbody, < 1 = gray body
    ff: float = 0.0              # fixed fill factor (P = Jsc x Voc x FF); 0 = diode maximum power point

    @classmethod
    def from_dict(cls, d):
        """From the parameter-file dict (its key names). Emitter 'blackbody' (emissivity 1) or 'gray' (with its
        emissivity), view factor 1."""
        em = str(d.get('emitter', 'blackbody')).lower()
        if em not in ('blackbody', 'gray') or float(d.get('view_factor', 1.0)) != 1.0:
            raise ValueError("ss_tandem: emitter 'blackbody' or 'gray' with view_factor 1 only")
        if em == 'blackbody' and float(d.get('emissivity', 1.0)) != 1.0:
            raise ValueError("ss_tandem: a blackbody emitter has emissivity 1 (use emitter 'gray')")
        if em == 'gray' and 'emissivity' not in d:
            raise ValueError("ss_tandem: emitter 'gray' needs its emissivity")
        return cls(**{f: (int(d[k]) if f == 'n_junctions' else float(d[k] or 0.0)) for k, f in _KEYS.items()
                      if k in d})

    def to_file_dict(self):
        inv = {f: k for k, f in _KEYS.items()}
        return {inv[k]: v for k, v in asdict(self).items()}


def load_params(path=PARAMS_FILE):
    """Parameter file -> (SSParams, the file's dict incl. label / source / grid)."""
    with open(path, encoding='utf-8') as fh:
        d = json.load(fh)
    return SSParams.from_dict(d), d


# ---- physics (her model; numerics as the spec's reference implementation) ----------------------------------
def _cum(y):
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(E))])


@functools.lru_cache(maxsize=512)
def _spectra(T_e_C, emissivity=1.0):
    T = T_e_C + 273.15
    with np.errstate(over='ignore'):
        phi = CPH * E ** 2 / np.expm1(E / (KB * T)) / 1e4        # photons / (s cm2 eV)
    if emissivity != 1.0:
        phi = emissivity * phi                                   # gray body
    return _cum(phi), _cum(phi * E * Q)                          # (photons/s/cm2, W/cm2) from E = 0


def spectra(T_e_C, emissivity=1.0):
    """Cumulative photon flux and power from E = 0 (gray body of this emissivity, 1 = blackbody; VF = 1), cached."""
    return _spectra(float(T_e_C), float(emissivity))


def _at(c, e):
    return c[-1] if np.isinf(e) else float(np.interp(e, E, c))


def performance(T_e_C, gaps, p=SSParams()):
    """Cell of the given gaps [eV] (any number of series junctions) under a blackbody emitter at T_e_C ->
    dict(P_max, J_mp, Jph, Voc, Q_above, Q_below, T_cell_C, eta_total, eta_inband, gaps). Fluxes per cm2 of cell."""
    F, P = spectra(T_e_C, p.emissivity)
    g = np.sort(np.asarray(gaps, float))[::-1]                  # top junction first
    edges = np.concatenate([[np.inf], g])
    Jph = np.array([Q * p.a_above * (1 - p.f_parasitic) * (_at(F, edges[i]) - _at(F, edges[i + 1]))
                    for i in range(len(g))])                    # A/cm2; top absorbs all above its gap
    Q_above = p.a_above * (P[-1] - _at(P, g[-1]))               # all absorbed above-gap power
    Q_below = (1 - p.R_sub) * _at(P, g[-1])
    Q_abs = Q_above + Q_below
    Tc = p.T_sink_C
    for _ in range(60):                                         # cell temperature fixed point
        Vt = p.n_ideal * KB * (Tc + 273.15)
        Voc = g - p.W_oc + p.dVoc_dT * (Tc - p.T_ref_C)         # per junction
        if p.ff:                                                # fixed fill factor (her v4): P = Jsc Voc FF
            J_mp = float(Jph.min())                             # series: the smallest photocurrent (Jsc)
            P_max = J_mp * float(np.sum(Voc)) * p.ff
        else:                                                   # diode maximum power point
            J0 = Jph / np.expm1(Voc / Vt)

            def negP(J):
                return -J * (np.sum(Vt * np.log1p((Jph - J) / J0)) - J * p.Rs)
            r = minimize_scalar(negP, bounds=(1e-9 * Jph.min(), Jph.min() * (1 - 1e-12)),
                                method='bounded', options={'xatol': 1e-11 * Jph.min()})
            P_max, J_mp = -r.fun, r.x
        Tc_new = p.T_sink_C + p.R_th * (Q_abs - P_max)
        if abs(Tc_new - Tc) < 1e-7:
            Tc = Tc_new
            break
        Tc = Tc_new
    return dict(P_max=P_max, J_mp=J_mp, Jph=Jph, Voc=Voc, Q_above=Q_above, Q_below=Q_below,
                T_cell_C=Tc, eta_total=P_max / Q_abs, eta_inband=P_max / Q_above, gaps=g)


def top_gap_for(T_C, Eb, p=SSParams()):
    """Top gap maximizing power (equivalently efficiency: Q_abs depends only on Eb) for bottom gap Eb [eV]."""
    r = minimize_scalar(lambda d: -performance(T_C, [Eb + d, Eb], p)['P_max'],
                        bounds=(0.01, 1.5), method='bounded', options={'xatol': 1e-7})
    return Eb + r.x


def Eb_opt(T_d, p=SSParams()):
    """Bottom gap [eV] maximizing eta_total at T_d [C], top gap re-optimized for each trial bottom gap."""
    kT = KB * (T_d + 273.15)
    f = lambda Eb: -performance(T_d, [top_gap_for(T_d, Eb, p), Eb], p)['eta_total']      # noqa: E731
    return minimize_scalar(f, bounds=(4 * kT, 8 * kT), method='bounded', options={'xatol': 1e-6}).x


def cell_gaps(T_d, dEg=0.0, p=SSParams(), Eb0=None):
    """Cell designed for T_d [C], bottom gap lowered by |dEg| (dEg <= 0) for more power density -> (top, bottom)
    [eV]. Eb0: Eb_opt(T_d, p) if already known."""
    Eb = (Eb_opt(T_d, p) if Eb0 is None else Eb0) + dEg
    return top_gap_for(T_d, Eb, p), Eb


def max_power_point(T_C, p=SSParams(), lo=0.3, hi=1.2):
    """Maximum P_max over both gaps at T_C (top gap re-optimized per bottom gap) -> (Eb, P_max)."""
    r = minimize_scalar(lambda Eb: -performance(T_C, [top_gap_for(T_C, Eb, p), Eb], p)['P_max'],
                        bounds=(lo, hi), method='bounded', options={'xatol': 1e-5})
    return r.x, -r.fun


# ---- table ---------------------------------------------------------------------------------------------------
def axis(spec):
    """[start, stop, step] inclusive of both ends -> array."""
    a, b, s = (float(v) for v in spec)
    n = int(round((b - a) / s)) + 1
    return np.round(a + s * np.arange(n), 10)


def table_block(args):
    """One T_design of the table (pool worker): -> dict(Eb_opt, Et[dEg], arrays[dEg, dT] of eta_inband, eta_total,
    P_max, Q_above, Q_below, T_cell_C)."""
    T_d, dEg_axis, dT_axis, pd = args
    p = SSParams(**pd)
    eb0 = Eb_opt(T_d, p)
    n, m = len(dEg_axis), len(dT_axis)
    out = {k: np.zeros((n, m)) for k in ('eta_inband', 'eta_total', 'P_max', 'Q_above', 'Q_below', 'T_cell_C')}
    Et = np.zeros(n)
    for i, dE in enumerate(dEg_axis):
        et, eb = cell_gaps(T_d, dE, p, Eb0=eb0)
        Et[i] = et
        for j, dT in enumerate(dT_axis):
            r = performance(T_d + dT, [et, eb], p)
            for k in out:
                out[k][i, j] = r[k]
    return dict(Eb_opt=eb0, Et=Et, **out)


def direct_point(args):
    """Self-check worker: (T_d, dEg, dT, params dict) -> (Eb_opt, eta_inband of the cell designed for T_d with dEg,
    run at T_d + dT)."""
    T_d, dE, dT, pd = args
    p = SSParams(**pd)
    eb0 = Eb_opt(T_d, p)
    et, eb = cell_gaps(T_d, dE, p, Eb0=eb0)
    return eb0, performance(T_d + dT, [et, eb], p)['eta_inband']


class Table:
    """A generated table file: axes, arrays, meta and the interpolators the 2J_SS case uses (built once)."""

    def __init__(self, path=TABLE_FILE):
        from scipy.interpolate import CubicSpline, RegularGridInterpolator
        self.path = os.path.abspath(path)
        with np.load(self.path, allow_pickle=False) as z:
            self.data = {k: z[k] for k in z.files}
        self.meta = json.loads(str(self.data['meta']))
        self.T_axis = self.data['T_design_C']
        self.dEg_axis = self.data['dEg_eV']
        self.dT_axis = self.data['dT_emitter_C']
        self.Eb_spline = CubicSpline(self.T_axis, self.data['Eb_opt'])
        self.Et_interp = RegularGridInterpolator((self.T_axis, self.dEg_axis), self.data['Et'])
        self.eta_interp = RegularGridInterpolator((self.T_axis, self.dEg_axis, self.dT_axis),
                                                  self.data['eta_inband'], method='linear')

    @property
    def params(self):
        return SSParams.from_dict(self.meta['params'])

    def eta_inband(self, T_emitter_C, T_design_C, dEg=0.0):
        """eta_inband [fraction] of the cell designed for T_design_C (bottom gap offset dEg), at T_emitter_C
        (array ok). The offset T_emitter - T_design is clamped to the table axis (the caller warns)."""
        T_e = np.asarray(T_emitter_C, float)
        dT = np.clip(T_e - float(T_design_C), self.dT_axis[0], self.dT_axis[-1])
        pts = np.stack(np.broadcast_arrays(np.full(dT.shape, float(T_design_C)), np.full(dT.shape, float(dEg)), dT), -1)
        return self.eta_interp(pts.reshape(-1, 3)).reshape(dT.shape)


@functools.lru_cache(maxsize=8)
def load_table(path=TABLE_FILE):
    """Table of a file, cached by path."""
    return Table(path)


# ---- maps (check against her figures) -----------------------------------------------------------------------
def map_grid(p=SSParams(), T=None, Eb=None):
    """Her figures' grid (top gap re-optimized at each point) -> dict(T, Eb, eta_total [%], P_max, T_cell)."""
    T = np.arange(1400.0, 2000.0 + 1e-9, 20.0) if T is None else np.asarray(T, float)
    Eb = np.round(np.arange(0.40, 1.40 + 1e-9, 0.01), 10) if Eb is None else np.asarray(Eb, float)
    eta, P, Tc = (np.zeros((len(Eb), len(T))) for _ in range(3))
    for j, t in enumerate(T):
        for i, eb in enumerate(Eb):
            r = performance(t, [top_gap_for(t, eb, p), eb], p)
            eta[i, j], P[i, j], Tc[i, j] = r['eta_total'] * 100, r['P_max'], r['T_cell_C']
    return dict(T=T, Eb=Eb, eta=eta, P=P, T_cell=Tc)


def _title(p):
    em = 'blackbody' if p.emissivity == 1.0 else f"gray emitter eps = {p.emissivity:g}"
    pw = f"FF = {p.ff:g}" if p.ff else f"n = {p.n_ideal:g} diode MPP, Rs = {p.Rs:g} ohm cm2"
    return (f"{em}, VF = 1, above-gap refl./shading {(1 - p.a_above) * 100:g}%, {p.R_sub * 100:g}% sub-gap "
            f"reflectance, {p.f_parasitic * 100:g}% parasitic above-gap absorption, Voc = Eg/q - {p.W_oc:g} V at "
            f"{p.T_ref_C:g} C, {p.dVoc_dT * 1e3:g} mV/C per junction, {pw}, R_th = {p.R_th:g} C cm2/W, "
            f"{p.T_sink_C:g} C sink")


def plot_maps(p=SSParams(), out_dir='.', label='SS', T=None, Eb=None, grid=None):
    """Redraw her two figures (efficiency and power-density maps, top gap re-optimized per point) from the
    parameters -> (paths of the two PNGs, grid). A few minutes at her grid; pass a coarser T / Eb to speed up."""
    import matplotlib
    import matplotlib.pyplot as plt
    g = grid or map_grid(p, T, Eb)
    TT, EE = np.meshgrid(g['T'], g['Eb'])
    paths = []
    import textwrap
    title = '\n'.join(textwrap.wrap(_title(p), 110))
    # efficiency map + max-efficiency bottom gap
    fig, ax = plt.subplots(figsize=(8.5, 6))
    cf = ax.contourf(TT, EE, g['eta'], levels=np.arange(0, 56, 2), cmap='viridis')
    cs = ax.contour(TT, EE, g['eta'], levels=[20, 30, 35, 40, 45, 48, 50, 52], colors='w', linewidths=0.8)
    ax.clabel(cs, fmt='%g%%', fontsize=8)
    ax.plot(g['T'], g['Eb'][np.argmax(g['eta'], axis=0)], 'r-', lw=2, label='max-efficiency bottom gap')
    fig.colorbar(cf, ax=ax, label='Total efficiency eta_total [%]')
    ax.set(xlabel='Emitter temperature [C]', ylabel='Bottom bandgap [eV]')
    ax.set_title(f"{label}: 2J tandem efficiency\n{title}", fontsize=8)
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    paths.append(os.path.join(out_dir, f"{label}_efficiency_map.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    # power-density map + cell-temperature lines + max-power bottom gap
    fig, ax = plt.subplots(figsize=(8.5, 6))
    cf = ax.contourf(TT, EE, g['P'], levels=40, cmap='magma')
    cs = ax.contour(TT, EE, g['P'], levels=[1, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30], colors='w', linewidths=0.8)
    ax.clabel(cs, fmt='%g', fontsize=8)
    ct = ax.contour(TT, EE, g['T_cell'], levels=np.arange(30, 61, 5), colors='c', linestyles='--', linewidths=0.8)
    ax.clabel(ct, fmt='%g C', fontsize=7)
    ax.plot(g['T'], g['Eb'][np.argmax(g['P'], axis=0)], 'w-', lw=2, label='max-power bottom gap')
    fig.colorbar(cf, ax=ax, label='Power density P_max [W/cm2]')
    ax.set(xlabel='Emitter temperature [C]', ylabel='Bottom bandgap [eV]')
    ax.set_title(f"{label}: 2J tandem power density (dashed: cell temperature)\n{title}", fontsize=8)
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    paths.append(os.path.join(out_dir, f"{label}_power_map.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    matplotlib.pyplot.close('all')
    return paths, g


def git_commit():
    import subprocess
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:                                # noqa: BLE001
        return None


def today():
    return _dt.date.today().isoformat()
