"""System-scale steel tank model (steel_tank_system_brief.md).

Takes per-stick results of the tinless model and builds the full plant around them:
hot zone (stick / heater layout: thermal/layout.py), API 650-class tank, Thermax insulation, graded graphite ->
oxide support columns, forced-air finned floor, foundation, heat losses by path and
a low / central / high capex breakdown. Closed-form or 1-D integrals only (ms per
call), all inputs from the YAML `tank:` block (defaults in TANK_DEFAULTS).

Temperatures in this module are in degC unless a name ends in _K.

Entry points
    stick_from_run(m, r)                 per-stick inputs from a build_tinless model + run
    tank_system(stick, cfg)              full system from per-stick inputs
    tank_system_reference(hz, cfg)       same, hot zone given directly (verification, §7.2)
    cell_loss_sink(m, cfg)               roof + floor loss sink for a built model, before its run
    CellLossSink.for_storage(storage)    -> Q_sink_fn for run_simulation / run_heating_simulation
    calibrate_f3d(...)                   column lateral-pickup factor vs the v3 FEA point
"""
import copy
import math
import warnings
from dataclasses import dataclass, field, fields

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from .properties import ins_tcx, thermax_tcx, thermax_tcx_integral

SIGMA = 5.670374419e-8
G = 9.81
R_GAS = 8.314462618
C2K = 273.15
RHO_STEEL = 7850.0
KCAL = 4184.0

# --------------------------------------------------------------------------
# Defaults (brief §8). Every cost is [low, central, high]; all are placeholders.
# --------------------------------------------------------------------------
TANK_DEFAULTS = {
    'P_rated': 25.0e6, 'duration_hr': 50.0,
    # stick / heater pattern (thermal/layout.py): checkerboard | hex6 | honeycomb | hex3; perimeter heaters
    # always (every stick fully surrounded), feasible stick counts below 20
    'layout': 'checkerboard',
    'T_amb': 15.0, 'T_air_design': 40.0,
    't_side': 1.0, 't_top': 1.0, 'L_bot': 2.0,
    'H_wd': None, 'H_deck': 2.0, 'c_shell': 0.05,
    'soil_allowable': 225e3,
    'thermax': {'rho': 640.0},           # k(T) in properties.thermax_tcx
    # rigid graphite felt (RGF) sheet under the whole storage zone: between the block and the column tops and the
    # bottom Thermax (Nate 2026-12-26: 2 in), on top of L_bot. Heat: in series with each column (through the sheet
    # over the column head, widened by 45 deg spreading) and with the bottom Thermax; k(T) = properties.ins_tcx.
    # Load: the column heads bear on it (F / A_top, warned above sigma_allow). thickness 0 / None -> no sheet.
    'base_rgf': {'thickness': 0.0508,
                 'rho': 180.0,           # kg/m3 (PLACEHOLDER: typical RGF board 0.15-0.20 g/cm3)
                 'sigma_allow': 1.0e6},  # Pa compressive allowable under the column heads (PLACEHOLDER, no
                                         #   supplier data; typical RGF board crush strength ~1 MPa at room T)
    'columns': {'pitch': None, 'thickness': 0.23, 'w_max': 0.513,
                # w_min: smallest graphite width (None -> the buckling check sets the smallest section; Nate
                # 2026-12-23: columns just large enough for their load). The v3 design used 0.135 m.
                'w_min': None,
                # storage-block bricks: each rests on 2 columns, so one column carries at most half a brick's
                # footprint (Nate 2026-12-23); None -> no brick limit (area from w_max and the creep allowable)
                'block_length': None, 'block_width': None,
                # sections narrower than the thickness are round, the same area (Nate 2026-12-23); False -> the
                # v3 rectangle (thickness x width) at every size
                'round_below_thickness': True,
                # Euler buckling at the neck: P_cr = pi^2 E I / (K L_bot)^2 >= buckling_sf x F, with the neck's
                # weakest-axis I over the whole column height (conservative: the graded top is stiffer). The
                # neck section grows to meet it. E: ISO-68 class graphite ~10 GPa (PLACEHOLDER)
                'E_graphite': 10.0e9, 'buckling_K': 1.0, 'buckling_sf': 3.0,
                'sigma_ref': 2.81e6, 'T_ref': 2400.0, 'n': 3.8, 'Q_kcal': 50.0,
                'sigma_cap': 20e6, 'T1': 1200.0, 'L_graphite': None,
                # oxide post material (k_oxide): dense sintered alumina (Nate 2026-12-21: the performant kind,
                # its cost is small next to the heat loss) or 'high_al' refractory (the earlier model, 3 MPa).
                # sigma_ox 10 MPa for dense alumina at <= T1 for 30 yr: an estimate, no creep data yet
                # (Nate 2026-12-22); it also brings the post to about the graphite neck size
                'oxide': 'dense_alumina', 'sigma_ox': 10.0e6,
                # graphite foot flare: from the neck (the graded section's width where the flare starts) out
                # to the oxide post's width (A_ox / thickness), each side at flare_angle from vertical
                # (Nate 2026-12-21: 45 deg); None / 0 -> no flare (the graphite steps onto the oxide post)
                'flare_angle': 45.0,
                'rho_graphite': 1850.0, 'rho_oxide': 3950.0, 'f_3D': 0.85, 'plate_area': 0.36,
                # column heat at the FOOT / 1-D column heat, for the floor hot-spot check: the FEA
                # column carries 1.2 kW at the top and 2.1 kW at the foot (it collects heat from
                # the Thermax around it) vs 1.73 kW 1-D -> 2.1 / 1.73 = 1.21 (v3 FEA point).
                # f_3D (total bottom heat) is not used for the spot.
                'f_foot': 1.21},
    'floor': {'plate_t': 0.020, 'k_steel': 45.0, 'fin_h': 0.14, 'fin_t': 0.010, 'fin_pitch': 0.14,
              'channel_clearance': 0.05, 'v_air': 6.0, 'K_minor': 3.0, 'eta_fan': 0.6,
              # v_air_auto: size the air speed per design, the lowest in [v_air_min, v_air_max] that keeps the
              # floor max and the column spot at T_limit_design on the design day (T_air_design); fan power goes
              # ~ v^3. False -> the fixed v_air. (Nate 2026-12-10)
              'v_air_auto': True, 'v_air_min': 1.0, 'v_air_max': 20.0,
              'T_limit_normal': 93.0, 'T_limit_annexM': 200.0,
              # design limit on the floor max / column spot (warning + optimizer constraint); None ->
              # T_limit_annexM. Below Annex M to keep headroom for a cooling-fan failure.
              'T_limit_design': None},
    # foundation pressure = everything over the tank footprint, incl. the floor build-up
    'foundation': {'rho_concrete': 2400.0,      # kg/m3 structural mat (costs.mat_thickness) + HT slab
                   'slab_t': 0.30,              # m high-temperature concrete slab (PLACEHOLDER)
                   'cellular_glass_t': 0.20,    # m (PLACEHOLDER)
                   'rho_cellular_glass': 120.0,  # kg/m3
                   'hung_kg_per_pair': 1500.0},  # kg per stick + heater pair hung from the deck: stick,
                                                 #   heater, liner, shades, drives (PLACEHOLDER); x (N_ps + N_h) / 2
    'shell': {'h_out': 10.0, 'emissivity': 0.9, 'h_headspace': 3.0, 'emis_insulation': 0.9},
    'costs': {
        'steel_per_t': [5000, 7500, 10000], 't_shell': 0.011, 't_bottom': 0.008,
        'bottom_annular_frac': 0.10, 'roof_kg_m2': 88.0,
        'deck_kg_m2': [80, 120, 160], 'deck_per_t': [5000, 6000, 8000],
        'gas_tight_fixed': [0.15e6, 0.3e6, 0.45e6], 'per_penetration': [750, 1500, 2250],
        'thermax_per_kg': [1.5, 2.5, 4.0],
        'column_graphite_per_kg': [5, 10, 15], 'oxide_per_kg': [1, 2, 4],
        'bearing_plate_t': 0.05,                  # m steel bearing plate thickness (area: columns.plate_area)
        'structural_steel_per_kg': [3.0, 5.0, 8.0],   # $/kg fabricated structural steel (bearing plates)
        'tie_grid': [700, 1500, 2300],
        'floor_per_m2': [720, 935, 1150], 'slab_per_m2': [330, 470, 610],
        'cellular_glass_per_m2': [110, 165, 220], 'mat_per_m3': [870, 1300, 1800], 'mat_thickness': 1.0,
        'fans_per_m3s': [7500, 10000, 15000],
        'base_rgf_per_m3': [10000, 15000, 20000],  # $/m3 RGF board under the storage zone (PLACEHOLDER: central
                                                   #   = the shade vanes' machined RGF, costs.shade_rgf_per_m3)
        'storage_graphite_per_kg': [1.0, 1.0, 1.0],
    },
    'economics': {'elec_price': 87.0, 'heater_eff': 0.9},
    'block_axial_losses': True,   # roof + floor losses in the stick / heater runs (CellLossSink)
}

# Air at ~60 C (brief §5.4)
AIR = dict(rho=1.060, mu=2.008e-5, k=0.02808, cp=1007.0, Pr=0.720)


def merge_defaults(cfg_tank=None):
    """Deep-merge a YAML `tank:` dict over TANK_DEFAULTS."""
    out = copy.deepcopy(TANK_DEFAULTS)

    def _num(v):
        # PyYAML (YAML 1.1) reads 25.0e6 as a string; accept it as a number
        if isinstance(v, str):
            try:
                return float(v)
            except ValueError:
                return v
        if isinstance(v, list):
            return [_num(x) for x in v]
        return v

    def _m(d, s):
        for k, v in (s or {}).items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                _m(d[k], v)
            else:
                d[k] = _num(v)
    _m(out, cfg_tank)
    return out


# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------
def k_thermax(T):
    """Thermax [W/m-K], T in C (properties.thermax_tcx)."""
    return thermax_tcx(np.asarray(T, float) + C2K)


def phi_thermax(Tc, Th):
    """Kirchhoff integral of Thermax k from Tc to Th [W/m], T in C (exact)."""
    return thermax_tcx_integral(np.asarray(Tc, float) + C2K, np.asarray(Th, float) + C2K)


_KG_T = np.array([20, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400], float)
_KG_K = np.array([115, 100, 85, 73, 62, 54, 49, 45, 42, 40, 39, 37, 34], float)


def k_graphite(T):
    """Column graphite k [W/m-K], T in C. Mersen 2020 datasheet table from
    Tank_Enclosure_Model.ipynb, used as the ISO-68 curve (flag: not an ISO-68 datasheet)."""
    return np.interp(np.clip(T, _KG_T[0], _KG_T[-1]), _KG_T, _KG_K)


# exact cumulative integral of the piecewise-linear table (constant beyond the ends)
_KG_CUM = np.concatenate([[0.0], np.cumsum(0.5 * (_KG_K[1:] + _KG_K[:-1]) * np.diff(_KG_T))])


_KG_SLOPE = np.diff(_KG_K) / np.diff(_KG_T)


def _cum_kg(T):
    """int_{T_0}^{T} k_graphite (quadratic within each linear-k segment)."""
    T = np.asarray(T, float)
    Tc = np.clip(T, _KG_T[0], _KG_T[-1])
    i = np.clip(np.searchsorted(_KG_T, Tc, side='right') - 1, 0, len(_KG_T) - 2)
    d = Tc - _KG_T[i]
    inside = _KG_CUM[i] + _KG_K[i] * d + 0.5 * _KG_SLOPE[i] * d ** 2
    return inside + _KG_K[-1] * np.maximum(T - _KG_T[-1], 0) - _KG_K[0] * np.maximum(_KG_T[0] - T, 0)


def psi_graphite(a, b):
    """int_a^b k_graphite dT [W/m] (exact)."""
    return float(_cum_kg(b) - _cum_kg(a))


OXIDES = ('dense_alumina', 'high_al')
# dense sintered alumina (>= 99.5 %, ~3950 kg/m3): k = A + B exp(-c (T - 20)), T in C, the evaluated fit of
# Munro, J. Am. Ceram. Soc. 80 (1997) 1919 (20-1400 C)
_AL_A, _AL_B, _AL_C = 5.5, 34.5, 0.0033


def k_oxide(T, kind='dense_alumina'):
    """Oxide post k [W/m-K], T in C. kind (columns.oxide): 'dense_alumina' (default from 2026-12-21:
    Munro 1997 fit 5.5 + 34.5 exp(-0.0033 (T - 20))) or 'high_al' (high-Al refractory, the earlier
    model: 2.8 + 1000/T[K])."""
    T = np.asarray(T, float)
    if kind == 'high_al':
        return 2.8 + 1000.0 / (T + C2K)
    if kind != 'dense_alumina':
        raise ValueError(f"columns.oxide {kind!r}: use one of {OXIDES}")
    return _AL_A + _AL_B * np.exp(-_AL_C * (T - 20.0))


def psi_oxide(a, b, kind='dense_alumina'):
    """int_a^b k_oxide dT [W/m] (exact)."""
    if kind == 'high_al':
        return 2.8 * (b - a) + 1000.0 * math.log((b + C2K) / (a + C2K))
    if kind != 'dense_alumina':
        raise ValueError(f"columns.oxide {kind!r}: use one of {OXIDES}")
    return _AL_A * (b - a) + _AL_B / _AL_C * (math.exp(-_AL_C * (a - 20.0)) - math.exp(-_AL_C * (b - 20.0)))


def rgf_thickness(c):
    """Base RGF sheet thickness [m] (tank.base_rgf.thickness; 0 = no sheet)."""
    return float((c.get('base_rgf') or {}).get('thickness') or 0.0)


# RGF k (properties.ins_tcx, piecewise linear in C with integer breakpoints): exact cumulative integral on a 1 K
# grid, and the graphite one tabulated for inversion
_RGF_T = np.arange(0.0, 3501.0, 1.0)
_RGF_K = ins_tcx(_RGF_T + C2K)
_RGF_CUM = np.concatenate([[0.0], np.cumsum(0.5 * (_RGF_K[1:] + _RGF_K[:-1]))])
_KG_GRID = np.arange(-100.0, 3501.0, 1.0)
_KG_GRID_CUM = _cum_kg(_KG_GRID)


def _cum_rgf(T):
    """int_0^T k_RGF dT [W/m], T in C (linear beyond the table)."""
    T = np.asarray(T, float)
    return (np.interp(T, _RGF_T, _RGF_CUM) + _RGF_K[-1] * np.maximum(T - _RGF_T[-1], 0.0)
            - _RGF_K[0] * np.maximum(_RGF_T[0] - T, 0.0))


def psi_rgf(a, b):
    """int_a^b k_RGF dT [W/m] (properties.ins_tcx)."""
    return float(_cum_rgf(b) - _cum_rgf(a))


def rgf_head_area(cd, c, t=None):
    """Area of the base RGF sheet that feeds one column [m2]: the column head section widened by 45 deg spreading
    to the sheet's mid-thickness (round head: diameter + t; rectangle: (width + t)(thickness + t)), at most the area
    per column. An estimate: the block above and the head below are graphite (near isothermal faces)."""
    t = rgf_thickness(c) if t is None else t
    col, A = c['columns'], cd.A_top
    if _round(col, A):
        a = math.pi / 4.0 * (math.sqrt(4.0 * A / math.pi) + t) ** 2
    else:
        a = (A / col['thickness'] + t) * (col['thickness'] + t)
    return min(a, cd.pitch ** 2)


def column_heat_rgf(cd, T_hot, T_floor, c):
    """1-D heat through one built column under the base RGF sheet (sheet over the head area rgf_head_area, then
    the column's graphite and oxide, the same heat in all three). -> (Q_1D, T_joint, T_column_top). No sheet ->
    column_heat with the top at T_hot."""
    t = rgf_thickness(c)
    if t <= 0.0:
        Q, Tj = column_heat(cd, T_hot, T_floor)
        return Q, Tj, float(T_hot)
    A_r = rgf_head_area(cd, c, t)
    c_h = float(_cum_rgf(T_hot))

    def temps(Q):
        Tc = float(np.interp(c_h - Q * t / A_r, _RGF_CUM, _RGF_T))
        Tj = float(np.interp(float(_cum_kg(Tc)) - Q * cd.S_g, _KG_GRID_CUM, _KG_GRID))
        return Tc, Tj
    Q0 = column_heat(cd, T_hot, T_floor)[0]          # no sheet: an upper bound
    Q = brentq(lambda q: psi_oxide(T_floor, temps(q)[1], cd.oxide) / cd.S_ox - q, 0.0, Q0, xtol=1e-6)
    Tc, Tj = temps(Q)
    return Q, Tj, Tc


def thermax_heat(T_hot, T_floor, c):
    """Bottom Thermax heat flux [W/m2] under the base RGF sheet (sheet and Thermax in series) and the
    sheet / Thermax interface temperature. -> (q, T_interface)"""
    t, L = rgf_thickness(c), c['L_bot']
    if t <= 0.0:
        return float(phi_thermax(T_floor, T_hot)) / L, float(T_hot)
    c_h = float(_cum_rgf(T_hot))
    Ti = brentq(lambda x: (c_h - float(_cum_rgf(x))) / t - float(phi_thermax(T_floor, x)) / L,
                T_floor, T_hot, xtol=1e-6)
    return float(phi_thermax(T_floor, Ti)) / L, Ti


def sigma_allow(T, col):
    """Creep-limited column allowable [Pa], T in C (brief §5.3):
    sigma_ref * exp[Q/(nR) (1/T - 1/T_ref)], capped at sigma_cap."""
    a = col['Q_kcal'] * KCAL / (col['n'] * R_GAS)
    s = col['sigma_ref'] * np.exp(a * (1.0 / (np.asarray(T, float) + C2K) - 1.0 / (col['T_ref'] + C2K)))
    return np.minimum(s, col['sigma_cap'])


# --------------------------------------------------------------------------
# Inputs from the per-stick model (brief §2)
# --------------------------------------------------------------------------
@dataclass
class StickInputs:
    P_stick: float          # W_e, discharge-average electrical power (Nate, 2026-11-18)
    E_stick_e: float        # J_e delivered over the discharge
    E_stick_th: float       # J_th stored between T_min and T_max
    V_block: float          # m3 graphite per stick
    r_out: float
    r_in: float
    H_block: float
    L_ps: float
    T_min: float            # C
    T_max: float            # C
    rho_g: float            # storage graphite density used by the stick model [kg/m3]
    t_discharge: float      # s
    eta_block: float = 0.45  # electricity / heat leaving the block (post-hoc loss correction)
    t: np.ndarray = None    # s, discharge history
    T_avg: np.ndarray = None  # C, volume-weighted block average
    T_top: np.ndarray = None  # C, top ring average (roof face)
    T_bot: np.ndarray = None  # C, bottom ring average (floor face)
    A_hcav_default: float = None  # m2 heater cavity plan area (square, side pi r_hcav / 2), from the element + area_ratio
    E_sink: float = 0.0           # J removed by Q_sink_fn during the discharge (roof + floor losses)
    cell_losses_in_run: bool = False  # roof + floor losses already in the stick run (CellLossSink)
    # particulate bed (thermal/bed.py): iso-graphite cavity-wall plates. wall_t: the stick cavity's plate [m]
    # (outside the cavity side pi r_in / 2); A_hcav_default then includes the heater cavity's plate, whose own
    # plan area is wall_A_h [m2]; wall_rho the plate density. 0: the graphite block (no plates)
    wall_t: float = 0.0
    wall_A_h: float = 0.0
    wall_rho: float = 1850.0


def _ring_weights(storage):
    b = storage.block
    nR = storage.num_rad_segments
    r = b.rad_in + np.arange(nR + 1) * (b.rad_out - b.rad_in) / nR
    return np.diff(r ** 2)                      # radial ring area weights


def ring_means(T_dist, storage):
    """Volume-weighted mean temperature of each axial ring [same units as T_dist]."""
    w = _ring_weights(storage)
    return (np.asarray(T_dist) * w).sum(axis=1) / w.sum()


def _stick_geometry(m):
    """Per-stick geometry and stored heat from a built (not necessarily run) model (storage medium
    m.storage.mat; a particulate bed's cavity-wall plate stores heat too)."""
    st = m.storage
    mat = st.mat
    rin, rout = st.block.rad_in, st.block.rad_out
    H = float(m.H_block)
    V = math.pi * (rout ** 2 - rin ** 2) * H
    T_lo, T_hi = float(m.T_min), float(m.T_max)
    rho = float(mat.rho(0.5 * (T_lo + T_hi)))
    E_th = rho * V * quad(lambda T: float(mat.cp(T)), T_lo, T_hi)[0]
    if st.wall is not None:                     # plate: C(T) per m2 x wall area 2 pi r_in H
        E_th += 2 * math.pi * rin * H * quad(lambda T: float(st.wall.C(T)), T_lo, T_hi)[0]
    hc = m.cfg.get('heater', {}) if isinstance(m.cfg, dict) else {}
    A_h = None
    if hc.get('area_ratio'):
        from .heater import element, cavity
        el = element(hc, H, T_lo)
        A_h = cavity(el, el['r_h'] * hc['area_ratio'])['A']   # square (tube) or rectangle (hairpin)
    return dict(r_in=rin, r_out=rout, H=H, V=V, T_lo=T_lo, T_hi=T_hi, rho=rho, E_th=E_th, A_h=A_h,
                L=float(m.L))


def stick_from_run(m, r):
    """Per-stick inputs from a build_tinless model `m` and its discharge results `r`
    (run with snap_every set for the top/bottom ring histories; else start/end only)."""
    st = m.storage
    t, dt = r['time'], np.diff(r['time'])
    on = np.asarray(r['ps_active'][1:], bool)
    E_e = float(np.sum((r['P_elec'][1:] * dt)[on]))
    E_rad = float(np.sum((r['Q_rad'][1:] * dt)[on]))
    qs = np.asarray(r.get('Q_sink', np.zeros_like(t)), float)
    if len(qs) != len(t):
        raise ValueError(f"results['Q_sink'] has {len(qs)} entries vs {len(t)} time points")
    E_sink = float(np.sum((qs[1:] * dt)[on]))
    t_end = float(r['t_ps_removed'] if r['t_ps_removed'] is not None else t[-1])
    g = _stick_geometry(m)
    rin, rout, H, V, T_lo, T_hi, rho, E_th, A_h = (g[k] for k in
                                                   ('r_in', 'r_out', 'H', 'V', 'T_lo', 'T_hi', 'rho', 'E_th', 'A_h'))
    # volume-weighted block average and top / bottom ring histories from the snapshots
    snaps = np.asarray(r['temp_snapshots'])
    ts = np.asarray(r['snap_times'])
    dz = st.axial_dz()
    w = _ring_weights(st)
    rm = np.array([ring_means(s, st) for s in snaps])
    Tv = (rm * dz).sum(axis=1) / dz.sum()
    keep = ts <= t_end + 1e-6
    t_on = t[: int(np.searchsorted(t, t_end, side='right'))]
    # time base = solver steps; T_avg from the step record corrected to a volume weighting
    T_step = np.interp(t_on, ts[keep], Tv[keep]) if keep.sum() > 2 else np.asarray(r['T_avg'])[: len(t_on)]
    del w
    return StickInputs(
        P_stick=E_e / t_end, E_stick_e=E_e, E_stick_th=E_th, V_block=V, r_out=rout, r_in=rin,
        H_block=H, L_ps=float(m.L), T_min=T_lo - C2K, T_max=T_hi - C2K, rho_g=rho, t_discharge=t_end,
        eta_block=E_e / E_rad if E_rad else 0.45,
        t=t_on, T_avg=T_step - C2K,
        T_top=np.interp(t_on, ts[keep], rm[keep, -1]) - C2K,
        T_bot=np.interp(t_on, ts[keep], rm[keep, 0]) - C2K,
        A_hcav_default=A_h, E_sink=E_sink, cell_losses_in_run=E_sink > 0)


# --------------------------------------------------------------------------
# §3 hot zone
# --------------------------------------------------------------------------
@dataclass
class HotZone:
    N_ps: int
    N_h: int
    D_hot: float
    H_block: float
    m_graphite: float       # kg storage graphite
    E_th: float             # J stored (swing)
    A_c: float = np.nan     # catchment area per stick
    pitch: float = np.nan   # stick-heater spacing
    fill: float = np.nan
    E_e: float = np.nan     # J_e delivered (N * E_stick_e)
    E_required: float = np.nan
    energy_mismatch: float = np.nan   # N E_stick_e / (P_rated * duration) - 1
    A_hcav: float = np.nan
    L_ps: float = 3.0
    layout: str = 'checkerboard'          # stick / heater pattern (thermal/layout.py)
    cluster: dict = None                  # layout.plan(): tier, group, unit-spacing stick / heater xy
    m_graphite_swing: float = np.nan      # kg graphite of the stick cells (the part that swings)
    m_walls: float = 0.0                  # kg iso-graphite cavity-wall plates (particulate bed; 0 for the block)

    @property
    def A_hot(self):
        return math.pi * self.D_hot ** 2 / 4


def cavity_webs(r_in, r_out, r_hcav, rot=None, layout='checkerboard', t_s=0.0, t_h=0.0, hcav_ab=None, info=None):
    """Graphite wall ('web') thickness between neighboring cavities of the layout (thermal/layout.py):
    stick-heater spacing d from the plan area per stick (layout.spacing). Stick and heater cavities are
    squares of side pi r / 2 (r_in, r_hcav: their perimeter-equivalent radii in the 1-D models), both
    turned `rot` deg (None: 0 or 45 deg, whichever has the thicker thinnest wall). A particulate bed: t_s, t_h
    the stick / heater cavity-wall plates; the webs are then the bed between the plates' outer faces.
    hcav_ab (a, b) [m]: a rectangular heater cavity (hairpin heater, thermal.heater.cavity) instead of the
    square; its turn relative to the stick cavities is searched too (layout.webs_rect). info: a dict that
    gets rot (and hrot) used.
    -> (d, {'stick-heater', 'stick-stick', 'heater-heater'} [m])"""
    from . import layout as LY
    S = LY.square_side(r_in) + 2 * t_s
    if hcav_ab is not None:
        a, b = (float(x) + 2 * t_h for x in hcav_ab)
        d = LY.spacing(layout, r_out, r_in, a * b, t_wall=t_s)
        r, hr, w = LY.webs_rect(layout, S, a, b, d, rot=rot)
        if info is not None:
            info.update(rot=r, hrot=hr)
        return d, w
    S_h = LY.square_side(r_hcav) + 2 * t_h
    d = LY.spacing(layout, r_out, r_in, S_h ** 2, t_wall=t_s)
    r, w = LY.webs(layout, S, S_h, d, rot=rot)
    if info is not None:
        info.update(rot=r, hrot=0.0)
    return d, w


def size_hot_zone(st, P_rated, duration_hr, A_hcav, layout='checkerboard'):
    """Plant layout: N_ps = the smallest feasible stick count >= ceil(P_rated / P_stick) of the
    pattern (layout.plan: Tier A clusters below 20 sticks, round clusters above), N_h its heaters
    (every stick fully surrounded). Spacing d from the plan area per stick, hot zone = the circle about
    the cluster that encloses the graphite (the tank footprint and its losses).
    Graphite (cost, load; Nate 2026-12-02): the convex outline of the cavities' lattice cells
    (layout.graphite_outline: an octagon for the small checkerboard clusters) less the cavities, so the
    perimeter heaters carry their graphite and the notches between them are filled; the rest of the circle
    is insulation;
    the stick cells' graphite (N_ps x V_block) is the part that swings (E_th, fill -> the roof / floor
    sink spread over the cells)."""
    from . import layout as LY
    lay = LY.plan(layout, int(math.ceil(P_rated / st.P_stick)))
    N, N_h = lay['N'], lay['N_h']
    E_req = P_rated * duration_hr * 3600.0
    t_w = float(st.wall_t or 0.0)
    d = LY.spacing(layout, st.r_out, st.r_in, A_hcav, t_wall=t_w)   # A_hcav: the heater cavity's plan area (square)
    D = LY.footprint(lay, d)
    A_hot = math.pi * D ** 2 / 4
    S = math.pi * st.r_in / 2.0 + 2 * t_w                     # stick cavity footprint (+ its wall plate)
    p = LY.PATTERNS[lay['pattern']]
    A_out = LY.outline_area(lay) * d * d                       # graphite outline (convex hull of the lattice cells)
    V_all = max(A_out - N * S ** 2 - N_h * A_hcav, 0.0) * st.H_block
    V_swing = N * st.V_block
    S0 = math.pi * st.r_in / 2.0
    m_walls = (N * (S ** 2 - S0 ** 2) + N_h * float(st.wall_A_h or 0.0)) * st.H_block * st.wall_rho
    return HotZone(N_ps=N, N_h=N_h, D_hot=D, H_block=st.H_block, m_graphite=max(V_all, V_swing) * st.rho_g,
                   E_th=N * st.E_stick_th, A_c=A_hot / N, pitch=d, fill=V_swing / (A_hot * st.H_block),
                   E_e=N * st.E_stick_e, E_required=E_req, energy_mismatch=N * st.E_stick_e / E_req - 1.0,
                   A_hcav=A_hcav, L_ps=st.L_ps, layout=lay['pattern'], cluster=lay,
                   m_graphite_swing=V_swing * st.rho_g, m_walls=m_walls)


# --------------------------------------------------------------------------
# §4 tank geometry
# --------------------------------------------------------------------------
@dataclass
class TankGeometry:
    D_tank: float
    H_tank: float
    r_i: float
    r_o: float
    H_wd: float
    A_hot: float
    A_tank: float
    p_bear: float           # Pa on the column grid
    warnings: list = field(default_factory=list)


def tank_geometry(hz, c):
    r_i = hz.D_hot / 2
    D_t = hz.D_hot + 2 * c['t_side'] + 2 * c['c_shell']
    H_wd = c['H_wd'] if c['H_wd'] is not None else hz.L_ps + c['t_top']
    t_r = rgf_thickness(c)
    H_t = c['L_bot'] + t_r + hz.H_block + c['t_top'] + H_wd + c['H_deck']
    A_hot = math.pi * r_i ** 2
    # storage graphite + top Thermax + the base RGF sheet, carried by the columns (sticks, liners and
    # heaters hang from the deck; shade vanes, ~1% of block mass, are neglected)
    p = G * ((hz.m_graphite + hz.m_walls) / A_hot + c['thermax']['rho'] * c['t_top']
             + float((c.get('base_rgf') or {}).get('rho', 0.0)) * t_r)
    w = []
    if not 10 <= H_t <= 30:
        w.append(f"H_tank {H_t:.1f} m outside the usual API 650 range 10-30 m")
    if not 15 <= D_t <= 80:
        w.append(f"D_tank {D_t:.1f} m outside the usual API 650 range 15-80 m")
    if p > 225e3:
        w.append(f"column-grid bearing {p / 1e3:.0f} kPa > 225 kPa (beyond CSP hot-tank precedent)")
    return TankGeometry(D_tank=D_t, H_tank=H_t, r_i=r_i, r_o=r_i + c['t_side'], H_wd=H_wd,
                        A_hot=A_hot, A_tank=math.pi * D_t ** 2 / 4, p_bear=p, warnings=w)


# --------------------------------------------------------------------------
# §5.2 walls, edges, roof
# --------------------------------------------------------------------------
def _surface_q(Ts, Ta, h, eps):
    return h * (Ts - Ta) + eps * SIGMA * ((Ts + C2K) ** 4 - (Ta + C2K) ** 4)


def side_wall(T_hot, geo, hz, c):
    """Cylindrical Thermax wall over H_block; shell cold face to ambient. -> (Q, T_shell)."""
    sh = c['shell']
    ln = math.log(geo.r_o / geo.r_i)
    A_o = 2 * math.pi * geo.r_o * hz.H_block

    def res(Ts):
        return 2 * math.pi * hz.H_block * phi_thermax(Ts, T_hot) / ln \
            - A_o * _surface_q(Ts, c['T_amb'], sh['h_out'], sh['emissivity'])
    Ts = brentq(res, c['T_amb'], T_hot, xtol=1e-6)
    return 2 * math.pi * hz.H_block * phi_thermax(Ts, T_hot) / ln, Ts


def roof(T_hot, geo, c):
    """Planar top Thermax -> headspace (argon convection + radiation) -> deck -> ambient.
    -> (Q, T_insulation_top, T_deck)."""
    sh = c['shell']
    A_h, A_d = geo.A_hot, geo.A_tank
    eps_hs = 1.0 / (1.0 / sh['emis_insulation'] + A_h / A_d * (1.0 / sh['emissivity'] - 1.0))

    def Tc_of(Td):          # insulation top face for a given deck temperature
        f = lambda Tc: phi_thermax(Tc, T_hot) / c['t_top'] - _surface_q(Tc, Td, sh['h_headspace'], eps_hs)
        return brentq(f, Td, T_hot, xtol=1e-6)

    def res(Td):
        Tc = Tc_of(Td)
        return A_h * phi_thermax(Tc, T_hot) / c['t_top'] \
            - A_d * _surface_q(Td, c['T_amb'], sh['h_out'], sh['emissivity'])
    Td = brentq(res, c['T_amb'] + 1e-9, T_hot - 1.0, xtol=1e-6)
    Tc = Tc_of(Td)
    return A_h * phi_thermax(Tc, T_hot) / c['t_top'], Tc, Td


# --------------------------------------------------------------------------
# §5.3 bottom stack: graded graphite -> oxide columns in parallel with Thermax
# --------------------------------------------------------------------------
@dataclass
class ColumnDesign:
    N_col: float
    pitch: float            # m square grid
    F: float                # N per column
    A_top: float            # m2 graphite at T_max
    A_joint: float          # m2 graphite at T1
    A_ox: float
    L_g: float
    L_ox: float
    V_g: float              # m3 graphite per column
    V_ox: float
    A_mean: float
    S_g: float              # shape integral int dz/A over the graphite segment [1/m]
    S_ox: float
    T_design: float
    T_floor_design: float
    A_neck: float = 0.0     # m2 graphite where the flare starts (= A_joint without a flare)
    L_flare: float = 0.0    # m flare length (0: no flare)
    T_neck: float = 0.0     # C at the top of the flare (= joint T without a flare), at the design point
    oxide: str = 'dense_alumina'
    area_rule: str = 'w_max'    # what sets the area per column: 'w_max' (creep at the hot face) | 'block' | 'pitch'
    A_min: float = 0.0      # m2 smallest graphite section allowed (max of buckling and w_min)
    neck_rule: str = 'creep'    # what sets the neck: 'creep' | 'buckling' | 'w_min'
    P_cr: float = 0.0       # N Euler load of the neck section over L_bot
    A_plate: float = 0.0    # m2 bearing plate per column (columns.plate_area, at most the area per column)
    warnings: list = field(default_factory=list)


def _round(col, A):
    """True where a section of area A is round (narrower than the thickness, columns.round_below_thickness)."""
    t = col['thickness']
    return bool(col.get('round_below_thickness', True)) and A < t * t


def section_width(A, col):
    """Width of a column section of area A [m]: the diameter where it is round, else A / thickness."""
    return math.sqrt(4.0 * A / math.pi) if _round(col, A) else A / col['thickness']


def section_label(A, col):
    """'101 mm dia' (round) or '513 x 230 mm' (rectangle)."""
    w = section_width(A, col) * 1e3
    return f"{w:.0f} mm dia" if _round(col, A) else f"{w:.0f} x {col['thickness'] * 1e3:.0f} mm"


def section_I(A, col):
    """Weakest-axis second moment of area [m4] of a column section of area A."""
    if _round(col, A):
        return A * A / (4.0 * math.pi)
    t = col['thickness']
    w = A / t
    return min(w * t ** 3, t * w ** 3) / 12.0


def buckling_area(F, L_bot, col):
    """Smallest section whose Euler load over the column height, pi^2 E I / (K L_bot)^2, is buckling_sf x F."""
    I_req = col.get('buckling_sf', 3.0) * F * (col.get('buckling_K', 1.0) * L_bot) ** 2 / (
        math.pi ** 2 * col.get('E_graphite', 10.0e9))
    hi = 1.0
    while section_I(hi, col) < I_req:
        hi *= 4.0
    return brentq(lambda A: section_I(A, col) - I_req, 1e-12, hi, xtol=1e-12, rtol=1e-10)


def min_section(col):
    """Area of the w_min section [m2] (round of diameter w_min where narrower than the thickness); 0 if None."""
    w = col.get('w_min')
    if not w:
        return 0.0
    t = col['thickness']
    if col.get('round_below_thickness', True) and w < t:
        return math.pi * w * w / 4.0
    return w * t


def _flare_piece(A1, A2, col, tan):
    """One flare piece of a single shape from A1 up to A2 (width or diameter grows by 2 tan per m)."""
    if A2 <= A1:
        return 0.0, 0.0, 0.0
    if _round(col, 0.5 * (A1 + A2)):
        D1, D2 = math.sqrt(4 * A1 / math.pi), math.sqrt(4 * A2 / math.pi)
        return ((D2 - D1) / (2 * tan), 4.0 / math.pi * (1 / D1 - 1 / D2) / (2 * tan),
                math.pi * (D2 ** 3 - D1 ** 3) / (24 * tan))
    t = col['thickness']
    L = 0.5 * (A2 - A1) / t / tan
    return L, L * math.log(A2 / A1) / (A2 - A1), 0.5 * L * (A1 + A2)


def flare_geometry(A_neck, A_ox, col):
    """Graphite foot flare from the neck section A_neck out to the oxide post's section A_ox: the width (or
    diameter, for a round section) grows linearly, each side at columns.flare_angle from vertical. A round
    neck under a rectangular post flares round up to the thickness-square area, then as a rectangle. No flare
    when the angle is None / 0 or the oxide post is not wider than the neck. -> (L_f, S_f = int dz/A, V_f)"""
    ang = col.get('flare_angle')
    if not ang or A_ox <= A_neck:
        return 0.0, 0.0, 0.0
    tan = math.tan(math.radians(float(ang)))
    t2 = col['thickness'] ** 2
    if col.get('round_below_thickness', True) and A_neck < t2 < A_ox:
        parts = (_flare_piece(A_neck, t2, col, tan), _flare_piece(t2, A_ox, col, tan))
        return tuple(sum(p[i] for p in parts) for i in range(3))
    return _flare_piece(A_neck, A_ox, col, tan)


def flare_profile(A_neck, A_ox, col, n=60):
    """Flare section against height s up from the joint (0 .. L_f): -> (s, A(s)); empty without a flare."""
    L_f = flare_geometry(A_neck, A_ox, col)[0]
    if L_f == 0.0:
        return np.zeros(0), np.zeros(0)
    A = np.geomspace(A_ox, A_neck, n)
    s = np.array([flare_geometry(a, A_ox, col)[0] for a in A])
    return s, A


def column_area(p_bear, T_hot, col):
    """Load-bearing area per column [m2] and its rule: columns.pitch (if set) -> pitch^2 ('pitch'); else the
    smaller of the capacity area, sigma_allow(T_hot) w_max thickness / p_bear ('w_max'), and half a storage
    brick's footprint, block_length x block_width / 2 (each brick rests on 2 columns; 'block')."""
    if col.get('pitch') is not None:
        return float(col['pitch']) ** 2, 'pitch'
    A_cap = float(sigma_allow(T_hot, col)) * col['w_max'] * col['thickness'] / p_bear
    if col.get('block_length') and col.get('block_width'):
        A_blk = 0.5 * float(col['block_length']) * float(col['block_width'])
        if A_blk < A_cap:
            return A_blk, 'block'
    return A_cap, 'w_max'


def column_pitch(p_bear, T_hot, col):
    """Square-grid pitch [m] = sqrt(column_area): the grid spacing with the same column count."""
    return math.sqrt(column_area(p_bear, T_hot, col)[0])


def design_columns(A_hot, p_bear, T_hot, T_floor, L_bot, col, pitch=None):
    """Size the columns at the peak hot-face temperature (area follows local T).
    pitch None -> column_pitch(p_bear, T_hot, col).

    Joint placement:
      columns.L_graphite None -> joint AT T1 (brief §5.3); segment lengths follow from
                                 1-D continuity (L_g = int k A dT / Q).
      columns.L_graphite = x  -> graphite segment length fixed (e.g. a built design);
                                 the joint temperature is an output, warned if > T1
                                 (T1 is then the oxide's maximum service temperature).

    Flare (columns.flare_angle, flare_geometry): the graphite then has a graded part (area A_g(T), hot face
    down to the neck temperature T_n) and a flare of fixed shape (the neck section A_g(T_n) widening to A_ox
    at the joint). With the joint at T1 the neck temperature solves Q S_f = Psi_g(T1, T_n), where
    Q = (I(T_n) + A_ox Psi_ox(T_floor, T1)) / (L_bot - L_f): the 1-D heat is the same in every part and the
    three lengths add to L_bot.

    Area per column (column_area): the w_max creep capacity, or half a storage brick where that is smaller.
    The section is A_g(T) = max(F / sigma_allow(T), A_min) at every height, so the column is just large enough
    for its load; A_min = the larger of the buckling section (buckling_area: Euler at the neck over L_bot)
    and the optional w_min. Sections narrower than the thickness are round (columns.round_below_thickness).
    Oxide post section A_ox = max(F / sigma_ox, A_g(T1)): never narrower than the graphite standing on it."""
    if pitch is None:
        A_c, rule = column_area(p_bear, T_hot, col)
    else:
        A_c, rule = float(pitch) ** 2, 'pitch'
    p = math.sqrt(A_c)
    N = A_hot / A_c
    F = p_bear * A_c
    T1 = col['T1']
    ox = col.get('oxide', 'dense_alumina')
    A_bk, A_w = buckling_area(F, L_bot, col), min_section(col)
    A_min = max(A_bk, A_w)
    w = []
    Tg = np.linspace(T_floor, T_hot, 4001)
    Ag = np.maximum(F / sigma_allow(Tg, col), A_min)
    # oxide post: the larger of its stress area (F / sigma_ox) and the graphite section at T1, so the post is
    # never narrower than the column base standing on it (Nate 2026-12-31; a buckling-sized neck used to be
    # ~2x the stress area). A_g grows with T, so a joint at or below T1 never overhangs the post.
    A_ox = max(F / col['sigma_ox'], max(F / float(sigma_allow(T1, col)), A_min))
    kA = k_graphite(Tg) * Ag
    # cumulative integrals measured from the hot end: I(Tj) = int_Tj^T_hot k A dT
    cI = np.concatenate([[0.0], np.cumsum(0.5 * (kA[1:] + kA[:-1]) * np.diff(Tg))])
    cJ = np.concatenate([[0.0], np.cumsum(0.5 * (kA[1:] * Ag[1:] + kA[:-1] * Ag[:-1]) * np.diff(Tg))])
    I_of = lambda Tj: float(cI[-1] - np.interp(Tj, Tg, cI))
    J_of = lambda Tj: float(cJ[-1] - np.interp(Tj, Tg, cJ))
    A_g = lambda T: max(F / float(sigma_allow(T, col)), A_min)
    flare = lambda Tn: flare_geometry(A_g(Tn), A_ox, col)        # (L_f, S_f, V_f) for a neck at Tn
    L_fix = col.get('L_graphite')
    if L_fix is None:
        if T_hot <= T1:
            raise ValueError(f"hot face {T_hot:.0f} C <= graphite/oxide transition T1 {T1:.0f} C")
        Tj = T1
        P_ox = A_ox * psi_oxide(T_floor, T1, ox)

        def Q_of(Tn):                    # 1-D column heat [W] for a neck at Tn
            return (I_of(Tn) + P_ox) / (L_bot - flare(Tn)[0])

        def res(Tn):
            return Q_of(Tn) * flare(Tn)[1] - psi_graphite(T1, Tn)
        if flare(T1)[0] == 0.0:
            Tn = T1
        elif res(T_hot) > 0:
            raise ValueError(f"column flare ({flare(T_hot)[0]:.2f} m or more) does not fit in L_bot {L_bot:.2f} m "
                             f"with the joint at T1 {T1:.0f} C")
        else:
            Tn = brentq(res, T1, T_hot, xtol=1e-6)
        Q1 = Q_of(Tn)
        L_g = I_of(Tn) / Q1 + flare(Tn)[0]
    else:
        L_g = float(L_fix)
        if not 0 < L_g < L_bot:
            raise ValueError(f"columns.L_graphite {L_g} must lie in (0, L_bot = {L_bot})")

        def Q_Tj(Tn):                    # heat and joint T for a neck at Tn, graphite length L_g
            L_f, S_f, _ = flare(Tn)
            if L_f >= L_g:
                raise ValueError(f"column flare {L_f:.2f} m >= columns.L_graphite {L_g:.2f} m")
            Q = I_of(Tn) / (L_g - L_f)
            if S_f == 0.0:
                return Q, Tn
            target = Q * S_f             # = Psi_g(Tj, Tn) across the flare
            if target >= psi_graphite(T_floor, Tn):
                return Q, T_floor
            return Q, brentq(lambda x: psi_graphite(x, Tn) - target, T_floor, Tn, xtol=1e-6)

        def res(Tn):
            Q, Tj_ = Q_Tj(Tn)
            return Q * (L_bot - L_g) - A_ox * psi_oxide(T_floor, Tj_, ox)
        Tn = brentq(res, T_floor + 1e-6, T_hot - 1e-6, xtol=1e-6)
        Q1, Tj = Q_Tj(Tn)
        if Tj > T1:
            w.append(f"graphite/oxide joint {Tj:.0f} C > oxide limit T1 {T1:.0f} C")
    L_f, _, V_f = flare(Tn)
    L_ox = L_bot - L_g
    if L_ox <= 0:
        w.append(f"oxide segment length {L_ox:.3f} m <= 0")
    V_g = J_of(Tn) / Q1 + V_f
    V_ox = A_ox * max(L_ox, 0.0)
    A_n = A_g(Tn)
    neck = 'creep' if F / float(sigma_allow(Tn, col)) >= A_min else ('buckling' if A_bk >= A_w else 'w_min')
    P_cr = math.pi ** 2 * col.get('E_graphite', 10.0e9) * section_I(A_n, col) / (
        col.get('buckling_K', 1.0) * L_bot) ** 2
    return ColumnDesign(N_col=N, pitch=p, F=F, A_top=A_g(T_hot), A_joint=A_ox if L_f > 0 else A_g(Tj), A_ox=A_ox,
                        L_g=L_g, L_ox=L_ox, V_g=V_g, V_ox=V_ox, A_mean=(V_g + V_ox) / L_bot,
                        S_g=psi_graphite(Tj, T_hot) / Q1, S_ox=max(L_ox, 1e-9) / A_ox, T_design=T_hot,
                        T_floor_design=T_floor, A_neck=A_n, L_flare=L_f, T_neck=Tn, oxide=ox, area_rule=rule,
                        A_min=A_min, neck_rule=neck, P_cr=P_cr, A_plate=min(col['plate_area'], A_c), warnings=w)


def rgf_bearing(cd, c):
    """Bearing stress of a column head on the base RGF sheet [Pa] (F / A_top) and whether it is within
    base_rgf.sigma_allow (None when there is no sheet or no allowable). -> (stress, ok)"""
    if rgf_thickness(c) <= 0.0:
        return 0.0, None
    s = cd.F / cd.A_top
    sa = (c.get('base_rgf') or {}).get('sigma_allow')
    return s, (None if not sa else bool(s <= float(sa)))


def column_heat(cd, T_hot, T_floor):
    """1-D heat through one built column (fixed geometry) for any hot/cold face:
    Kirchhoff in each segment (exact: Q dz/A = -k dT; the graphite's S_g includes the flare), joint
    temperature from continuity. -> (Q_1D, T_joint)."""
    f = lambda Tj: psi_graphite(Tj, T_hot) / cd.S_g - psi_oxide(T_floor, Tj, cd.oxide) / cd.S_ox
    Tj = brentq(f, T_floor, T_hot, xtol=1e-6)
    return psi_graphite(Tj, T_hot) / cd.S_g, Tj


def bottom_heat(cd, A_hot, T_hot, T_floor, c):
    """Total bottom heat [W] at the given faces (T_hot = the block's underside; with the base RGF sheet the
    columns and the bottom Thermax start below it: column_heat_rgf, thermax_heat) -> dict."""
    col = c['columns']
    Q1, Tj, T_top = column_heat_rgf(cd, T_hot, T_floor, c)
    q_thx, T_thx = thermax_heat(T_hot, T_floor, c)
    Q_col = col['f_3D'] * Q1
    Q_thx = (A_hot - cd.N_col * cd.A_mean) * q_thx
    Q = cd.N_col * Q_col + Q_thx
    return dict(Q_bot=Q, Q_col_each=Q_col, Q_col_total=cd.N_col * Q_col, Q_thx=Q_thx,
                q_bot=Q / A_hot, col_share=cd.N_col * Q_col / Q, T_joint=Tj, T_col_top=T_top, T_thx_top=T_thx,
                Q_col_foot=col.get('f_foot', 1.0) * Q1,      # heat at the column foot (spot check)
                A_plate=getattr(cd, 'A_plate', 0.0) or col['plate_area'])


# --------------------------------------------------------------------------
# §5.4 finned floor, forced air
# --------------------------------------------------------------------------
def floor_limit(c):
    """Floor temperature limit used for warnings and the optimizer constraint [C]:
    floor.T_limit_design if set, else floor.T_limit_annexM."""
    f = c['floor']
    return float(f['T_limit_design']) if f.get('T_limit_design') is not None else float(f['T_limit_annexM'])


def floor_air(Q_bot, q_bot, Q_col_foot, D_tank, T_in, c, A_plate=None):
    """Finned floor, single pass across the tank (flow length = D_tank). The air warms
    linearly along the path, so the floor maximum and the column hot spot are at the
    OUTLET end: T_air,out = T_in + dT_air. Column spot: the column-foot heat (Q_col_foot,
    f_foot x 1-D) over the bearing plate area (A_plate; None -> columns.plate_area), above the background
    flux q_bot."""
    f = c['floor']
    s = f['fin_pitch'] - f['fin_t']
    H_ch = f['fin_h'] + f['channel_clearance']
    D_h = 4 * s * H_ch / (2 * (s + H_ch))
    Re = AIR['rho'] * f['v_air'] * D_h / AIR['mu']
    ff = (0.79 * math.log(Re) - 1.64) ** -2
    Nu = (ff / 8) * (Re - 1000) * AIR['Pr'] / (1 + 12.7 * math.sqrt(ff / 8) * (AIR['Pr'] ** (2 / 3) - 1))
    h = Nu * AIR['k'] / D_h
    mH = math.sqrt(2 * h / (f['k_steel'] * f['fin_t'])) * f['fin_h']
    eta = math.tanh(mH) / mH
    h_eff = h * ((f['fin_pitch'] - f['fin_t']) + eta * 2 * f['fin_h']) / f['fin_pitch']
    Vdot = f['v_air'] * D_tank * s * H_ch / f['fin_pitch']
    dT = Q_bot / (AIR['rho'] * Vdot * AIR['cp'])
    T_max = T_in + dT + q_bot / h_eff
    q_col = Q_col_foot / (A_plate or c['columns']['plate_area'])
    dp = (ff * D_tank / D_h + f['K_minor']) * AIR['rho'] * f['v_air'] ** 2 / 2
    return dict(h=h, Re=Re, eta_fin=eta, h_eff=h_eff, Vdot=Vdot, dT_air=dT,
                T_floor_avg=T_in + 0.5 * dT + q_bot / h_eff, T_floor_max=T_max,
                T_floor_col=T_max + (q_col - q_bot) / h_eff, dp=dp, P_fan=dp * Vdot / f['eta_fan'],
                margin_normal=f['T_limit_normal'] - T_max, margin_annexM=f['T_limit_annexM'] - T_max)


def bottom_and_floor(cd, A_hot, D_tank, T_hot, T_in, c, tol=1e-3, max_iter=60, T_floor=None):
    """Bottom stack + floor solved together (floor average = cold face). T_floor pins it."""
    if T_floor is not None:
        b = bottom_heat(cd, A_hot, T_hot, T_floor, c)
        fl = floor_air(b['Q_bot'], b['q_bot'], b['Q_col_foot'], D_tank, T_in, c, b['A_plate'])
        return b, fl, dict(converged=True, n_iter=0, T_floor=T_floor)
    Tf = T_in + 30.0
    for it in range(max_iter):
        b = bottom_heat(cd, A_hot, T_hot, Tf, c)
        fl = floor_air(b['Q_bot'], b['q_bot'], b['Q_col_foot'], D_tank, T_in, c, b['A_plate'])
        if abs(fl['T_floor_avg'] - Tf) < tol:
            return b, fl, dict(converged=True, n_iter=it + 1, T_floor=Tf)
        Tf = fl['T_floor_avg']
    return b, fl, dict(converged=False, n_iter=max_iter, T_floor=Tf)


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------
def losses(T_side, T_top, T_bot, geo, hz, cd, c, T_air=None):
    """All loss paths [W] for given hot-face temperatures (C); air inlet = T_air (default T_amb)."""
    T_air = c['T_amb'] if T_air is None else T_air
    Q_side, T_shell = side_wall(T_side, geo, hz, c)
    Q_edge = 2 * 0.54 * math.pi * hz.D_hot * phi_thermax(T_shell, T_side)
    Q_top, T_ins_top, T_deck = roof(T_top, geo, c)
    b, fl, it = bottom_and_floor(cd, geo.A_hot, geo.D_tank, T_bot, T_air, c)
    tot = Q_side + Q_edge + Q_top + b['Q_bot']
    return dict(Q_side=Q_side, Q_edge=Q_edge, Q_top=Q_top, Q_bot=b['Q_bot'], Q_bot_col=b['Q_col_total'],
                Q_bot_thx=b['Q_thx'], Q_total=tot, q_bot=b['q_bot'], T_shell=T_shell,
                T_ins_top=T_ins_top, T_deck=T_deck, T_joint=b['T_joint'], T_col_top=b['T_col_top'],
                T_thx_top=b['T_thx_top'], T_floor_avg=fl['T_floor_avg'],
                T_floor_max=fl['T_floor_max'], P_fan=fl['P_fan'], floor_converged=it['converged'])


# --------------------------------------------------------------------------
# §6 costs
# --------------------------------------------------------------------------
def costs(hz, geo, cd, fl_design, c):
    k = c['costs']
    th = c['thermax']
    lines = {}
    i3 = range(3)

    def add(name, qty, rate, unit):
        rate = np.broadcast_to(np.asarray(rate, float), (3,))
        qty = np.broadcast_to(np.asarray(qty, float), (3,))
        lines[name] = dict(qty=qty.tolist(), unit=unit, cost=(qty * rate).tolist())

    D, A_t = geo.D_tank, geo.A_tank
    m_shell = math.pi * D * geo.H_tank * k['t_shell'] * RHO_STEEL / 1e3
    m_bot = A_t * k['t_bottom'] * RHO_STEEL * (1 + k['bottom_annular_frac']) / 1e3
    m_roof = A_t * k['roof_kg_m2'] / 1e3
    add('tank shell', m_shell, k['steel_per_t'], 't')
    add('tank bottom', m_bot, k['steel_per_t'], 't')
    add('roof, ring girder, wind girders', m_roof, k['steel_per_t'], 't')
    m_deck = np.asarray(k['deck_kg_m2'], float) * A_t / 1e3
    add('deck trusses', m_deck, k['deck_per_t'], 't')
    n_pen = hz.N_ps + hz.N_h
    lines['gas tightness, nozzles'] = dict(qty=[n_pen] * 3, unit='penetrations',
                                           cost=[k['gas_tight_fixed'][i] + k['per_penetration'][i] * n_pen for i in i3])
    t_r = rgf_thickness(c)
    H_side = c['L_bot'] + t_r + hz.H_block + c['t_top']
    V_side = math.pi * (geo.r_o ** 2 - geo.r_i ** 2) * H_side
    V_top = geo.A_hot * c['t_top']
    V_bot = geo.A_hot * c['L_bot'] - cd.N_col * (cd.V_g + cd.V_ox)
    for nm, V in (('Thermax side', V_side), ('Thermax top', V_top), ('Thermax bottom', V_bot)):
        add(nm, V * th['rho'], k['thermax_per_kg'], 'kg')
    V_rgf = geo.A_hot * t_r
    add('base RGF sheet', V_rgf, k.get('base_rgf_per_m3', 0.0), 'm3')
    col = c['columns']
    add('column graphite', cd.N_col * cd.V_g * col['rho_graphite'], k['column_graphite_per_kg'], 'kg')
    add('oxide posts', cd.N_col * cd.V_ox * col['rho_oxide'], k['oxide_per_kg'], 'kg')
    add('bearing plates', cd.N_col * (getattr(cd, 'A_plate', 0.0) or c['columns']['plate_area'])
        * k['bearing_plate_t'] * RHO_STEEL,
        k['structural_steel_per_kg'], 'kg')
    add('column tie grid', cd.N_col, k['tie_grid'], 'columns')
    add('floor plate, fins, welds', A_t, k['floor_per_m2'], 'm2')
    add('HT slab, rails, firebrick', A_t, k['slab_per_m2'], 'm2')
    add('cellular glass', A_t, k['cellular_glass_per_m2'], 'm2')
    add('structural mat', A_t * k['mat_thickness'], k['mat_per_m3'], 'm3')
    add('fans, louvres, exhaust, controls', fl_design['Vdot'], k['fans_per_m3s'], 'm3/s')
    tot = np.sum([v['cost'] for v in lines.values()], axis=0)
    groups = {
        'containment': ('tank shell', 'tank bottom', 'roof, ring girder, wind girders', 'deck trusses',
                        'gas tightness, nozzles'),
        'insulation': ('Thermax side', 'Thermax top', 'Thermax bottom', 'base RGF sheet'),
        'supports': ('column graphite', 'oxide posts', 'bearing plates', 'column tie grid'),
        'floor & foundation': ('floor plate, fins, welds', 'HT slab, rails, firebrick', 'cellular glass',
                               'structural mat', 'fans, louvres, exhaust, controls'),
    }
    by_group = {g: np.sum([lines[n]['cost'] for n in ns], axis=0).tolist() for g, ns in groups.items()}
    storage_g = (hz.m_graphite * np.asarray(k['storage_graphite_per_kg'], float)).tolist()
    weights = dict(steel_t=m_shell + m_bot + m_roof, deck_t=float(m_deck[1]),
                   thermax_t=(V_side + V_top + V_bot) * th['rho'] / 1e3,
                   column_graphite_t=cd.N_col * cd.V_g * col['rho_graphite'] / 1e3,
                   oxide_t=cd.N_col * cd.V_ox * col['rho_oxide'] / 1e3,
                   base_rgf_t=V_rgf * float((c.get('base_rgf') or {}).get('rho', 0.0)) / 1e3)
    return dict(lines=lines, groups=by_group, total=tot.tolist(), storage_graphite=storage_g, weights=weights)


# --------------------------------------------------------------------------
# Full system
# --------------------------------------------------------------------------
@dataclass
class TankResult:
    hz: HotZone
    geo: TankGeometry
    cols: ColumnDesign
    design: dict            # peak (T_max, design-day air): losses + floor
    floor_design: dict
    loss_peak: dict         # T_max, annual-mean air
    loss_cycle: dict        # time-average over the discharge history
    cost: dict
    loss_fn: object         # Q_loss(T_hot) [W], uniform hot face, annual-mean air
    foundation_pressure: float
    economics: dict
    stick_correction: dict
    warnings: list
    cfg: dict
    _cell_sink: object = None    # CellLossSink of this system (roof + floor loss per cell), built on first use
    _sink_args: tuple = None

    @property
    def cell_sink(self):
        """CellLossSink of this plant (tabulated on first access: 40 roof + bottom solves; the optimizer
        never needs it, so tank_system does not build it)."""
        if self._cell_sink is None and self._sink_args is not None:
            self._cell_sink = CellLossSink.from_system(*self._sink_args)
        return self._cell_sink

    def summary(self):
        """Printable report (multi-line str)."""
        hz, g, cd, L = self.hz, self.geo, self.cols, self.loss_cycle
        _c = self.cfg['columns']
        E = hz.E_th
        lo, mid, hi = self.cost['total']
        e_th = E / 3.6e6
        e_e = (hz.E_e / 3.6e6) if np.isfinite(hz.E_e) else np.nan
        lines = [
            f"Hot zone: {hz.N_ps} sticks + {hz.N_h} heaters, D_hot {hz.D_hot:.1f} m x H {hz.H_block:.1f} m, "
            f"fill {hz.fill:.2f}, graphite {hz.m_graphite / 1e3:,.0f} t, stored {E / 3.6e12:.2f} GWh_th",
        ]
        if np.isfinite(hz.energy_mismatch):
            lines.append(f"  energy: N x E_stick_e = {hz.E_e / 3.6e12:.3f} GWh_e vs required "
                         f"{hz.E_required / 3.6e12:.3f} GWh_e ({hz.energy_mismatch * 100:+.1f}%, not resized)")
        lines += [
            f"Tank: D {g.D_tank:.1f} m x H {g.H_tank:.1f} m (withdrawal {g.H_wd:.1f} m), bearing "
            f"{g.p_bear / 1e3:.0f} kPa, foundation {self.foundation_pressure / 1e3:.0f} kPa "
            f"(allowable {self.cfg['soil_allowable'] / 1e3:.0f})",
            f"Columns: {cd.N_col:.0f} @ {cd.pitch:.2f} m pitch ({cd.pitch ** 2:.2f} m2 each, set by "
            f"{_AREA_RULE.get(cd.area_rule, cd.area_rule)}; {cd.F / 1e3:.0f} kN each), graphite "
            f"{section_label(cd.A_top, _c)} -> neck {section_label(cd.A_neck, _c)} ({cd.neck_rule})"
            + (f", flared to {section_label(cd.A_joint, _c)} over {cd.L_flare:.2f} m" if cd.L_flare > 0 else '')
            + f" ({cd.L_g:.2f} m) + {cd.oxide.replace('_', ' ')} {section_label(cd.A_ox, _c)} ({cd.L_ox:.2f} m); "
            f"neck buckling {cd.P_cr / cd.F:.1f} x load; graphite {self.cost['weights']['column_graphite_t']:.0f} t, "
            f"f_3D {self.cfg['columns']['f_3D']:.2f}",
        ]
        t_r = rgf_thickness(self.cfg)
        if t_r > 0:
            s_r = rgf_bearing(cd, self.cfg)[0]
            lines.append(f"Base RGF sheet: {t_r * 1e3:.1f} mm under the whole storage zone ({self.geo.A_hot * t_r:.0f} m3); "
                         f"at the peak the column tops run at {self.loss_peak['T_col_top']:.0f} C and the bottom "
                         f"Thermax top at {self.loss_peak['T_thx_top']:.0f} C; head bearing {s_r / 1e6:.2f} MPa")
        lines += [
            "Losses [kW]       side   edges     top  bottom (col / Thermax)   total   %/day",
        ]
        for nm, d in (('peak (T_max)', self.loss_peak), ('cycle average', L)):
            lines.append(f"  {nm:14s} {d['Q_side'] / 1e3:6.0f} {d['Q_edge'] / 1e3:7.0f} {d['Q_top'] / 1e3:7.0f} "
                         f"{d['Q_bot'] / 1e3:7.0f} ({d['Q_bot_col'] / 1e3:4.0f} / {d['Q_bot_thx'] / 1e3:4.0f}) "
                         f"{d['Q_total'] / 1e3:8.0f} {d['Q_total'] * 86400 / E * 100:7.2f}")
        d, fl = self.design, self.floor_design
        lines += [
            f"Temperatures (peak, design-day air): shell {d['T_shell']:.0f} C, deck {d['T_deck']:.0f} C, "
            f"joint {d['T_joint']:.0f} C, floor avg {fl['T_floor_avg']:.0f} / max {fl['T_floor_max']:.0f} / "
            f"column spot {fl['T_floor_col']:.0f} C (design limit {floor_limit(self.cfg):.0f} C, Annex M "
            f"{self.cfg['floor']['T_limit_annexM']:.0f} C)",
            f"Floor air: {fl['Vdot']:.1f} m3/s, dT {fl['dT_air']:.1f} K, h_eff {fl['h_eff']:.1f} W/m2K, "
            f"fan {fl['P_fan'] / 1e3:.1f} kW; peak q_bot {d['q_bot']:.0f} W/m2, cycle {L['q_bot']:.0f} W/m2",
            f"Capex (containment + insulation + supports + foundation): ${lo / 1e6:.1f} / {mid / 1e6:.1f} / "
            f"{hi / 1e6:.1f} M  = ${mid / e_th:.2f}/kWh_th"
            + (f", ${mid / e_e:.2f}/kWh_e" if np.isfinite(e_e) else ''),
            "  " + ', '.join(f"{k} ${v[1] / 1e6:.1f}M" for k, v in self.cost['groups'].items())
            + f"; storage carbon block (pass-through) ${self.cost['storage_graphite'][1] / 1e6:.1f}M",
            f"Lost heat: ${self.economics['annual_cost'] / 1e6:.2f}M/yr "
            f"({self.economics['annual_MWh']:,.0f} MWh_e/yr at ${self.cfg['economics']['elec_price']:.0f}/MWh)",
        ]
        sc = self.stick_correction
        if sc:
            if sc['cell_losses_in_run']:
                lines.append(f"Roof + floor losses in the stick run: {sc['E_sink_kWh']:.0f} kWh_th per stick "
                             "over the discharge")
            lines.append(f"Stick correction (post-hoc, {sc['paths']}): {sc['E_loss_per_stick_kWh']:.0f} kWh_th lost "
                         f"per stick over the discharge -> E_stick_e {sc['E_stick_e_kWh']:.0f} -> "
                         f"{sc['E_stick_e_net_kWh']:.0f} kWh ({sc['penalty_frac'] * 100:.1f}%)")
        lines += [f"WARNING: {w}" for w in self.warnings]
        return '\n'.join(lines)


_AREA_RULE = {'w_max': 'w_max creep capacity', 'block': 'half a storage brick', 'pitch': 'columns.pitch'}


def column_record(tr):
    """JSON-ready record of a TankResult's support columns (the optimizer row's 'columns'; the run report's
    support-column section rebuilds the ColumnDesign from it with column_design_from)."""
    import dataclasses as _dc
    cd, c = tr.cols, tr.cfg
    col = {k: v for k, v in c['columns'].items() if v is None or isinstance(v, (int, float, str, bool))}
    cl = tr.cost['lines']
    return dict(
        design={k: v for k, v in _dc.asdict(cd).items() if k != 'warnings'}, cfg=col,
        p_bear=float(tr.geo.p_bear), A_hot=float(tr.geo.A_hot), L_bot=float(c['L_bot']),
        T_joint_C=float(tr.design['T_joint']),
        rgf_t=rgf_thickness(c), T_col_top_C=float(tr.design['T_col_top']), T_thx_top_C=float(tr.design['T_thx_top']),
        rgf_bearing_MPa=rgf_bearing(cd, c)[0] / 1e6,
        rgf_sigma_allow_MPa=(float(c['base_rgf']['sigma_allow']) / 1e6
                             if (c.get('base_rgf') or {}).get('sigma_allow') else None),
        Q_col_peak_kW=tr.loss_peak['Q_bot_col'] / 1e3, Q_thx_peak_kW=tr.loss_peak['Q_bot_thx'] / 1e3,
        Q_col_cycle_kW=tr.loss_cycle['Q_bot_col'] / 1e3, Q_thx_cycle_kW=tr.loss_cycle['Q_bot_thx'] / 1e3,
        Q_total_cycle_kW=tr.loss_cycle['Q_total'] / 1e3,
        T_floor_col_C=float(tr.floor_design['T_floor_col']), T_floor_max_C=float(tr.floor_design['T_floor_max']),
        column_graphite_t=float(tr.cost['weights']['column_graphite_t']),
        oxide_t=float(tr.cost['weights']['oxide_t']),
        costs={k: float(cl[k]['cost'][1]) for k in ('column graphite', 'oxide posts', 'bearing plates',
                                                     'column tie grid') if k in cl})


def column_profile(cd, col, T_hot=None):
    """Width and 1-D temperature against height for a column at its design point (T_hot None -> cd.T_design):
    oxide post, the graphite flare (fixed linear shape) and the graded graphite section (area from the creep
    allowable, at least cd.A_min). -> dict(Tg, wg, Ag, yg (graphite, from the joint up), To, wo, yo (oxide),
    Tj joint T, Q1 1-D heat [W]); heights from the floor plate, widths = width or diameter [m]."""
    T_hot = cd.T_design if T_hot is None else T_hot
    Q1, Tj = column_heat(cd, T_hot, cd.T_floor_design)
    Tn = cd.T_neck if cd.L_flare > 0 else Tj
    Tg = np.linspace(Tn, T_hot, 600)
    Ag = np.maximum(cd.F / sigma_allow(Tg, col), cd.A_min)
    kA = k_graphite(Tg) * Ag
    zg = np.concatenate([[0.0], np.cumsum(0.5 * (kA[1:] + kA[:-1]) * np.diff(Tg))]) / Q1
    if cd.L_flare > 0:
        s, A_s = flare_profile(cd.A_neck, cd.A_ox, col, n=60)       # up from the joint
        S_s = np.concatenate([[0.0], np.cumsum(0.5 * (1 / A_s[1:] + 1 / A_s[:-1]) * np.diff(s))])
        Tf = np.array([Tj] + [brentq(lambda x: psi_graphite(Tj, x) - Q1 * v, Tj, T_hot, xtol=1e-6)
                              for v in S_s[1:]])
        Tg, Ag = np.concatenate([Tf, Tg[1:]]), np.concatenate([A_s, Ag[1:]])
        zg = np.concatenate([s, cd.L_flare + zg[1:]])
    To = np.linspace(cd.T_floor_design, Tj, 100)
    zo = np.array([cd.A_ox * psi_oxide(cd.T_floor_design, x, cd.oxide) / Q1 for x in To])
    wd = np.vectorize(lambda a: section_width(float(a), col))
    return dict(Tg=Tg, wg=wd(Ag), Ag=Ag, yg=cd.L_ox + zg, To=To, wo=np.full_like(To, section_width(cd.A_ox, col)),
                yo=zo, Tj=Tj, Q1=Q1)


def column_profile_rgf(cd, col, t_rgf):
    """column_profile of the same column (designed at cd.T_design) under a base RGF sheet of thickness t_rgf:
    the 1-D heat through sheet + column at the design point (column_heat_rgf) and the temperatures it gives at
    the column's heights. -> column_profile's dict with Tg, To, Tj, Q1 replaced, plus T_top (column top) and
    T_block (= cd.T_design); without a sheet column_profile's own, T_top = T_block."""
    pr = column_profile(cd, col)
    if not t_rgf or t_rgf <= 0.0:
        return dict(pr, T_top=cd.T_design, T_block=cd.T_design)
    c = dict(columns=col, base_rgf=dict(thickness=float(t_rgf)))
    Q, Tj, Tc = column_heat_rgf(cd, cd.T_design, cd.T_floor_design, c)
    y, inv = pr['yg'], 1.0 / pr['Ag']
    seg = 0.5 * (inv[1:] + inv[:-1]) * np.diff(y)
    S = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])     # int_y^top dz/A
    Tg = np.interp(float(_cum_kg(Tc)) - Q * S, _KG_GRID_CUM, _KG_GRID)
    Tf = cd.T_floor_design
    To = np.array([Tf] + [brentq(lambda x: psi_oxide(Tf, x, cd.oxide) - Q * yo / cd.A_ox, Tf, Tc, xtol=1e-6)
                          for yo in pr['yo'][1:]])
    return dict(pr, Tg=Tg, To=To, Tj=Tj, Q1=Q, T_top=Tc, T_block=cd.T_design)


def column_design_from(rec):
    """ColumnDesign from a column_record (fields the record lacks keep their defaults)."""
    names = {f.name for f in fields(ColumnDesign)}
    return ColumnDesign(**{k: v for k, v in rec['design'].items() if k in names})


def _design_bottom(geo, c, T_max):
    """Columns (pitch from capacity / areal load, then the graded section) sized at T_max
    with the design-day floor: fixed point on the floor temperature. The governing
    section is at the hot face, so the pitch itself does not move with the floor."""
    Tf = c['T_air_design'] + 40.0
    for _ in range(30):
        cd = design_columns(geo.A_hot, geo.p_bear, T_max, Tf, c['L_bot'], c['columns'])
        b, fl, it = bottom_and_floor(cd, geo.A_hot, geo.D_tank, T_max, c['T_air_design'], c)
        if abs(it['T_floor'] - Tf) < 1e-3:
            break
        Tf = it['T_floor']
    return cd, b, fl, it


def _floor_T(fl):
    return max(fl['T_floor_max'], fl['T_floor_col'])


def size_floor_air(geo, c, T_max, rtol=0.005):
    """Floor air speed (floor.v_air_auto): the lowest v_air in [v_air_min, v_air_max] whose design-day floor
    (columns re-designed at each speed, _design_bottom) keeps max(floor max, column spot) <= floor_limit(c).
    Bisection on log(v) to rtol (0.5% in speed, ~1.5% in fan power), feasible side kept. Returns
    (c with floor.v_air set, _design_bottom output). If even v_air_max is too hot it is used and the
    floor warning / optimizer constraint flags the design; if v_air_min already meets the limit it is used.
    v_air_auto false -> c unchanged (fixed v_air)."""
    f = c['floor']

    def run(v):
        cv = dict(c, floor=dict(f, v_air=float(v)))
        out = _design_bottom(geo, cv, T_max)
        return cv, out, _floor_T(out[2])

    if not f.get('v_air_auto', False):
        return c, _design_bottom(geo, c, T_max)
    T_lim = floor_limit(c)
    lo, hi = float(f['v_air_min']), float(f['v_air_max'])
    best = run(hi)
    if best[2] > T_lim:
        return best[0], best[1]
    r_lo = run(lo)
    if r_lo[2] <= T_lim:
        return r_lo[0], r_lo[1]
    while hi / lo > 1.0 + rtol:
        mid = math.sqrt(lo * hi)
        r = run(mid)
        if r[2] <= T_lim:
            hi, best = mid, r
        else:
            lo = mid
    return best[0], best[1]


def _system(hz, c, T_max, hist=None, stick=None):
    """Shared core. hist = (t, T_side, T_top, T_bot) in C for the cycle average."""
    geo = tank_geometry(hz, c)
    warn = list(geo.warnings)
    c, (cd, b, fl, it) = size_floor_air(geo, c, T_max)        # c['floor']['v_air'] = the sized speed
    fl = dict(fl, v_air=c['floor']['v_air'])
    warn += cd.warnings
    design = losses(T_max, T_max, T_max, geo, hz, cd, c, T_air=c['T_air_design'])
    if not it['converged']:
        warn.append("floor / bottom-stack iteration did not converge")
    T_lim = floor_limit(c)        # design limit (fan-failure headroom), else API 650 Annex M
    if fl['T_floor_max'] > T_lim:
        warn.append(f"floor max {fl['T_floor_max']:.0f} C > {T_lim:.0f} C (floor design limit)")
    if fl['T_floor_col'] > T_lim:
        warn.append(f"column spot {fl['T_floor_col']:.0f} C > {T_lim:.0f} C (floor design limit; "
                    "known fix: concentrate fins under column lines; not modeled)")
    peak = losses(T_max, T_max, T_max, geo, hz, cd, c)
    s_rgf, s_rgf_ok = rgf_bearing(cd, c)
    if s_rgf_ok is False:
        warn.append(f"column heads bear {s_rgf / 1e6:.2f} MPa on the base RGF sheet > its allowable "
                    f"{c['base_rgf']['sigma_allow'] / 1e6:.2f} MPa (base_rgf.sigma_allow, PLACEHOLDER): the heads "
                    "need a bearing cap or a stronger sheet (not modeled)")

    def loss_fn(T_hot, T_top=None, T_bot=None):
        return losses(T_hot, T_hot if T_top is None else T_top, T_hot if T_bot is None else T_bot,
                      geo, hz, cd, c)['Q_total']

    # cycle average: time-average of every path over the history (losses are nonlinear in T)
    t, Ts, Tt, Tb = hist
    # evaluate on <= 60 points (smooth histories) then trapezoid in time
    idx = np.unique(np.linspace(0, len(t) - 1, min(len(t), 60)).astype(int))
    recs = [losses(Ts[i], Tt[i], Tb[i], geo, hz, cd, c) for i in idx]
    keys = ('Q_side', 'Q_edge', 'Q_top', 'Q_bot', 'Q_bot_col', 'Q_bot_thx', 'Q_total', 'q_bot')
    tt = t[idx]
    span = tt[-1] - tt[0]
    cyc = {k: (float(np.trapz([r[k] for r in recs], tt) / span) if span > 0 else recs[0][k]) for k in keys}
    E_loss_hist = float(np.trapz([r['Q_total'] for r in recs], tt))
    E_side_hist = float(np.trapz([r['Q_side'] + r['Q_edge'] for r in recs], tt))

    cost = costs(hz, geo, cd, fl, c)
    w = cost['weights']
    fd, fl_c = c['foundation'], c['floor']
    m_floor_m2 = (fd['rho_concrete'] * (c['costs']['mat_thickness'] + fd['slab_t'])        # mat + HT slab
                  + fd['rho_cellular_glass'] * fd['cellular_glass_t']
                  # floor plate beyond the tank bottom already in steel_t, + fins
                  + RHO_STEEL * (max(fl_c['plate_t'] - c['costs']['t_bottom'], 0.0)
                                 + fl_c['fin_h'] * fl_c['fin_t'] / fl_c['fin_pitch']))
    m_hung = fd['hung_kg_per_pair'] * 0.5 * (hz.N_ps + hz.N_h)
    W = (hz.m_graphite + hz.m_walls + m_hung + m_floor_m2 * geo.A_tank
         + 1e3 * (w['thermax_t'] + w['column_graphite_t'] + w['oxide_t'] + w['steel_t'] + w['deck_t']
                  + w.get('base_rgf_t', 0.0))) * G
    p_found = W / geo.A_tank
    if p_found > c['soil_allowable']:
        warn.append(f"foundation pressure {p_found / 1e3:.0f} kPa > soil allowable {c['soil_allowable'] / 1e3:.0f} kPa")
    eco = c['economics']
    MWh = cyc['Q_total'] * 8760 / 1e6
    econ = dict(annual_MWh=MWh, annual_cost=MWh * eco['elec_price'] / eco['heater_eff'])
    corr = {}
    if stick is not None:
        # roof + floor losses act on every cell; when they were in the stick run
        # (CellLossSink) only the perimeter paths (side + edges) are corrected here
        inc = stick.cell_losses_in_run
        e_loss = (E_side_hist if inc else E_loss_hist) / hz.N_ps   # J_th per stick, post-hoc part
        pen = e_loss * stick.eta_block
        corr = dict(E_loss_per_stick_kWh=e_loss / 3.6e6, E_stick_e_kWh=stick.E_stick_e / 3.6e6,
                    E_stick_e_net_kWh=(stick.E_stick_e - pen) / 3.6e6, penalty_frac=pen / stick.E_stick_e,
                    P_stick_net=(stick.E_stick_e - pen) / stick.t_discharge,
                    cell_losses_in_run=inc, E_sink_kWh=stick.E_sink / 3.6e6,
                    paths='side + edges' if inc else 'all paths',
                    note='electricity lost ~ eta_block x heat lost')
    T_all = np.concatenate([np.atleast_1d(x) for x in hist[1:]])
    sink_args = (hz, geo, cd, c, float(T_all.min()), max(float(T_all.max()), T_max))
    return TankResult(hz=hz, geo=geo, cols=cd, design=design, floor_design=fl, loss_peak=peak, loss_cycle=cyc,
                      cost=cost, loss_fn=loss_fn, foundation_pressure=p_found, economics=econ,
                      stick_correction=corr, warnings=warn, cfg=c, _sink_args=sink_args)


def tank_system(stick, cfg_tank=None):
    """Full system from per-stick inputs (StickInputs). The heater cavity comes from the
    heater block (pi (r_h x area_ratio)^2, r_h from thermal.heater.element, via stick_from_run)."""
    c = merge_defaults(cfg_tank)
    A_h = stick.A_hcav_default
    if A_h is None:
        raise ValueError("heater cavity area unknown: set heater.area_ratio (cavity / element diameter)")
    hz = size_hot_zone(stick, c['P_rated'], c['duration_hr'], A_h, layout=c.get('layout', 'checkerboard'))
    hist = (stick.t, stick.T_avg, stick.T_top, stick.T_bot)
    res = _system(hz, c, stick.T_max, hist, stick)
    res.warnings.insert(0, "cycle-average losses are the mean over the discharge only (no charge/hold cycle defined)")
    if abs(hz.energy_mismatch) > 0.01:
        res.warnings.insert(0, f"energy mismatch {hz.energy_mismatch * 100:+.1f}%: N_ps x E_stick_e vs "
                               "P_rated x duration (not resized)")
    return res


def tank_system_reference(cfg_tank=None, D_hot=35.4, H_block=10.0, m_graphite=10.49e6, E_th=3.0e9 * 3600,
                          T_min=1900.0, T_max=2400.0, N_ps=0, L_ps=3.0):
    """Hot zone given directly (brief §7.2 v3 design point). Cycle average = linear
    T sweep T_max -> T_min (flagged: no history)."""
    c = merge_defaults(cfg_tank)
    hz = HotZone(N_ps=N_ps, N_h=N_ps, D_hot=D_hot, H_block=H_block, m_graphite=m_graphite, E_th=E_th,
                 fill=m_graphite / 1450.0 / (math.pi * D_hot ** 2 / 4 * H_block), L_ps=L_ps)
    T = np.linspace(T_max, T_min, 41)
    res = _system(hz, c, T_max, (np.linspace(0, 1, 41), T, T, T))
    res.warnings.insert(0, "reference mode: cycle average = uniform sweep T_max -> T_min")
    return res


class CellLossSink:
    """Roof and floor insulation losses as a per-node sink for run_simulation /
    run_heating_simulation (Q_sink_fn). Every cell loses heat straight up through the
    roof and down through the bottom stack, so the plant's per-area fluxes q_top(T),
    q_bot(T) act on the top / bottom block rings of every stick and heater cell.

    Tabulated vs a uniform hot-face temperature (annual-mean air). The loss through a
    node's top (bottom) face is q(T_node) x ring area x f_open, with f_open = 1 / fill
    (hot-zone plan area / graphite plan area): the cavities' share of the roof and
    floor is drawn from the graphite around them (cavity ceilings and floors re-radiate
    to the block). The same f_open serves any block model of the layout (stick block,
    heater block). Side wall and edge losses only reach perimeter cells: post hoc."""

    def __init__(self, T_C, q_top, q_bot, f_open, info=None):
        self.T_C, self.q_top, self.q_bot = np.asarray(T_C), np.asarray(q_top), np.asarray(q_bot)
        self.f_open = float(f_open)
        self.info = info or {}

    @classmethod
    def from_system(cls, hz, geo, cd, c, T_lo, T_hi, n=40):
        T = np.linspace(T_lo - 150.0, T_hi + 100.0, n)
        qt = np.array([roof(x, geo, c)[0] for x in T]) / geo.A_hot
        qb = np.array([bottom_and_floor(cd, geo.A_hot, geo.D_tank, x, c['T_amb'], c)[0]['Q_bot']
                       for x in T]) / geo.A_hot
        return cls(T, qt, qb, 1.0 / hz.fill, info=dict(D_hot=hz.D_hot, N_ps=hz.N_ps, pitch=cd.pitch))

    def q(self, T_C):
        """(q_top, q_bot) [W/m2 of hot-zone plan area] at a uniform hot face T [C]."""
        return np.interp(T_C, self.T_C, self.q_top), np.interp(T_C, self.T_C, self.q_bot)

    def for_storage(self, storage):
        """f(T_dist [K]) -> (nA, nR) sink [W] for this block model."""
        b = storage.block
        nR = storage.num_rad_segments
        r = b.rad_in + np.arange(nR + 1) * (b.rad_out - b.rad_in) / nR
        a = np.pi * np.diff(r ** 2) * self.f_open
        nA = storage.num_ax_segments

        def fn(T_dist):
            T = np.asarray(T_dist, float) - C2K
            Q = np.zeros((nA, nR))
            Q[-1] += np.interp(T[-1], self.T_C, self.q_top) * a     # top ring (index -1) -> roof
            Q[0] += np.interp(T[0], self.T_C, self.q_bot) * a       # bottom ring -> bottom stack
            return Q
        return fn


def cell_loss_sink(m, cfg_tank=None, eta_e=0.45):
    """CellLossSink for a built model BEFORE its run, from a provisional plant: N_ps from
    the required energy with E_stick_e ~ eta_e x stored heat. The per-area fluxes hardly
    depend on plant size (floor-air heating moves q_bot ~1%); tank_system gives the
    final plant's sink (TankResult.cell_sink) for comparison."""
    c = merge_defaults(cfg_tank)
    g = _stick_geometry(m)
    if g['A_h'] is None:
        raise ValueError("heater cavity area unknown: set heater.area_ratio (cavity / element diameter)")
    E_req = c['P_rated'] * c['duration_hr'] * 3600.0
    N = int(math.ceil(E_req / (eta_e * g['E_th'])))
    st = StickInputs(P_stick=c['P_rated'] / N, E_stick_e=eta_e * g['E_th'], E_stick_th=g['E_th'], V_block=g['V'],
                     r_out=g['r_out'], r_in=g['r_in'], H_block=g['H'], L_ps=g['L'], T_min=g['T_lo'] - C2K,
                     T_max=g['T_hi'] - C2K, rho_g=g['rho'], t_discharge=c['duration_hr'] * 3600.0)
    hz = size_hot_zone(st, c['P_rated'], c['duration_hr'], g['A_h'], layout=c.get('layout', 'checkerboard'))
    geo = tank_geometry(hz, c)
    c, (cd, *_) = size_floor_air(geo, c, st.T_max)
    sink = CellLossSink.from_system(hz, geo, cd, c, st.T_min, st.T_max)
    sink.info['provisional'] = True
    return sink


# --------------------------------------------------------------------------
# f_3D calibration (v3 FEA point)
# --------------------------------------------------------------------------
def calibrate_f3d(cfg_tank=None, Q_target=774e3, A_hot=982.0, pitch=1.70, L_bot=2.0, T_hot=2400.0,
                  T1=1100.0, T_floor=85.0, m_graphite=10.49e6, t_top=1.03, L_graphite=None):
    """f_3D that makes 1-D columns + Thermax hit the FEA bottom heat (v3: 774 kW over
    982 m2, pitch 1.70 m, L_bot 2.0 m, 2400 C hot face, T1 ~1100 C, floor pinned 85 C).
    L_graphite: v3 graphite segment length if known (joint T becomes an output).
    Valid only near the v3 column geometry. -> dict."""
    c = merge_defaults(cfg_tank)
    # FEA pitch, not computed; the v3 column itself: rectangular, 135 mm foot, no brick limit or buckling floor
    c['columns'] = dict(c['columns'], pitch=pitch, T1=T1, L_graphite=L_graphite, w_min=0.135,
                        round_below_thickness=False, block_length=None, block_width=None, buckling_sf=1e-9)
    c['L_bot'] = L_bot
    c['base_rgf'] = dict(c['base_rgf'], thickness=0.0)     # the v3 FEA had no base RGF sheet
    p_bear = G * (m_graphite / A_hot + c['thermax']['rho'] * t_top)
    cd = design_columns(A_hot, p_bear, T_hot, T_floor, L_bot, c['columns'])

    def Q(f):
        cc = dict(c, columns=dict(c['columns'], f_3D=f))
        return bottom_heat(cd, A_hot, T_hot, T_floor, cc)
    f = brentq(lambda f: Q(f)['Q_bot'] - Q_target, 0.1, 20.0, xtol=1e-6)
    b1, bf = Q(1.0), Q(f)
    return dict(f_3D=f, Q_1D=b1['Q_bot'], Q_col_1D=b1['Q_col_total'], Q_thx=b1['Q_thx'],
                Q_col_cal=bf['Q_col_total'], T_joint=bf['T_joint'], p_bear=p_bear, N_col=cd.N_col,
                A_top=cd.A_top, A_joint=cd.A_joint, L_g=cd.L_g, L_ox=cd.L_ox)
