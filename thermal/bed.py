"""Packed-bed (particulate) storage medium: petcoke spheres in argon (Nate, 2026-12-08).

Materials (properties.storage_material):
  petcoke_25mm   single-size 25 mm spheres, poured random packing, solid fraction 0.62
  petcoke_mix    25 mm + 2 mm spheres: the 25 mm skeleton (0.62) with the 2 mm spheres filling its voids at
                 a loose 0.474 solid fraction (size ratio 12.5, poured), 0.80 overall; by solid volume 77.5 %
                 coarse, 22.5 % fine. Vibrated binary packings reach ~0.86 (McGeary 1961); 0.80 is poured.
The particles have the baseline block's density, specific heat and conductivity (properties.storage_rho / cp /
tcx: Nate's assumption), and the graphite gray emissivity (properties.gr_emis_IG210).

Effective (bulk) conductivity: the VDI Heat Atlas model for packed beds (section D6.3; Zehner, Bauer and
Schluender's unit cell with radiation across the voids after Breitbach and Barthels, contact flattening and the
Smoluchowski gas-gap correction):

  k_bed / k_f = (1 - sqrt(1-psi)) psi [1 / (psi - 1 + 1/k_G) + k_rad]
                + sqrt(1-psi) [phi k_p + (1 - phi) k_c]
  k_c = 2/N { B (k_p + k_rad - 1) / (N^2 k_G k_p) ln[(k_p + k_rad) / (B (k_G + (1 - k_G)(k_p + k_rad)))]
              + (B+1)/(2B) [k_rad/k_G - B (1 + (1-k_G)/k_G k_rad)] - (B-1)/(N k_G) }
  N = (1/k_G)(1 + (k_rad - B k_G)/k_p) - B (1/k_G - 1)(1 + k_rad/k_p)
  B = C_f ((1-psi)/psi)^(10/9),  C_f = 1.25 (spheres)
  k_rad = 4 sigma T^3 d / (2/eps - 1) / k_f,   k_p = k_particle / k_f,   k_G = 1 / (1 + l/d)
  l = 2 (2-gamma)/gamma sqrt(2 pi R T / M) k_f / (p (2 c_p - R/M))   (modified mean free path)

  psi porosity, d particle diameter, k_f the gas (argon, 1 atm), phi contact flattening coefficient.
  Radiation across the voids grows with the void size (~ d) and T^3, so the 25 mm bed conducts far better than
  a fine one at the block's temperatures; at room temperature both are a few times the gas.
  The mix: the 25 mm skeleton is the bed, its voids filled with the fine bed instead of gas (the fine bed's own
  k as the "fluid" k, no radiation or gas-gap terms at the coarse scale).

Cavity walls: each stick and heater cavity is lined with an isostatic-graphite plate box that holds the bed back.
  Bed pressure on a wall (Janssen silo theory, the standard silo-design basis, e.g. EN 1991-4): the wall
  friction carries part of the bed weight, so the horizontal pressure levels off with depth,
      p_h(z) = rho_b g R_h / mu (1 - exp(-K mu z / R_h))
  R_h = bed plan area / cavity-wall perimeter (hydraulic radius), mu wall friction coefficient, K lateral
  pressure ratio. The wall friction loads the plates in vertical compression: per m of wall at the bottom
      F = R_h (rho_b g H - p_h(H) / K).
  Wall thickness: a square box under external pressure, corner bending moment p a^2 / 12 (a = the cavity side)
  -> bending stress p a^2 / (2 t^2), plus the compression F / t, held to the creep allowable of the support
  columns at the block T_max (tank.sigma_allow):  sigma_a t^2 - F t - p a^2 / 2 = 0, t >= t_min (1/4 in).
  Thermal model: the plate is a series resistance t / k_graphite and its heat capacity sits on the wall ring;
  between plate and bed a stagnant-bed wall coefficient alpha_w = (1.3 + 5 d / D) k_bed / d (Martin and
  Nilles 1993, as in the VDI Heat Atlas) with D = the cavity's equivalent diameter.
"""
import math

import numpy as np

SIGMA = 5.670374e-8
G = 9.81
R_GAS = 8.314
INCH = 0.0254

# argon, ~1 atm: k [W/mK] ~ 0.0177 (T/300)^0.71 (0.0177 at 300 K, ~0.042 at 1000 K, ~0.068 at 2000 K)
ARGON = dict(M=39.948e-3, cp=520.3, p=101325.0, k300=0.0177, n=0.71, gamma=0.8)


def k_argon(T):
    """Argon conductivity [W/mK] at ~1 atm, T [K]."""
    return ARGON['k300'] * (np.asarray(T, float) / 300.0) ** ARGON['n']


# Bed parameters. fill = solid volume fraction of the bed; psi = 1 - fill.
BED_DEFAULTS = dict(
    phi=0.0077,          # contact flattening coefficient (typical value without contact data)
    C_f=1.25,            # shape factor, spheres
    T_grid=(250.0, 3300.0, 10.0),   # K: conductivity tabulated on this grid, linear interpolation
)
MATERIALS = {
    'petcoke_25mm': dict(kind='mono', d=0.025, fill=0.62, d_wall=0.025,
                         label='petcoke bed, 25 mm spheres'),
    'petcoke_mix': dict(kind='binary', d=0.025, d_fine=0.002, fill_coarse=0.62, fill=0.80, d_wall=0.002,
                        label='petcoke bed, 25 + 2 mm spheres'),
}
PRICE_PER_KG = 0.25     # $/kg petcoke (Nate 2026-12-08; every cost scenario); optimizer costs.petcoke_per_kg
# cavity walls (iso graphite plate) and the bed-wall friction (Janssen)
WALL_DEFAULTS = dict(
    rho=1850.0,          # kg/m3 iso-molded graphite (as the support columns and heaters)
    t_min=0.25 * INCH,   # m  thinnest plate (Nate's 1/4 in)
    mu=0.3,              # bed-wall friction coefficient
    K=0.4,               # lateral / vertical pressure ratio
)


def zbs_k(T, d, psi, k_p, eps, k_f, phi=BED_DEFAULTS['phi'], C_f=BED_DEFAULTS['C_f'], radiation=True,
          smoluchowski=True, gas=ARGON):
    """Effective conductivity [W/mK] of a packed bed of spheres (VDI Heat Atlas D6.3, module docstring).
    T [K] (array), d [m], psi porosity, k_p particle k [W/mK] (scalar or array like T), eps particle emissivity
    (scalar or array), k_f the void-filling medium's k [W/mK] (array like T). radiation / smoluchowski False:
    no radiation across the voids / no gas-gap correction (voids filled with a fine bed)."""
    T = np.asarray(T, float)
    k_f = np.asarray(k_f, float) * np.ones_like(T)
    kp = np.asarray(k_p, float) / k_f
    if radiation:
        kr = 4 * SIGMA * T ** 3 * d / (2.0 / np.asarray(eps, float) - 1.0) / k_f
    else:
        kr = np.zeros_like(T)
    if smoluchowski:
        l = (2 * (2 - gas['gamma']) / gas['gamma'] * np.sqrt(2 * math.pi * R_GAS * T / gas['M']) * k_f
             / (gas['p'] * (2 * gas['cp'] - R_GAS / gas['M'])))
        kG = 1.0 / (1.0 + l / d)
    else:
        kG = np.ones_like(T)
    B = C_f * ((1 - psi) / psi) ** (10.0 / 9.0)
    N = (1.0 / kG) * (1 + (kr - B * kG) / kp) - B * (1.0 / kG - 1) * (1 + kr / kp)
    kc = (2.0 / N) * (B * (kp + kr - 1) / (N ** 2 * kG * kp)
                      * np.log((kp + kr) / (B * (kG + (1 - kG) * (kp + kr))))
                      + (B + 1) / (2 * B) * (kr / kG - B * (1 + (1 - kG) / kG * kr))
                      - (B - 1) / (N * kG))
    s = math.sqrt(1 - psi)
    ke = (1 - s) * psi * (1.0 / (psi - 1 + 1.0 / kG) + kr) + s * (phi * kp + (1 - phi) * kc)
    return ke * k_f


def bed_k(name, T, k_p_fn=None, eps_fn=None):
    """Effective conductivity [W/mK] of bed material `name` (MATERIALS) at T [K]: particle k k_p_fn(T)
    (default properties.storage_tcx), emissivity eps_fn(T) (default properties.gr_emis_IG210)."""
    from . import properties as P
    m = MATERIALS[name]
    T = np.asarray(T, float)
    k_p = np.asarray(P._vprop_any(k_p_fn or P.storage_tcx, T), float)
    eps = np.asarray((eps_fn or P.gr_emis_IG210)(T), float)
    kg = k_argon(T)
    if m['kind'] == 'mono':
        return zbs_k(T, m['d'], 1 - m['fill'], k_p, eps, kg)
    # binary: the fine bed in the coarse skeleton's voids, then the skeleton with that "fluid"
    psi_c = 1 - m['fill_coarse']
    fill_f = (m['fill'] - m['fill_coarse']) / psi_c          # fine solid fraction within the coarse voids
    k_fine = zbs_k(T, m['d_fine'], 1 - fill_f, k_p, eps, kg)
    return zbs_k(T, m['d'], psi_c, k_p, eps, k_fine, radiation=False, smoluchowski=False)


_K_TABLES = {}


def bed_k_table(name):
    """(T grid [K], k [W/mK]) of bed material `name`, computed once per particle conductivity (a storage_k
    override, properties.apply_overrides, gives its own table)."""
    from . import properties as P
    key = (name, float(P.storage_tcx(1500.0)))
    if key not in _K_TABLES:
        lo, hi, step = BED_DEFAULTS['T_grid']
        Tg = np.arange(lo, hi + step / 2, step)
        _K_TABLES[key] = (Tg, bed_k(name, Tg))
    return _K_TABLES[key]


def bed_k_fn(name):
    """k(T) [W/mK] of bed material `name`: linear interpolation on its table (clamped at the ends)."""
    Tg, kg = bed_k_table(name)

    def k(T):
        return np.interp(np.asarray(T, float), Tg, kg)[()]
    k.__name__ = f'k_{name}'
    return k


def wall_coefficient(name, T, D):
    """Stagnant-bed wall heat transfer coefficient [W/m2K] between a cavity wall and bed `name`: alpha_w =
    (1.3 + 5 d / D) k_bed / d (Martin and Nilles 1993); d = the size that touches the wall (the 25 mm spheres;
    in the mix the 2 mm spheres fill the gaps at the wall), D the cavity's equivalent diameter [m]."""
    m = MATERIALS[name]
    d = m['d_wall']
    return (1.3 + 5 * d / max(float(D), 1e-9)) * bed_k_fn(name)(T) / d


def janssen_pressure(rho_b, H, R_h, mu=WALL_DEFAULTS['mu'], K=WALL_DEFAULTS['K']):
    """Horizontal bed pressure [Pa] on the walls at the bottom of a bed H [m] deep, bulk density rho_b
    [kg/m3], hydraulic radius R_h [m] (bed plan area / wall perimeter) -> (p_h, F) with F [N/m] the
    vertical friction load per m of wall at the bottom."""
    p = rho_b * G * R_h / mu * (1 - math.exp(-K * mu * H / R_h))
    F = R_h * (rho_b * G * H - p / K)
    return p, max(F, 0.0)


def wall_thickness(a, p, F, sigma_a, t_min=WALL_DEFAULTS['t_min']):
    """Plate thickness [m] of a square cavity box of side a [m] under external pressure p [Pa] and vertical
    friction load F [N/m]: corner bending p a^2 / (2 t^2) + F / t = sigma_a [Pa]; at least t_min.
    -> (t, stress at t_min [Pa])."""
    t = (F + math.sqrt(F ** 2 + 2 * sigma_a * p * a ** 2)) / (2 * sigma_a)
    s_min = p * a ** 2 / (2 * t_min ** 2) + F / t_min
    return max(t, t_min), s_min


def hydraulic_radius(r_in, r_out, S_h=0.0, n_h=0.0, t_s=0.0, t_h=0.0):
    """Bed plan area / cavity-wall perimeter [m] per stick cell: the stick annulus pi (r_out^2 - r_in^2)
    (the 1-D model's bed) over the stick cavity's outer perimeter 4 (S + 2 t_s) plus n_h heater cavities'
    4 (S_h + 2 t_h) (n_h: heaters per stick of the layout; 0 = stick walls only, a conservative pressure)."""
    S = math.pi * r_in / 2.0
    P = 4 * (S + 2 * t_s) + (4 * n_h * (S_h + 2 * t_h) if S_h else 0.0)
    return math.pi * (r_out ** 2 - r_in ** 2) / P


def wall_design(rho_b, H, T_max_C, S, S_h, r_in, r_out, n_h, col, wall=None):
    """Cavity-wall plates of a design: Janssen pressure at the bed bottom, then the stick and heater plate
    thicknesses for their cavity sides S, S_h [m] (creep allowable of the columns `col` at T_max_C). Iterates
    once on the plates' own perimeter. -> dict(p, F, R_h, sigma_a, t_s, t_h, stress_min_s, stress_min_h)."""
    from .tank import sigma_allow
    w = dict(WALL_DEFAULTS, **(wall or {}))
    sig = float(sigma_allow(T_max_C, col))
    t_s = t_h = w['t_min']
    for _ in range(2):
        R_h = hydraulic_radius(r_in, r_out, S_h, n_h, t_s, t_h)
        p, F = janssen_pressure(rho_b, H, R_h, w['mu'], w['K'])
        t_s, s_s = wall_thickness(S, p, F, sig, w['t_min'])
        t_h, s_h = wall_thickness(S_h, p, F, sig, w['t_min']) if S_h else (0.0, 0.0)
    return dict(p=p, F=F, R_h=R_h, sigma_a=sig, t_s=t_s, t_h=t_h, stress_min_s=s_s, stress_min_h=s_h,
                rho=w['rho'], t_min=w['t_min'], mu=w['mu'], K=w['K'])


def wall_thermal(name, t, r_in, rho=WALL_DEFAULTS['rho']):
    """Thermal model of a cavity wall plate t [m] thick in front of bed `name` around a cavity of equivalent
    radius r_in [m] (StorageModule.wall): per m2 of wall, series resistance R(T) = t / k_graphite(T) + 1 /
    alpha_w(T) [m2K/W] and heat capacity C(T) = rho t cp(T) [J/m2K]."""
    from .properties import gr_tcx, storage_cp
    from types import SimpleNamespace

    def R(T):
        T = np.asarray(T, float)
        return t / np.asarray(gr_tcx(T), float) + 1.0 / wall_coefficient(name, T, 2 * r_in)

    def C(T):
        return rho * t * np.asarray(storage_cp(T), float) * np.ones_like(np.asarray(T, float))
    return SimpleNamespace(t=t, rho=rho, R=R, C=C)
