"""
Carbon deposit optics on the powerstick: thin-film fits for the cells and the gold surfaces (Nate, 2026-12-30, from
docs/carbon_deposit_optical_model.md). Replaces the linear blockage model (cells dead at d_dead = 10 nm, bare /
inactive emissivity rising linearly to emis_end), which stays available as deposition.model 'linear'.

Deposit thickness d [nm]: a uniform film of density 2.0 g/cm3 holding the same carbon mass (1 nm = 200 ng/cm2).
The deposition rate model (deposition.py) counts carbon at the graphite molar density (155,000 mol/m3 = 1.86 g/cm3),
so its thickness converts with film_nm().

Active cells (transfer-matrix fits, angle- and polarization-averaged, blackbody-weighted at the emitter temperature):
    dA_below(d) = A_s (1 - exp(-d / d_s))     rise in the below-gap absorptance (= drop in R_sub)
    f_dep(d)    = A_i (1 - exp(-d / d_i))     share of the absorbed above-gap light taken by the deposit
    below-gap absorptance a_below = min(1, (1 - R_sub) + dA_below);  above-gap absorptance unchanged;
    P_el = eta_inband Q_above (1 - f_dep);  everything the deposit absorbs is cell heat (to the stick cooling water)
Constants by emitter temperature (linear, clamped to 1600-2400 C) and cell front (anti-reflection coated or
uncoated), for a 1.3 um bin edge; A_s and A_i scale with the bin edge (GAP_MULT, linear in lam_g, clamped).
Series tandems: the current follows the junction that loses most, f_dep x tandem_factor (1.1).

Gold surfaces (inactive cell area, bare stick area = the gas directors when the curtain is on), every band:
    d_eps_gold(d) = a d + b d^2      (fit valid 0-30 nm; d clamped there), added to the input-file emissivity

Uniform film: below ~0.3 nm the deposit is scattered clusters that absorb up to ~2x less per unit mass, so the
fits may overstate the loss slightly at the thinnest deposits. Not covered: uneven deposits.
"""
import numpy as np

from .deposition import gr_rho_molar

FILM_RHO = 2000.0                                   # kg/m3, the fits' film density
MODEL_RHO_C = gr_rho_molar(None) * 12.011e-3        # kg/m3, carbon density the rate model counts thickness at

_T = (1600.0, 2000.0, 2400.0)                       # C emitter temperature nodes
# A_s, d_s [nm], A_i, d_i [nm] at 1600 / 2000 / 2400 C
CELL_FITS = {
    'coated': dict(A_s=(0.549, 0.563, 0.573), d_s=(29.0, 27.4, 26.4),
                   A_i=(0.774, 0.764, 0.755), d_i=(35.3, 34.5, 34.1)),
    'uncoated': dict(A_s=(0.398, 0.405, 0.410), d_s=(32.3, 31.5, 31.0),
                     A_i=(0.750, 0.757, 0.765), d_i=(73.1, 72.8, 72.6)),
}
# multipliers on A_s / A_i by bin edge lam_g [um]
GAP_MULT = dict(lam=(1.0, 1.3, 1.6), A_s=(1.18, 1.00, 0.85), A_i=(1.09, 1.00, 0.86))
# clean evaporated gold emissivity (reference only: the model keeps the input-file value) and the d_eps fit
GOLD_FIT = dict(eps_clean=(0.0138, 0.0158, 0.0207), a=(0.00128, 0.00186, 0.00255), b=(2.94e-5, 4.14e-5, 5.23e-5))
GOLD_D_MAX = 30.0                                   # nm, end of the gold fit


def film_nm(dep_C_nm, dep_metal_nm=0.0):
    """Deposit thickness of the fits [nm, 2.0 g/cm3 film] from the rate model's carbon (graphite density) and metal
    thicknesses; the metal (TaC / W liners) is passed through unconverted."""
    return float(dep_C_nm) * MODEL_RHO_C / FILM_RHO + float(dep_metal_nm)


def front_key(front):
    f = str(front or 'coated').lower()
    if f in ('coated', 'arc', 'ar'):
        return 'coated'
    if f in ('uncoated', 'bare', 'none'):
        return 'uncoated'
    raise ValueError(f"deposition.cell_front must be 'coated' or 'uncoated', not {front!r}")


def cell_params(T_C, front='coated', lam_g_um=1.3):
    """Cell fit constants at emitter temperature T_C [C] and bin edge lam_g_um -> dict(A_s, d_s, A_i, d_i)."""
    c = CELL_FITS[front_key(front)]
    p = {k: float(np.interp(T_C, _T, v)) for k, v in c.items()}
    p['A_s'] *= float(np.interp(lam_g_um, GAP_MULT['lam'], GAP_MULT['A_s']))
    p['A_i'] *= float(np.interp(lam_g_um, GAP_MULT['lam'], GAP_MULT['A_i']))
    return p


def dA_below(d, p):
    """Rise in the cells' below-gap absorptance at deposit d [nm] (p = cell_params)."""
    return p['A_s'] * -np.expm1(-np.maximum(d, 0.0) / p['d_s'])


def f_dep(d, p):
    """Share of the absorbed above-gap light the deposit takes at d [nm] (p = cell_params)."""
    return p['A_i'] * -np.expm1(-np.maximum(d, 0.0) / p['d_i'])


def d_eps_gold(d, T_C):
    """Rise in gold's hemispherical emissivity at deposit d [nm] (clamped to the 0-30 nm fit), emitter T_C [C]."""
    a = float(np.interp(T_C, _T, GOLD_FIT['a']))
    b = float(np.interp(T_C, _T, GOLD_FIT['b']))
    x = np.clip(d, 0.0, GOLD_D_MAX)
    return a * x + b * x * x


def degrade_table(table, d_cell, d_bare, T_C, front='coated', tandem_factor=1.0):
    """Stick emissivity table with deposit d_cell [nm] on the cell-covered area and d_bare [nm] on the bare area
    (optical thicknesses: any optical_factor already applied). table rows ((wl_lo, wl_hi), a_active, eps_bare,
    eps_inactive); the first band is above the gap (its upper edge = lam_g), the rest below it.
    -> (table, eff_factor, below_ratio, info): eff_factor = 1 - tandem_factor f_dep (on P_el); below_ratio = clean /
    deposited below-gap absorptance (one value for every below-gap band: a fit / flat efficiency is per clean
    absorbed heat, cells.electric_power); info = the numbers used (reports)."""
    lam_g = float(table[0][0][1])
    p = cell_params(T_C, front, lam_g)
    dA = float(dA_below(d_cell, p))
    fd = float(f_dep(d_cell, p)) * float(tandem_factor)
    de_i, de_b = float(d_eps_gold(d_cell, T_C)), float(d_eps_gold(d_bare, T_C))
    out, ratios = [], set()
    for k, (rng, a, e_b, e_i) in enumerate(table):
        a_new = a if k == 0 else min(1.0, a + dA)
        if k > 0:
            ratios.add(round(a / a_new, 12) if a_new > 0 else 1.0)
        out.append((tuple(rng), float(a_new), min(1.0, e_b + de_b), min(1.0, e_i + de_i)))
    if len(ratios) > 1:
        raise NotImplementedError("deposit optics: the below-gap bands have different clean absorptances; the fit / "
                                  "flat cell efficiency needs one clean / deposited ratio")
    ratio = ratios.pop() if ratios else 1.0
    info = dict(d_cell_nm=float(d_cell), d_bare_nm=float(d_bare), T_emitter_C=float(T_C), lam_g_um=lam_g,
                front=front_key(front), dA_below=dA, f_dep=fd, tandem_factor=float(tandem_factor),
                d_eps_inactive=de_i, d_eps_bare=de_b, **{k: v for k, v in p.items()})
    return out, 1.0 - fd, ratio, info
