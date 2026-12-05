"""
TPV cell cases: the cell efficiency model, the cell bin edge and absorptances, and the stick optics they use.

Cases (YAML powerstick.cell_case / optimizer cells.case; a flat powerstick.cell_efficiency wins over the case)
  None / 'fit'  quadratic fit in the emitter temperature with the flux derate (properties.panel_efficiency), on
                the YAML emissivity table; efficiency x ALL power absorbed by the active cells (basis 'total').
  flat          powerstick.cell_efficiency = a number: that efficiency, basis 'total' (no T / flux dependence).
  '2J_opt', '3J_opt'
                bandgap-optimized monolithic series-connected 2- / 3-junction cells (offline detailed-balance
                model, Dec 2026; docs/tpv_opt_cell_cases_spec.md). The bandgaps are chosen for the DESIGN emitter
                temperature T_design (fixed per design: a real cell's bandgap is fixed), so the bottom bandgap,
                and with it the above / below-gap bin edge, depend on T_design only. Bin absorptances are fixed
                (0.95 above the gap, 0.02 below). The efficiency is per power absorbed ABOVE the bandgap
                (basis 'above_gap'): P_el = eta_inband(T_emitter, T_design) x Q_above; all below-gap absorption
                is heat; eta_total = P_el / (Q_above + Q_below) comes out of the stick optics.
                T_design = the liner (shield) inner-face temperature at which the clean cells absorb the
                design's target flux (storage.avg_flux, held by the shades), found self-consistently with the
                bin edge it implies (design_temperature); YAML powerstick.cell_design_T [K] overrides it.

Cell basis of the _opt cases ("moderate"): sub-bandgap reflectance 98 %, above-gap absorptance 0.95, IQE 0.98;
Voc 70 mV above the radiative limit per junction (record cells ~85 mV); series resistance 15 mOhm cm2, series
connected; bandgaps for maximum efficiency per total absorbed heat at T_design; cells at a 25 C sink +
0.5 K cm2/W (26-37 C), so no separate cell-temperature / flux correction is applied to them. Efficiency
definition eta_total = P_el / (P_incident - P_reflected) (LaPotin et al., Nature 2022; Roy-Layinde et al., Joule
2024). The efficiency rises with temperature through a Carnot-like voltage factor Voc / sum Eg ~ 1 - T_cell /
T_emitter. Dominant uncertainty: sub-bandgap reflectance (99 % -> 98 % costs ~3-4 points). Off-design behavior is
fitted only within +-300 C of T_design. The bandgap fit is from the 1.5:1 emitter / cell area-ratio design and
is used for every area ratio (< 0.005 eV spread from 1:1 to a large cavity).
"""
import warnings
from dataclasses import dataclass

import numpy as np

from .properties import cell_efficiency

C2K = 273.15
HC_EV_UM = 1.239841984                 # h c [eV um]
T_DESIGN_RANGE_C = (1000.0, 2600.0)    # validity of the _opt fits
OFF_DESIGN_MAX_C = 300.0               # |T_emitter - T_design| fitted
_H, _C, _KB = 6.62607015e-34, 2.99792458e8, 1.380649e-23


@dataclass(frozen=True)
class OptCase:
    """A bandgap-optimized cell case (coefficients: docs/tpv_opt_cell_cases_spec.md, final; do not refit)."""
    name: str
    g: tuple                 # Eg_bottom [eV] = g0 + g1 t + g2 t^2,  t = T_design [K] / 1000
    c: tuple                 # eta_inband_opt [%] = c0 + c1 u + c2 u^2,  u = 1000 / T_emitter [K]
    d: tuple                 # off-design d1..d6 (see d_eta_pct)
    abs_above: float = 0.95  # cell absorptance above the gap (0.05 reflected to the emitter)
    abs_below: float = 0.02  # below the gap (98 % sub-bandgap reflectance)
    basis: str = 'above_gap'

    def Eg_eV(self, T_design_C):
        t = (np.asarray(T_design_C, float) + C2K) / 1000.0
        g0, g1, g2 = self.g
        return g0 + g1 * t + g2 * t ** 2

    def bin_edge_um(self, T_design_C):
        """Bottom-junction bandgap wavelength [um]: the above / below-gap bin edge."""
        return HC_EV_UM / self.Eg_eV(T_design_C)

    def eta_inband_opt_pct(self, T_emitter_C):
        """In-band efficiency [%] of the cell designed for T_emitter, run at T_emitter."""
        u = 1000.0 / (np.asarray(T_emitter_C, float) + C2K)
        c0, c1, c2 = self.c
        return c0 + c1 * u + c2 * u ** 2

    def d_eta_pct(self, T_emitter_C, T_design_C):
        """Off-design correction [% points], 0 at T_emitter == T_design."""
        x = (np.asarray(T_emitter_C, float) - T_design_C) / 100.0
        u_d = 1000.0 / (T_design_C + C2K)
        d1, d2, d3, d4, d5, d6 = self.d
        return d1 * x + d2 * x ** 2 + d3 * x ** 3 + d4 * x ** 4 + u_d * (d5 * x + d6 * x ** 2)

    def eta_inband_pct(self, T_emitter_C, T_design_C):
        """Efficiency per power absorbed above the gap [%] of the cell designed for T_design, at T_emitter."""
        return self.eta_inband_opt_pct(T_emitter_C) + self.d_eta_pct(T_emitter_C, T_design_C)


OPT_CASES = {
    '2J_opt': OptCase('2J_opt', g=(0.0857, 0.3920, 0.0402), c=(77.9829, -33.0404, -5.9304),
                      d=(-1.48228, -0.69737, 0.01876, 0.04698, -0.37026, -0.85915)),
    '3J_opt': OptCase('3J_opt', g=(0.1312, 0.3351, 0.0405), c=(82.3425, -39.7226, -2.8120),
                      d=(-0.93468, -1.00520, 0.03141, 0.07060, -0.17614, -1.13921)),
}


def get_case(name):
    """OptCase for '2J_opt' / '3J_opt'; None for None / 'fit' (the quadratic fit, or a flat efficiency)."""
    if name is None or str(name).lower() in ('fit', 'none', ''):
        return None
    for k, v in OPT_CASES.items():
        if str(name).lower() == k.lower():
            return v
    raise ValueError(f"unknown cell case {name!r}: None / 'fit' or one of {list(OPT_CASES)}")


# ---- stick optics (shared with axial.LinerTable) ----------------------------------------------------------
def spectral_grid(table, m=10):
    """Gauss-Legendre nodes / weights in log-wavelength per emissivity-table band (band edges, incl. the gap,
    never straddled) -> (wl [um], weights [m]) with integral f dlambda ~ sum f(wl_i) w_i."""
    x, wt = np.polynomial.legendre.leggauss(int(m))
    wl, w = [], []
    for (lo, hi), *_ in table:
        la, lb = np.log(lo), np.log(hi)
        lam = np.exp(0.5 * (lb - la) * x + 0.5 * (lb + la))
        wl.append(lam)
        w.append(wt * 0.5 * (lb - la) * lam * 1e-6)
    return np.concatenate(wl), np.concatenate(w)


def stick_bands(table, wl, f_bare, f_active):
    """Per node: area-averaged stick emissivity, the active cells' share of it, and whether the node is above
    the gap (wavelength < the first band's upper edge)."""
    avg, act = np.zeros(wl.size), np.zeros(wl.size)
    for (rng, e_act, e_bare, e_inact) in table:
        m = (wl >= rng[0]) & (wl < rng[1])
        ep = f_bare * e_bare + (1 - f_bare) * f_active * e_act + (1 - f_bare) * (1 - f_active) * e_inact
        avg[m] = ep
        act[m] = (1 - f_bare) * f_active * e_act / ep
    return avg, act, wl < table[0][0][1]


def planck(wl_um, T):
    """Hemispherical blackbody spectral emissive power [W/m2/m] at wl [um], broadcast over T."""
    w = np.asarray(wl_um, float) * 1e-6
    with np.errstate(over='ignore'):
        return np.pi * (2 * _H * _C ** 2) / w ** 5 / np.expm1(_H * _C / (w * _KB * np.asarray(T, float)))


def stick_exchange(B_bw, eps_in, avg, act, above, r_ratio):
    """Two-surface exchange liner inner face -> stick, node by node (local, no crosstalk along the stick), per
    unit STICK area: (q_ps total absorbed by the stick, q_cell by the active cells, q_above by the active
    cells above the gap). B_bw = Planck x weight per node; r_ratio = stick / liner radius."""
    denom = r_ratio * (1 - eps_in) / eps_in + 1 + (1 - avg) / avg
    q_ps = (B_bw / denom).sum(-1)
    qc_n = B_bw * act / denom
    return q_ps, qc_n.sum(-1), (qc_n * above).sum(-1)


# ---- cells of a design --------------------------------------------------------------------------------------
def opt_table(case, base_table, T_design_C):
    """The stick emissivity table of an _opt case: [[wl_min, lam_g], abs_above, bare, inactive] and
    [[lam_g, wl_max], abs_below, bare, inactive], with the bare / inactive emissivities of the base table's
    first band (above the gap) and last band (below it); wl_min / wl_max as in the base table."""
    lam_g = float(case.bin_edge_um(T_design_C))
    lo, hi = float(base_table[0][0][0]), float(base_table[-1][0][1])
    if not lo < lam_g < hi:
        raise ValueError(f"{case.name}: bin edge {lam_g:.3f} um outside the table's {lo:g}-{hi:g} um")
    (_, _, b0, i0), (_, _, b1, i1) = base_table[0], base_table[-1]
    return [((lo, lam_g), case.abs_above, float(b0), float(i0)), ((lam_g, hi), case.abs_below, float(b1), float(i1))]


def cell_flux(table, T_in, f_bare, f_active, r_ratio, eps_in_fn, m=10):
    """Flux absorbed by the active cells [W/cm2 of cell] from a liner inner face at T_in [K] (array ok),
    and its above-gap part."""
    wl, bw = spectral_grid(table, m)
    avg, act, above = stick_bands(table, wl, f_bare, f_active)
    T = np.atleast_1d(np.asarray(T_in, float))[:, None]
    _, qc, qa = stick_exchange(planck(wl, T) * bw, eps_in_fn(wl, T), avg, act, above, r_ratio)
    f_cell = (1 - f_bare) * f_active
    return qc / f_cell / 1e4, qa / f_cell / 1e4


def design_temperature(case, base_table, f_bare, f_active, r_ratio, eps_in_fn, flux_wcm2, m=10):
    """T_design [K]: the liner inner-face temperature at which clean cells of the case absorb flux_wcm2, with the
    bin edge of that same temperature (self-consistent). eps_in_fn(wl_um, T) = liner inner-face emissivity."""
    from scipy.optimize import brentq

    def T_needed(T_d):
        tab = opt_table(case, base_table, T_d - C2K)
        return brentq(lambda T: cell_flux(tab, T, f_bare, f_active, r_ratio, eps_in_fn, m)[0][0] - flux_wcm2,
                      400.0, 5000.0, xtol=1e-6)
    lo, hi = 1000.0, 3600.0                    # bracket for the bin-edge temperature (the fit stays positive)
    g = lambda T_d: T_needed(T_d) - T_d
    return float(brentq(g, lo, hi, xtol=1e-4))


def design_from_cfg(cfg, base_table=None, eps_in_fn=None):
    """Cells of a config -> dict(case, T_design_K, lam_g_um, Eg_eV, source) for an _opt case, None otherwise.
    cfg: a build_tinless config (powerstick side_len / liner_side_len / f_bare / f_active / cell_case /
    cell_design_T, storage.avg_flux, liner_material, graphite_emissivity)."""
    from .properties import graphite_emissivity, liner_eps_in
    p = cfg['powerstick']
    if p.get('cell_efficiency') is not None:
        return None
    case = get_case(p.get('cell_case'))
    if case is None:
        return None
    if base_table is None:
        base_table = [(tuple(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in cfg['emissivity_tables'][0]['value']]
    if eps_in_fn is None:
        em = graphite_emissivity(cfg).emitter
        mat = cfg.get('liner_material', 'tac')
        eps_in_fn = lambda wl, T: liner_eps_in(mat, wl, T, em)          # noqa: E731
    T_d = p.get('cell_design_T')
    src = 'powerstick.cell_design_T'
    if T_d is None:
        T_d = design_temperature(case, base_table, p['f_bare'], p['f_active'], p['side_len'] / p['liner_side_len'],
                                 eps_in_fn, cfg['storage']['avg_flux'])
        src = f"liner inner face at the {cfg['storage']['avg_flux']:g} W/cm2 target flux"
    T_d = float(T_d)
    T_dC = T_d - C2K
    if not T_DESIGN_RANGE_C[0] <= T_dC <= T_DESIGN_RANGE_C[1]:
        warnings.warn(f"{case.name}: design emitter temperature {T_dC:.0f} C outside the fitted "
                      f"{T_DESIGN_RANGE_C[0]:.0f}-{T_DESIGN_RANGE_C[1]:.0f} C", stacklevel=2)
    return dict(case=case.name, T_design_K=T_d, lam_g_um=float(case.bin_edge_um(T_dC)),
                Eg_eV=float(case.Eg_eV(T_dC)), source=src)


def electric_power(sim, liner, Q_cell, T_liner_in, T_liner_out, A_cell_cm2_seg):
    """DC power [W] per ring from the heat absorbed by the active cells Q_cell [W] (incl. degradation, sim.
    cell_eff_factor). Fit / flat cases: eta(T_liner_in, flux) x Q_cell (unchanged). _opt cases: eta_inband x
    the above-gap part of Q_cell (liner.above_frac at the liner outer-face temperature)."""
    case = getattr(sim, 'cell_case', None)
    if case is None:
        eff = cell_efficiency(liner.band_gap, T_liner_in, flux=Q_cell / A_cell_cm2_seg,
                              fixed=getattr(sim, 'cell_eff_fixed', None))
        eff = eff * getattr(sim, 'cell_eff_factor', 1.0)      # cell degradation (deposition)
        return Q_cell * eff
    T_d = float(sim.cell_T_design) - C2K
    T_e = np.asarray(T_liner_in, float) - C2K
    if not getattr(sim, '_cell_off_design_warned', False) and np.any(np.abs(T_e - T_d) > OFF_DESIGN_MAX_C):
        sim._cell_off_design_warned = True
        warnings.warn(f"{case.name}: emitter {np.min(T_e):.0f}-{np.max(T_e):.0f} C is more than "
                      f"{OFF_DESIGN_MAX_C:.0f} C from the design {T_d:.0f} C (off-design fit range)", stacklevel=2)
    eta = case.eta_inband_pct(T_e, T_d) / 100.0
    return Q_cell * liner.above_frac(T_liner_out) * eta * getattr(sim, 'cell_eff_factor', 1.0)
