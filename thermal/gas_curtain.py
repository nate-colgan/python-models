"""
Gas director (gas curtain) on the powerstick: argon blown across the cell faces to cut carbon deposition on the
cells. First version (Nate, 2026-12-15, from his spec gas_director_implementation.md): constant blower power per stick
and an assumed cell-deposition factor, not yet linked to each other.

Input file section `gas_curtain` (every key optional; DEFAULTS below):
    enabled                  the gas-director switch (batch: deposition 'gas_director:<factor>')
    f_bare                   bare stick fraction with gas directors (replaces powerstick.f_bare when enabled)
    f_gap                    curtain-gap fraction of the stick face (supply + return slots on all four faces)
    gap_emissivity           curtain-gap emissivity, every band, constant (never darkens)
    supply_fraction          share of the gap area that is supply slot (one supply + one return slot per face)
    velocity                 m/s argon velocity at the supply slot exit
    dp                       Pa total blower pressure rise (slots + ducts + cooler + filter)
    eta_blower               blower efficiency
    cell_deposition_factor   deposit on the cell-covered area / deposit without the curtain (bare area unchanged)

With enabled false the stick is as before: f_bare from powerstick, no gap, no blower, factor 1.

Stick area with the gas director: bare f_bare, curtain gap f_gap, cell-covered f_cov = 1 - f_bare - f_gap (of
which powerstick.f_active is active cells, the rest inactive). The gap is a fourth stick area type in the
radiation: emissivity gap_emissivity in every band, no deposit, absorbs heat (to the stick cooling water, like the
bare and inactive areas: it lands in the heat rejection) and makes no electricity.

Blower (discharge only; the sticks are out during the hold), per stick:
    A_gap = f_gap x 4 s L,  A_flow = supply_fraction x A_gap,  V_dot = A_flow x velocity,
    P_blower = V_dot x dp / eta_blower;  implied supply slot width w_slot = A_flow / (4 L)
An electric parasitic during the discharge, like the floor fans. The gas directors are the bare area: gold, they get
the un-reduced deposit (the rate model's, not x cell_deposition_factor; Nate 2026-12-30) and darken with the gold
thin-film fit (deposit_optics.py), cleaned with the bare area. Left out for now: the heat the curtain argon picks up
from the liner and cavity, the blower's own heat in the argon, the extra deposition on the gas directors above the
un-reduced rate (CFD 1.2-1.4x at 5 m/s), and any curtain hardware cost.

curtain_state() is the one interface for the blower and the deposition factors, so a later model (velocity and slot
width as design variables, a CFD table for the cell factor, a bare factor above 1, argon heat pickup) drops in there.
"""
DEFAULTS = {
    'enabled': False,
    'f_bare': 0.15,
    'f_gap': 0.01,
    'gap_emissivity': 1.0,
    'supply_fraction': 0.5,
    'velocity': 5.0,
    'dp': 5000.0,
    'eta_blower': 0.7,
    'cell_deposition_factor': 0.22,
}


def settings(cfg):
    """The gas_curtain section of a model config (dict), DEFAULTS filled in; 'enabled' a bool."""
    g = dict(DEFAULTS, **((cfg or {}).get('gas_curtain') or {}))
    g['enabled'] = bool(g['enabled'])
    return g


def enabled(cfg):
    return settings(cfg)['enabled']


def fractions(cfg):
    """Stick area fractions of a model config -> dict(f_bare, f_gap, f_cov, f_active, f_cell, f_inact, eps_gap,
    enabled). f_cov = 1 - f_bare - f_gap (cell-covered), f_cell = f_cov f_active (active cells)."""
    p = cfg['powerstick']
    g = settings(cfg)
    if g['enabled']:
        f_bare, f_gap, eps_gap = float(g['f_bare']), float(g['f_gap']), float(g['gap_emissivity'])
    else:
        f_bare, f_gap, eps_gap = float(p['f_bare']), 0.0, 1.0
    f_active = float(p['f_active'])
    f_cov = 1.0 - f_bare - f_gap
    if not (0.0 < f_cov <= 1.0) or f_bare < 0 or f_gap < 0:
        raise ValueError(f"stick area fractions: bare {f_bare:g} + curtain gap {f_gap:g} leave a cell-covered "
                         f"fraction {f_cov:g} (must be in (0, 1])")
    if g['enabled'] and not 0.0 < eps_gap <= 1.0:
        raise ValueError(f"gas_curtain.gap_emissivity must be in (0, 1], not {eps_gap:g}")
    return dict(f_bare=f_bare, f_gap=f_gap, f_cov=f_cov, f_active=f_active, f_cell=f_cov * f_active,
                f_inact=f_cov * (1.0 - f_active), eps_gap=eps_gap, enabled=g['enabled'])


def blower(s_ps, L, f_gap, supply_fraction=0.5, velocity=5.0, dp=5000.0, eta_blower=0.7):
    """Blower of one stick (s_ps [m] stick side, L [m] stick length facing the liner) -> dict(A_gap, A_flow [m2],
    V_dot [m3/s], P_W [W electric], w_slot [m] implied supply slot width, one slot per face)."""
    A_gap = f_gap * 4.0 * s_ps * L
    A_flow = supply_fraction * A_gap
    V_dot = A_flow * velocity
    return dict(A_gap=A_gap, A_flow=A_flow, V_dot=V_dot, P_W=V_dot * dp / eta_blower,
                w_slot=A_flow / (4.0 * L) if L > 0 else 0.0)


def curtain_state(cfg, s_ps, L):
    """The gas director of one stick -> dict(enabled, P_blower_W, cell_deposition_factor, bare_deposition_factor,
    q_argon_W, A_gap, A_flow, V_dot, w_slot). Off: no blower, factors 1. Today constants (see the module notes)."""
    g = settings(cfg)
    if not g['enabled']:
        return dict(enabled=False, P_blower_W=0.0, cell_deposition_factor=1.0, bare_deposition_factor=1.0,
                    q_argon_W=0.0, A_gap=0.0, A_flow=0.0, V_dot=0.0, w_slot=0.0)
    f = float(g['cell_deposition_factor'])
    if f < 0:
        raise ValueError(f"gas_curtain.cell_deposition_factor must be >= 0, not {f:g}")
    b = blower(s_ps, L, float(g['f_gap']), float(g['supply_fraction']), float(g['velocity']), float(g['dp']),
               float(g['eta_blower']))
    return dict(enabled=True, P_blower_W=b['P_W'], cell_deposition_factor=f, bare_deposition_factor=1.0,
                q_argon_W=0.0, A_gap=b['A_gap'], A_flow=b['A_flow'], V_dot=b['V_dot'], w_slot=b['w_slot'])
