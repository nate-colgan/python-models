"""
Heater element geometry and electrical sizing (YAML `heater` section).

The element is a tubular graphite resistive element (the square rod of the original model was
removed 2026-12-01), outer diameter D, wall t, sized so the DC supply voltage V drives the heater
        power P through it:

            R = V^2 / P,   R = rho_e legs^2 H / A,   A = pi t (D - t)

        Wall (Nate 2026-12-22): t = min(wall_ratio x D, wall_max). Small tubes keep the wall ratio,
        tubes over wall_max / wall_ratio OD (5 mm / 0.1 = 50 mm) get the fixed wall_max:
            ratio:  D = sqrt(A / (pi w (1 - w))),   w = wall_ratio
            fixed:  D = A / (pi t) + t,             t = wall_max
        (the two meet at D = wall_max / wall_ratio). wall_max None = the ratio at every size (before
        2026-12-22).

        H   heated length = block height (the heater spans the block)
        legs  the tube slit lengthwise into `legs` equal strips in series (1 = current down
            the tube and back through a separate return; 2 = U-element, both terminals on
            top). Each strip has A / legs, so R grows with legs^2.
        rho_e  the highest resistivity over the heater's operating range [T_lo,
            max_temperature] (properties.heater_graphite_resistivity: Mersen 2020 data to
            2002 C, extrapolated above), so the supply delivers P everywhere in that range; at lower resistance the
            supply turns the voltage down.
        P   the heater power: heater.max_power when set (the optimizer's power search), else
            the cap max_power_per_m x H. The element follows the power, so the charge run
            that tests a power also tests the element sized for it: a lower power gives a
            thinner tube with less radiating area, which runs hotter, and the run checks
            it still charges within max_temperature (view factor to the cavity, emissivity).

The element spans the block height. With the heater current leads modeled (optimizer
leads.table, thermal/heater_leads.py) the leads carry the current I = P / V up through the
top insulation and the element graphite is A x H_block x density; without them the element
is taken on up through the top insulation, A x (H_block + t_top) x density.

Hairpin (heater.type 'hairpin', Nate 2026-12-24): two round graphite tubes (the legs) hang from the two
leads and run the block height; a CFC bus bar joins them at the bottom (low in-plane expansion, so the
leg pitch, and the leads above, stay put as it heats). Current goes down one leg, across the bar and up
the other: R = rho_e 2 H / a + R_bus, a = one leg's cross-section (the wall rule above, per leg).
    Spacing. Supply center-tapped to the grounded block: each leg is at most V / 2 from the cavity wall
    and the legs are V apart at the top. Leg-leg clearance s = max(mechanical, V / E) (hairpin.leg_clearance,
    set by the optimizer); wall gap g = max(mechanical, (V / 2) / E) (optimize.heater_gap). Leg pitch
    p = max(D_leg, D_lead) + s: the leads hang straight above the legs, so the wider of the two sets it
    (D_lead: the hot end of the heater lead at this current, hairpin.lead_D, from the run's lead table).
    Cavity: a rectangle around the legs with the gap g on every side, a = p + D_leg + 2 g by b = D_leg + 2 g.
    Bus bar: a CFC bar of square section b_bus, length p + D_leg, sized so its surface power density is no
    more than the legs' (it runs no hotter than they do): b_bus^3 = rho_bus a pi D_leg / (4 rho_e), at least
    hairpin.bus_t_min. Its resistance is in R (the legs are sized for R - R_bus).
    Heater cell (1-D, thermal/build.py): one cylinder with the legs' radiating area less what they
    exchange with each other, A_legs (1 - F_ll) (F_ll: parallel cylinders), i.e. radius r_h = D_leg (1 - F_ll);
    the cavity by its perimeter-equivalent radius (a + b) / pi.
"""
import math

import numpy as np

from .properties import heater_graphite_resistivity


def heater_max_power(h, H):
    """Heater max electrical power [W] for a heater of length H [m] (it spans the block
    height): heater.max_power if given (absolute override, used by the optimizer's
    power search), else heater.max_power_per_m x H."""
    if h.get('max_power') is not None:
        return float(h['max_power'])
    if h.get('max_power_per_m') is None:
        raise KeyError("heater: give max_power_per_m [W/m] (or an absolute max_power [W])")
    return float(h['max_power_per_m']) * float(H)


# Hairpin settings (YAML heater.hairpin / optimizer heater.hairpin override these). CFC: woven 2-D plate, in-plane
# (Ceramaterials CM 147 datasheet: 34 micro-ohm m, 1.47 g/cc, CTE 0.5e-6/K in-plane; Dec 2026). leg_clearance and
# lead_D are set per design by the optimizer (optimize.design_cfg) from the voltage and the run's lead table.
HAIRPIN_DEFAULTS = dict(
    bus_rho_e=34e-6,          # ohm m, CFC in-plane, room temperature (held constant)
    bus_density=1470.0,       # kg/m3 CFC
    bus_t_min=0.010,          # m smallest bus bar side
    bus_q_ratio=1.0,          # bus bar surface power density / the legs' (1: no hotter than the legs)
    leg_clearance=0.025,      # m leg-leg clearance (surface to surface)
    lead_D=None,              # {'I_A': [...], 'D_m': [...]}: lead hot-end diameter vs current; None = no leads
)
HAIRPIN_ITER = 6


def hairpin_settings(h):
    """The hairpin settings of heater dict h: HAIRPIN_DEFAULTS updated by h['hairpin']."""
    return dict(HAIRPIN_DEFAULTS, **(h.get('hairpin') or {}))


def _tube_dims(A, w, t_max):
    """Outer diameter and wall of a tube of cross-section A [m2]: wall w x D, at most t_max."""
    D = math.sqrt(A / (math.pi * w * (1 - w)))
    t = w * D
    if t_max is not None and t > float(t_max):      # large tube: fixed wall
        t = float(t_max)
        D = A / (math.pi * t) + t
    return D, t


def F_parallel_cylinders(r, p):
    """View factor between two long parallel cylinders of radius r at center distance p >= 2 r
    (Incropera Table 13.1, equal radii): (sqrt(X^2 - 1) + asin(1 / X) - X) / pi, X = p / (2 r)."""
    X = max(float(p) / (2.0 * float(r)), 1.0)
    return (math.sqrt(X * X - 1.0) + math.asin(1.0 / X) - X) / math.pi


def lead_diameter(hp, I):
    """Hot-end lead diameter [m] at current I [A] from hairpin settings hp (log-log in I, held flat
    outside the table); 0 when the leads are not modeled."""
    tab = hp.get('lead_D')
    if not tab:
        return 0.0
    I_ = np.asarray(tab['I_A'], float)
    D_ = np.asarray(tab['D_m'], float)
    ok = np.isfinite(D_) & (D_ > 0)
    if not ok.any():
        return 0.0
    return float(np.exp(np.interp(math.log(max(float(I), 1e-9)), np.log(I_[ok]), np.log(D_[ok]))))


def _hairpin(h, H, P, V, rho_e, dens, w, t_max):
    hp = hairpin_settings(h)
    R = V * V / P
    I = P / V
    s = float(hp['leg_clearance'])
    d_lead = lead_diameter(hp, I)
    rho_b, q_r = float(hp['bus_rho_e']), float(hp['bus_q_ratio'])
    R_bus = 0.0
    for _ in range(HAIRPIN_ITER):
        R_legs = R - R_bus
        a = rho_e * 2.0 * float(H) / R_legs           # one leg
        D, t = _tube_dims(a, w, t_max)
        pitch = max(D, d_lead) + s
        b = max(float(hp['bus_t_min']), (rho_b * a * math.pi * D / (4.0 * rho_e * q_r)) ** (1.0 / 3.0))
        R_bus_new = rho_b * pitch / b ** 2
        if abs(R_bus_new - R_bus) < 1e-9 * R:
            R_bus = R_bus_new
            break
        R_bus = R_bus_new
    R_legs = R - R_bus
    a = rho_e * 2.0 * float(H) / R_legs
    D, t = _tube_dims(a, w, t_max)
    pitch = max(D, d_lead) + s
    F = F_parallel_cylinders(D / 2.0, pitch)
    L_bus = pitch + D
    return dict(type='hairpin', P=P, r_h=D * (1.0 - F), D=D, t=t, A_cross=a, n_legs=2, density=dens, V=V, R=R,
                I=I, rho_e=rho_e, legs=2, pitch=pitch, leg_clearance=s, D_lead=d_lead, F_ll=F,
                R_legs=R_legs, R_bus=R_bus, P_bus=I * I * R_bus, bus_side=b, bus_L=L_bus,
                m_bus=float(hp['bus_density']) * b * b * L_bus, bus_rho_e=rho_b)


def element(h, H, T_lo, P=None):
    """Heater element for the YAML heater dict h, heated length H [m], lowest operating
    temperature T_lo [K] (the block T_min) and power P [W] (default heater_max_power).
    -> dict(type 'tube', P, r_h (radiating radius), D (outer diameter), t (wall), A_cross [m2], density,
            V, R [ohm], I [A], rho_e [ohm m], legs).
    heater.type 'hairpin': the two-leg element (module docstring) -> the same keys (D, t, A_cross per leg;
    r_h the 1-D heater cell's equivalent radius D (1 - F_ll)) and n_legs, pitch, leg_clearance, D_lead, F_ll,
    R_legs, R_bus, P_bus, bus_side, bus_L, m_bus [kg CFC], bus_rho_e."""
    P = float(heater_max_power(h, H) if P is None else P)
    if h.get('type') not in (None, 'tube', 'hairpin'):
        raise ValueError(f"heater.type {h.get('type')!r}: 'tube' or 'hairpin' (the rod was removed)")
    dens = float(h.get('density', 1850.0))
    V =float(h['voltage'])
    w = float(h['wall_ratio'])
    t_max = h.get('wall_max')
    legs = int(h.get('legs', 1))
    if not 0 < w <= 0.5:
        raise ValueError(f"heater.wall_ratio {w} must be in (0, 0.5]")
    T_hi = max(float(h['max_temperature']), float(T_lo))
    rho_e = float(np.max(heater_graphite_resistivity(np.linspace(float(T_lo), T_hi, 41))))
    if h.get('type') == 'hairpin':
        return _hairpin(h, H, P, V, rho_e, dens, w, t_max)
    R = V * V / P
    A = rho_e * legs ** 2 * float(H) / R
    D, t = _tube_dims(A, w, t_max)
    return dict(type='tube', P=P, r_h=D / 2, D=D, t=t, A_cross=A, density=dens, V=V, R=R, I=P / V,
                rho_e=rho_e, legs=legs)


def element_mass(el, L_total):
    """Graphite mass [kg] of an element over a length L_total [m] (each leg of a hairpin; its CFC bus bar
    is el['m_bus'])."""
    return int(el.get('n_legs', 1)) * el['A_cross'] * float(L_total) * el['density']


def cavity_min_rcav(el, gap):
    """Perimeter-equivalent radius [m] of the smallest heater cavity with clearance gap [m] to the wall:
    tube: a square of side 2 (r_h + gap) -> 4 (r_h + gap) / pi; hairpin: the rectangle
    (pitch + D + 2 gap) x (D + 2 gap) -> (pitch + 2 D + 4 gap) / pi."""
    if el.get('type') == 'hairpin':
        return (el['pitch'] + 2.0 * el['D'] + 4.0 * float(gap)) / math.pi
    return 4.0 * (el['r_h'] + float(gap)) / math.pi


def cavity(el, r_cav):
    """Plan of the heater cavity of perimeter-equivalent radius r_cav [m] around element el.
    tube: a square, side pi r_cav / 2; hairpin: the rectangle with the same clearance g on every side,
    a = pitch + D + 2 g (along the legs' plane) by b = D + 2 g, a + b = pi r_cav.
    -> dict(a, b [m], A [m2] plan area, gap [m] clearance to the wall)."""
    r_cav = float(r_cav)
    if el.get('type') == 'hairpin':
        g = (math.pi * r_cav - el['pitch'] - 2.0 * el['D']) / 4.0
        a, b = el['pitch'] + el['D'] + 2.0 * g, el['D'] + 2.0 * g
        return dict(a=a, b=b, A=a * b, gap=g)
    S = math.pi * r_cav / 2.0
    return dict(a=S, b=S, A=S * S, gap=S / 2.0 - el['r_h'])


def describe(el):
    """One-line description of an element dict."""
    if el.get('type') == 'hairpin':
        return (f"hairpin: 2 legs OD {el['D']*1e3:.0f} mm x {el['t']*1e3:.1f} mm wall at {el['pitch']*1e3:.0f} mm "
                f"pitch, CFC bus bar {el['bus_side']*1e3:.0f} mm square x {el['bus_L']*1e3:.0f} mm; "
                f"{el['R']*1e3:.2f} mOhm, {el['I']/1e3:,.2f} kA at {el['V']:g} V")
    return (f"tube OD {el['D']*1e3:.0f} mm x {el['t']*1e3:.1f} mm wall, {el['R']*1e3:.2f} mOhm, "
            f"{el['I']/1e3:,.1f} kA at {el['V']:g} V")
