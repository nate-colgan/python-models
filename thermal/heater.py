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


def element(h, H, T_lo, P=None):
    """Heater element for the YAML heater dict h, heated length H [m], lowest operating
    temperature T_lo [K] (the block T_min) and power P [W] (default heater_max_power).
    -> dict(type 'tube', P, r_h (radiating radius), D (outer diameter), t (wall), A_cross [m2], density,
            V, R [ohm], I [A], rho_e [ohm m], legs)."""
    P = float(heater_max_power(h, H) if P is None else P)
    if h.get('type') not in (None, 'tube'):
        raise ValueError(f"heater.type {h.get('type')!r}: only the tube element is modeled (the rod was removed)")
    dens = float(h.get('density', 1850.0))
    V =float(h['voltage'])
    w = float(h['wall_ratio'])
    t_max = h.get('wall_max')
    legs = int(h.get('legs', 1))
    if not 0 < w <= 0.5:
        raise ValueError(f"heater.wall_ratio {w} must be in (0, 0.5]")
    T_hi = max(float(h['max_temperature']), float(T_lo))
    rho_e = float(np.max(heater_graphite_resistivity(np.linspace(float(T_lo), T_hi, 41))))
    R = V * V / P
    A = rho_e * legs ** 2 * float(H) / R
    D = math.sqrt(A / (math.pi * w * (1 - w)))
    t = w * D
    if t_max is not None and t > float(t_max):      # large tube: fixed wall
        t = float(t_max)
        D = A / (math.pi * t) + t
    return dict(type='tube', P=P, r_h=D / 2, D=D, t=t, A_cross=A, density=dens, V=V, R=R, I=P / V,
                rho_e=rho_e, legs=legs)


def element_mass(el, L_total):
    """Graphite mass [kg] of an element over a length L_total [m]."""
    return el['A_cross'] * float(L_total) * el['density']


def describe(el):
    """One-line description of an element dict."""
    return (f"tube OD {el['D']*1e3:.0f} mm x {el['t']*1e3:.1f} mm wall, {el['R']*1e3:.2f} mOhm, "
            f"{el['I']/1e3:,.1f} kA at {el['V']:g} V")
