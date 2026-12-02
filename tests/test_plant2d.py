"""Whole-plant 2-D grid (thermal/plant2d.py): geometry checks only (no model runs)."""
import math

import numpy as np

from thermal import layout as LY
from thermal import plant2d as PL


def test_plant_grid_areas_and_boundary():
    lay = LY.plan('checkerboard', 12)
    d, S, Sh = 1.676, 1.182, 0.771
    R_hot = LY.footprint(lay, d) / 2
    R_o = R_hot + 1.9
    g = PL.build_plant_grid(lay, d, S, Sh, 0.0, R_hot, R_o, dx=0.05, l_oct=0.35, r_heater=0.047)
    A = g['dx'] ** 2
    n_g = int((g['mat'] == 'graphite').sum())
    lattice = LY.outline_area(lay) * d * d - lay['N'] * S ** 2 - lay['N_h'] * Sh ** 2      # octagon less cavities
    assert len(LY.graphite_outline(lay)) == 8
    assert abs(n_g * A / lattice - 1) < 0.03
    # Thermax fills the rest of the circle out to R_o
    assert abs((n_g + int((g['mat'] == 'thermax').sum())) * A
               + lay['N'] * S ** 2 + lay['N_h'] * Sh ** 2 - math.pi * R_o ** 2) / (math.pi * R_o ** 2) < 0.02
    # shell boundary: true length of the circle
    assert abs(sum(g['outer'].values()) / (2 * math.pi * R_o) - 1) < 0.02
    # every graphite cell belongs to a heater region; every heater has graphite
    reg = g['region'][g['mat'] == 'graphite']
    assert (reg >= 0).all() and len(np.unique(reg)) == lay['N_h']
    # every cavity has walls with a view to its body
    for k, cav in enumerate(g['cavities']):
        ii, ell, ellF = PL.P2._arrays(g, k)
        assert ell.sum() > 0.9 * 4 * cav['side'] and 0 < ellF.sum() < ell.sum()
