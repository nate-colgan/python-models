"""Petcoke particulate storage medium (thermal/bed.py) and its hooks in the model."""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from thermal import bed as BED                                       # noqa: E402
from thermal.properties import storage_material, storage_rho, storage_cp, storage_tcx   # noqa: E402

T_C = np.array([300.0, 1200.0, 1800.0, 2400.0])
T_K = T_C + 273.15


def test_zbs_gas_only_limit():
    """Particles conducting like the gas, no radiation, no gas-gap correction: the bed conducts like the gas."""
    T = np.array([500.0, 1500.0])
    kf = BED.k_argon(T)
    k = BED.zbs_k(T, 0.01, 0.4, kf * (1 + 1e-9), 0.9, kf, phi=0.0, radiation=False, smoluchowski=False)
    assert k == pytest.approx(kf, rel=1e-4)


def test_bed_conductivity_ranges_and_trends():
    k25 = np.asarray(storage_material('petcoke_25mm').k(T_K), float)
    kmx = np.asarray(storage_material('petcoke_mix').k(T_K), float)
    assert np.all(np.diff(k25) > 0) and np.all(np.diff(kmx) > 0)        # radiation: rises with T
    assert 0.8 < k25[0] < 3.0 and 20.0 < k25[-1] < 35.0                 # 25 mm: ~1.3 at 300 C, ~26 at 2400 C
    assert kmx[-1] < k25[-1] and kmx[0] > k25[0]                        # mix: fines fill the gaps (no big voids)
    # a finer single-size bed conducts less at temperature (radiation ~ void size)
    k2 = BED.zbs_k(2273.15, 0.002, 0.38, 20.0, 0.9, BED.k_argon(2273.15))
    k25_hot = BED.zbs_k(2273.15, 0.025, 0.38, 20.0, 0.9, BED.k_argon(2273.15))
    assert k2 < 0.4 * k25_hot


def test_material_registry():
    g = storage_material('carbon_block')
    assert storage_material('graphite') is g and storage_material('carbon block') is g   # old name still read
    assert (g.rho, g.cp, g.k) == (storage_rho, storage_cp, storage_tcx) and not g.bulk
    assert storage_material({'storage': {}}) is g and storage_material(None) is g
    p = storage_material({'storage': {'material': 'petcoke_25mm'}})
    assert p.bulk and float(p.rho(2000.0)) == pytest.approx(0.62 * float(storage_rho(2000.0)))
    assert float(storage_material('petcoke_mix').rho(2000.0)) == pytest.approx(0.80 * float(storage_rho(2000.0)))
    iso = storage_material('iso_graphite')
    assert not iso.bulk and float(iso.rho(2000.0)) == 1860.0 and float(iso.k(2273.15)) > 1.5 * float(g.k(2273.15))
    with pytest.raises(ValueError):
        storage_material('coal')


def test_janssen_limits():
    rho, R_h = 900.0, 0.6
    p_deep, _ = BED.janssen_pressure(rho, 200.0, R_h, mu=0.3, K=0.4)
    assert p_deep == pytest.approx(rho * 9.81 * R_h / 0.3, rel=1e-6)    # levels off at rho g R_h / mu
    p_shallow, F = BED.janssen_pressure(rho, 0.05, R_h, mu=0.3, K=0.4)
    assert p_shallow == pytest.approx(0.4 * rho * 9.81 * 0.05, rel=0.01)   # hydrostatic x K near the top
    assert F >= 0.0


def test_wall_thickness_meets_allowable():
    a, p, F, sig = 1.5, 14e3, 20e3, 3.0e6
    t, s_min = BED.wall_thickness(a, p, F, sig)
    assert p * a ** 2 / (2 * t ** 2) + F / t == pytest.approx(sig, rel=1e-9)
    assert s_min > sig                                                  # 1/4 in is not enough here
    t2, _ = BED.wall_thickness(0.1, 10.0, 0.0, sig)
    assert t2 == pytest.approx(BED.WALL_DEFAULTS['t_min'])              # never below 1/4 in


def _model(material):
    from thermal.build import build_tinless, load_config
    cfg = load_config(os.path.join(ROOT, 'tinless_model_input.yaml'))
    ov = {'storage.L': 3.0, 'liner_bottom.enabled': True, 'liner_bottom.rgf_thickness': 0.025,
          'shade.shade_bool': True, 'liner_bool': True, 'powerstick.tungsten_foil': False,
          'liner_material': 'graphite', 'storage.block_height': 6.0, 'storage.num_ax_segments': 10,
          'radiation.axial': True, 'shade.model': 'vanes', 'powerstick.cell_case': None,
          'powerstick.cell_efficiency': 0.5, 'storage.avg_flux': 10.0}
    if material:
        ov['storage.material'] = material
    return build_tinless(cfg, ov, geometry_only=True)


def test_model_wall_plate_and_heat():
    from thermal.tank import _stick_geometry
    g, p = _model(None), _model('petcoke_25mm')
    assert g.storage.mat.name == 'carbon_block' and g.storage.wall is None and g.wall is None
    assert p.storage.mat.name == 'petcoke_25mm' and p.storage.wall is not None
    assert p.wall['t_s'] >= BED.WALL_DEFAULTS['t_min'] and p.wall['p'] > 0
    # the bed needs more volume than the block for the same energy (lower bulk density); the plate stores heat
    assert p.V_block > g.V_block
    sg = _stick_geometry(p)
    rho = float(p.storage.mat.rho(2000.0))
    E_bed = rho * sg['V'] * float(storage_cp(2000.0)) * (sg['T_hi'] - sg['T_lo'])
    assert sg['E_th'] > E_bed
    # the wall resistance includes the plate and the plate-bed contact
    Tw = np.full(p.storage.num_ax_segments, 2000.0)
    R_p = p.storage.wall_half_resistance(Tw)
    p.storage.wall = None
    assert np.all(R_p > p.storage.wall_half_resistance(Tw))


def test_batch_storage_key():
    from thermal import batch as B, optimize as O
    setup = B.case_setup(B.as_case(dict(scenario='NOAK', price=250.0, storage='petcoke_mix', cycle_hr=168)))
    assert setup['storage'] == 'petcoke_mix'
    for base in ('carbon_block', 'graphite'):      # the default medium (and its old name) is left out
        assert 'storage' not in B.case_setup(B.as_case(dict(scenario='NOAK', price=250.0, storage=base)))
    opt = O.build_opt(B.case_inputs({}, 'NOAK', 250.0, 25e6, None, setup))
    assert O.storage_name(opt) == 'petcoke_mix'
    assert B._run_dir(opt, setup).endswith('_pcmix') and 'petcoke 25+2 mm' in B._setup_text(setup)
    # the petcoke price replaces the storage graphite price on the storage line
    t = O.apply_tank_costs({}, opt)
    assert O._central(t['costs']['storage_graphite_per_kg']) == pytest.approx(BED.PRICE_PER_KG)
