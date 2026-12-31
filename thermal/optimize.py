"""System design optimizer for the tinless plant.

One design = one call of `evaluate(x, base_cfg, opt)`:

  1. heater cavity   smallest heater.area_ratio that charges the heater cell within the
                     design charge time (build_heater, roof + floor losses on)
  2. discharge       stick run with clean cells (roof + floor losses on, deposition rate recorded),
                     block sized by shade-open sizing (thermal/sizing.py): T_min = the
                     block average at which the shades are fully open, block volume so that
                     happens at the target duration (T_max is the design variable).
                     Deposition happens only while the stick is in: during charge and hold
                     the stick is retracted and a door closes the hole (door loss not modeled).
  3. tank            sized on the clean stick, AC basis: N_ps = the layout's feasible count >=
                     ceil(P_rated / P_stick_AC), N_h heaters of the layout (thermal/layout.py),
                     energy target enforced on clean performance
  4. degradation     cells replaced when their deposit reaches cell_replace_nm, bare areas cleaned
                     (reset) at bare_clean_nm (and at replacements); thin-film deposit optics
                     (thermal/deposit_optics.py). Performance = average over every cycle of the
                     life: the clean run averaged with a run at twice the lifetime-mean deposits
                     (exact for performance linear in the deposit, incl. a partial last interval
                     and designs never replaced; the film fits bend slowly, a few % at 2 nm).
                     deposition.model 'linear' = the model before 2026-12-30. deposition.surfaces
                     switches the deposit off on the cells ('bare') or on the whole stick ('none').
  5. metrics         capex = the installed cost (x (1 + soft costs)); opex = cell replacements +
                     bare-area cleanings (O&M, x (1 + soft costs)) + the electricity bought to cover
                     every loss of the design cycle (price x (AC bought - net AC sold) x cycles, standing
                     losses included), discounted to the start of operation at economics.discount_rate
                     (each replacement / cleaning at its year, the electricity as an equal yearly cost;
                     *_nominal = undiscounted).
                     Net round-trip efficiency (2026-12-10) = conversion only: (AC out - floor fans
                     while charging and discharging - heat-rejection fans of the sticks) / (heat taken
                     by the sticks / eta_in). It covers the heater supply, inverters, cells, the stick's
                     non-cell area and the parasitic loads. Every insulation loss (charge, hold,
                     discharge) and every heater-lead loss (Joule heat, heat drawn from the storage,
                     the fans that reject lead heat), the heater supply's share of them and the floor
                     fans during the hold are the STANDING LOSS, reported on its own per day
                     (standing_MWh_day = grid electricity per day, design-cycle average;
                     standing_pct_day = the heat lost per day / heat stored over the full swing), so
                     RTE does not depend on hold times or insulation. RTE_hold = net AC / AC bought
                     with every loss of the design cycle (the old all-in RTE).

Optimized variables (DESIGN_VARS, or opt['design_vars'] from the notebook inputs cell) are reparameterized so every point in the box is a
valid geometry: powerstick side as a fraction of what fits in the liner, block height as
a fraction between L + min_lower_zone and H_max. T_min and the swing are outputs of the sizing; T_min >=
T_min_floor_C and swing_min <= swing <= swing_max are constraints.

Objective (objective.mode):
  'lifetime_cost' (default): minimize lifetime cost = capex + opex (O&M + the lifetime cost of the energy lost),
      with one electricity price for charge and discharge (so efficiency is weighted in $). Optional
      floor RTE >= objective.rte_min.
  Every mode: optional cap standing_pct_day <= objective.standing_max (% of the stored heat per day; violation
      'standing'). The RTE-target and max-RTE modes need it: nothing else there limits the insulation and
      heater-lead losses, which are outside RTE.
  'min_capex': minimize capex + O&M opex (cell replacements, cleanings; field capex_total) subject to net
      RTE >= objective.rte_target (no electricity price
      anywhere in the design: the heater leads are picked along the lead table's capex vs loss range by
      the design variable lead_w, see LEAD_W_VAR). The batch then trims the optimum at detailed settings
      to RTE within [rte_target, rte_target + rte_tol] (thermal/rte_target.py).
  'max_rte': maximize net RTE (every other constraint kept, no RTE floor; leads by lead_w as in
      'min_capex'), with a very weak capex weight (MAX_RTE_CAPEX_W: $1000M per point of RTE) so that a design
      only a hair below the top but far cheaper wins over the very top. The batch runs it for a setup whose
      RTE target no design reaches: the right end of its capex vs RTE curve.
Every result carries obj_cost (lifetime_cost, or capex_total = capex + O&M opex in the 'min_capex' and 'max_rte'
modes).
`differential_evolution` minimizes f = obj_rank(result) (obj_cost / 1e6; 'max_rte': 100 x (1 - RTE) +
MAX_RTE_CAPEX_W x capex_total) for feasible designs and f = INFEASIBLE + 1e3 x (sum of normalized
constraint violations) otherwise; best designs are ranked by obj_rank too.
"""
import contextlib
import copy
import dataclasses
import io
import json
import math
import os
import time
import traceback
from types import SimpleNamespace

import numpy as np

from .build import build_tinless, build_heater
from .heater import heater_max_power, element as heater_element, element_mass, describe as describe_heater
from .heater import cavity as heater_cavity, cavity_min_rcav
from .sizing import run_discharge, shade_open_resize, FluxUnreachable
from .cells import CellDesignOutOfRange
from .properties import storage_rho, storage_cp, BASE_STORAGE
from . import tank as tk
from . import gas_curtain as GC

C2K = 273.15
# Model physics revision, recorded in each batch run's inputs.json: the batch reuses an earlier run only when it
# matches (batch.find_reusable). Change it whenever a code change moves results for the same inputs.
#   2026-12-04: IG210 graphite emissivity (graphite_emissivity), optimized-bandgap cells (cells.case)
#   2026-12-07: FOAK and NOAK cells 2J_SS (Sylvia Spruytte's tandem model; thermal/ss_tandem.py)
#   2026-12-09: RTE and opex without the hold (standby reported on its own); capex = installed cost, opex =
#               O&M + electricity, discounted (economics.discount_rate); deposition.surfaces switch
#   2026-12-10: RTE = conversion only, standing loss apart
#   2026-12-10b: coolant 25 C, bare areas / bottom cap +25 K (powerstick.bare_temp_rise), deposition emis_end 0.7
#   2026-12-10c: floor air speed sized per design (tank.floor.v_air_auto)
#   2026-12-10d: heat-rejection parasitic 1/30 Pilot, 1/50 FOAK / NOAK (was 1/20)
#   2026-12-23: column flare + dense alumina posts (12-21/22), heater voltage / gap / 5 mm wall (12-22), columns
#               per storage brick, round below the thickness, neck sized by buckling (12-23)
#   (2026-12-24: NOAK cells 2J_SS_bear and coolant 40 C are scenario inputs, so they change the batch's inputs
#   and need no revision; the hairpin heater option leaves tube results unchanged)
#   2026-12-26: base RGF sheet under the storage zone (tank.base_rgf, 2 in by default: in series with the columns
#               and the bottom Thermax, taller tank, its cost)
#   2026-12-30: thin-film deposit optics (deposition.model 'film'): cells' below-gap absorptance and above-gap loss,
#               gold emissivity of the inactive and bare areas (gas directors), thresholds in nm
#   2026-12-31: oxide post section = max(F / sigma_ox, graphite section at T1), never narrower than the column
#               base (tank.design_columns)
MODEL_REV = '2026-12-31 oxide post matches the column base'
INFEASIBLE = 1e4
FAILED = 1e5
OBJECTIVE_MODES = ('lifetime_cost', 'min_capex', 'max_rte')
MAX_RTE_CAPEX_W = 1e-9           # 'max_rte' mode: weak capex weight [RTE points per $]: $1000M = 1 point
INCH = 0.0254

# --------------------------------------------------------------------------
# Inputs that are not optimized (economics, costs, fidelity). Physics inputs come
# from the base YAML (tinless_model_input.yaml).
# --------------------------------------------------------------------------
OPT_DEFAULTS = {
    'P_rated': 25.0e6,            # W AC export
    'duration_hr': 50.0,          # h at P_rated (energy target, enforced)
    'charge_hr': 50.0,            # h design charge time (heater power, then cavity, sized to meet it)
    'economics': {
        'eta_out': 0.98,          # DC -> AC inverter
        'eta_in': 0.98,           # AC -> heater supply
        'cycles_per_year': 8760.0 / 168.0,   # 1-week cycle: charge + hold + discharge (the hold is reported, not in RTE)
        'lifetime_yr': 30.0,
        'soft_cost_frac': 0.30,   # tax, freight, soft costs on capex and on O&M (cell replacements, cleanings)
        'elec_price': 75.0,       # $/MWh, same for charge and discharge: the electricity opex (energy lost)
        # real discount rate for the opex: each cell replacement / cleaning at its year, the electricity as an
        # equal yearly cost (end of year), discounted to the start of operation; 0 = undiscounted sums
        'discount_rate': 0.07,
        # 'Pilot' | 'FOAK' | 'NOAK' (thermal/cost_scenarios.py) overrides the cost inputs it lists, on top
        # of these and the notebook inputs; None = the inputs as written
        'cost_scenario': None,
    },
    # mode 'lifetime_cost': capex + energy lost at elec_price, optional floor rte_min (0 = none).
    # mode 'min_capex': capex + O&M opex only, net RTE >= rte_target; the batch trims the optimum to RTE in
    # [rte_target, rte_target + rte_tol] at detailed settings (rte_tol 0.001 = 0.1 percentage point).
    # mode 'max_rte': the highest net RTE (a very weak capex weight, MAX_RTE_CAPEX_W); no RTE floor
    # standing_max: cap on the standing loss (insulation + heater leads), % of the stored heat per day (None = no
    # cap); RTE leaves those losses out, so the min_capex / max_rte modes need it to size insulation and leads
    'objective': {'mode': 'lifetime_cost', 'rte_min': 0.0, 'rte_target': None, 'rte_tol': 0.001,
                  'standing_max': None},
    # case overrides: applied after the cost scenario (so they win over it), e.g. {'costs': {'cell_per_cm2': 0.5}}
    'overrides': {},
    # Storage medium (not in the defaults, read with .get, so earlier runs' inputs stay the same):
    #   opt['storage'] = {'material': 'carbon_block' (default, the solid block; old name 'graphite') | 'petcoke_25mm' |
    #   'petcoke_mix' | 'iso_graphite'}
    #   (thermal/bed.py; usually a batch case's overrides). A petcoke bed is priced at opt['costs']
    #   ['petcoke_per_kg'] (default bed.PRICE_PER_KG, $0.25/kg, every scenario) and gets iso-graphite cavity-wall
    #   plates sized per design (bed.wall_design; costed at the iso graphite price, as the columns and heaters).
    # TPV cells (thermal/cells.py). efficiency: a number = that flat efficiency (no temperature or flux
    # dependence; wins over case). case: None / 'fit' = the quadratic fit in the emitter (liner) temperature with
    # the flux derate (properties.panel_efficiency), on the YAML cell table; '2J_opt' / '3J_opt' = bandgap-
    # optimized 2- / 3-junction cells designed for the design's emitter temperature: design_T_C [C], None = the
    # liner inner face at the design's target flux; '2J_SS' = 2-junction tandem on Sylvia Spruytte's model (lookup
    # table; table: another table file, None = data/ss_tandem_2J.npz; dEg [eV] = its bottom-gap offset, -0.40..0, or
    # the optional design variable cell_dEg; '2J_SS_bull' = '2J_SS', '2J_SS_bear' = her v4 model). Set by the cost
    # scenarios: Pilot the fit, FOAK 2J_SS, NOAK 2J_SS_bear (Nate 2026-12-24; 2J_SS from 12-07, 2J_opt / 3J_opt
    # before). Wear applies in every case.
    'cells': {'efficiency': None, 'case': None, 'design_T_C': None, 'dEg': 0.0, 'table': None},
    # powerstick coolant temperature [C] (the YAML powerstick.cooling_temp, in K, when None): set by the cost
    # scenarios (NOAK 40 C, Nate 2026-12-24). The cell efficiency tables do not depend on it (cells at a fixed sink).
    'powerstick': {'cooling_temp_C': None},
    # heater DC supply voltage [V] at full power (tube element sizing, heater current I = P / V for the leads,
    # arcing-clearance heater gap). voltage: None = the YAML heater.voltage; set by the cost scenarios
    # (Pilot 60, FOAK 80, NOAK 100 V). voltage_override: wins over both and over heater_V (heater supply
    # voltage study). voltage_var: True = the voltage is the design variable heater_V (HEATER_V_VAR, added by
    # build_opt; Nate 2026-12-22), the voltage above then only fills in designs logged without it.
    'heater': {'voltage': None, 'voltage_override': None, 'voltage_var': True,
               # element: None = the YAML heater.type ('tube' when absent); 'tube' = one tube (legs: the YAML's);
               # 'hairpin' = two tube legs joined at the bottom by a CFC bus bar, in a rectangular cavity, supply
               # center-tapped to the grounded block (thermal/heater.py; Nate 2026-12-24). hairpin: overrides of
               # heater.HAIRPIN_DEFAULTS (bus bar CFC resistivity, density, min side, surface power ratio)
               'type': None, 'hairpin': {}},
    'costs': {
        'cell_per_cm2': 1.0,      # $/cm2 of cell-covered powerstick face (incl. at replacement)
        'stick_per_m': 100.0,     # $/m of stick length
        'stick_fixed': 2000.0,    # $/stick
        # iso-molded graphite $/kg: the tank support-column graphite and the heater graphite; None ->
        # the YAML tank.costs column_graphite_per_kg (central)
        'iso_graphite_per_kg': None,
        # heater: heater_fixed (element machining, terminals, assembly, install) + element graphite (cross-
        # section x (H_block + t_top) x heater.density) x heater_graphite_per_kg, per heater
        'heater_fixed': 0.0,               # $/heater
        'heater_graphite_per_kg': None,    # $/kg; None -> iso_graphite_per_kg
        'charge_electrics_per_kW': 75.0,   # $/kW heater supply (PLACEHOLDER)
        'inverter_per_kW': 100.0,          # $/kW_AC peak (NREL ~$75/kW ex-factory + install)
        'heat_rejection_per_kWth': 125.0,  # $/kW_th dry cooler (IEA SHC Task 48: $61-134, 2014)
        'bare_clean_per_stick': 0.0,       # $/stick per bare-area cleaning (tracked; cost TBD)
        'interconnect_per_kW': 150.0,      # $/kW grid connection, sized on max(peak charge, peak output) AC
                                           #   (LBNL: completed storage projects avg ~$151/kW) PLACEHOLDER
        # liner: grafoil walls (4 x side x L) + CFC floor (side^2 x floor_area_factor: the extra
        # area covers CFC upper features)
        'liner_wall_per_m2': 55.0,         # $/m2 grafoil
        'liner_floor_per_m2': 1000.0,      # $/m2 CFC
        'liner_floor_area_factor': 2.0,
        # CFC $/kg: the hairpin heater's bottom bus bar (US retail CFC plate, Ceramaterials list Dec 2026:
        # PC 70 chopped 6 / 10 / 13 mm and CM 147 woven 6.35 mm plate, $280-310/kg) PLACEHOLDER
        'cfc_per_kg': 300.0,
        # shades: 8 RGF vanes per stick, full block height; one graphite / CFC axle per vane up through
        # the top insulation (t_top + shade_axle_extra) to the drive
        'shade_rgf_per_m3': 15000.0,       # $/m3 rigid graphite felt, machined (PLACEHOLDER)
        'shade_axle_per_m': 300.0,         # $/m graphite / CFC axle (PLACEHOLDER)
        'shade_axle_extra': 0.5,           # m axle above the top insulation to the drive
        'shade_drive': 'linkage',          # 'linkage': 1 motor + linkage per stick | 'per_vane': 1 motor per vane
        'shade_motor': 1500.0,             # $/motor incl. driver (PLACEHOLDER)
        'shade_linkage': 2000.0,           # $/stick linkage, 'linkage' drive (PLACEHOLDER)
    },
    # central values replacing the YAML tank.costs rates for every design (scalar $ per unit;
    # keys of tank.TANK_DEFAULTS['costs']); empty = the YAML values
    'tank_costs': {},
    'parasitics': {
        # dry cooler fans + coolant pumps, kW_e per kW_th rejected (DIN V 18599 seasonal
        # default for dry heat rejection 0.045; energy class E ~0.033). Floor-cooling fans
        # come from the tank model (pressure drop x flow / fan efficiency), run all cycle.
        'heat_rejection_kWe_per_kWth': 0.03,
    },
    'deposition': {
        # where carbon deposits on the stick: 'all' (cells and bare area, default) | 'bare' (none on the cells:
        # no cell wear, no replacements; the bare area still darkens and is cleaned) | 'none' (no deposit on
        # the stick at all: no wear, replacements or cleanings)
        'surfaces': 'all',
        # 'film' (thin-film optics fits, thermal/deposit_optics.py; Nate 2026-12-30) | 'linear' (before: cells dead at
        # d_dead_nm, bare / inactive emissivity rising linearly to emis_end; with cell_replace_D / bare_clean_D)
        'model': 'film',
        # film: deposits in nm of a 2.0 g/cm3 carbon film (the rate model's graphite-density nm x 0.93)
        'cell_replace_nm': 1.0,   # replace cells when their deposit reaches this
        'bare_clean_nm': 0.1,     # clean the bare area (gold; the gas directors with the curtain on) at this
        'cell_front': 'coated',   # 'coated' (anti-reflection coated cells) | 'uncoated'
        'optical_factor': 1.0,    # multiplier on the deposit in the optics (amorphous carbon 1; graphite-like ~4)
        'rate_factor': 1.0,       # multiplier on the rate model's deposit (sensitivity)
        'tandem_factor': 1.1,     # f_dep x this for 2- and 3-junction cells (series current follows the worse junction)
        # linear (deposition.model 'linear' only)
        'd_dead_nm': 10.0,        # D = deposit / d_dead (cells dead at 10 nm)
        'emis_end': 0.7,          # bare / inactive emissivity at D = 1 (carbon near room T, constant)
        'cell_replace_D': 0.1,    # replace cells at this D
        'bare_clean_D': 0.01,     # clean bare areas (reset their emissivity) at this D
    },
    'flux_band_tol': 0.005,       # |flux / target - 1| within this counts as "at target"
    # shade-open sizing: converged when the shades open within tol_T [K] of T_min and
    # tol_t (fraction) of the duration; first guess T_min = T_max - swing_guess. The energy
    # target counts as met within tol_t.
    'sizing': {'tol_T': 3.0, 'tol_t': 0.01, 'max_iter': 6, 'swing_guess': 500.0,
               # optimizer runs: start the shade-open sizing from the swing and volume factor of the nearest
               # design already sized in the run (or the seed runs), if within warm_dist (normalized design
               # variables, Euclidean); fewer sizing discharges, same converged result within tol_T / tol_t
               'warm_start': True, 'warm_dist': 0.25},
    'geometry': {
        'ps_liner_gap': 0.02,     # m min clearance powerstick -> liner, each side
        # min radial clearance heater -> cavity wall: None -> the larger of the mechanical clearance heater_gap_mech
        #   and the arc clearance of the heater voltage V / heater_arc_V_per_in; a number [m] -> that fixed gap
        'heater_min_gap': None,
        # V/in arcing breakdown across the heater gap. 1000 = arcing effectively off (Nate 2026-12-22, to find
        #   the best voltage without it; was 7.5: 60 V -> 8 in)
        'heater_arc_V_per_in': 1000.0,
        'heater_gap_mech': 0.025,          # m mechanical clearance (expansion, bow, install; Nate 2026-12-22)
        'H_max': 14.0,            # m block height upper bound
        'min_lower_zone': 0.25,   # m block always this much taller than the stick: a floor below the stick,
                                  #   liner bottom + RGF pad and radiation through the lower zone are always modeled
        'T_cap_C': 2500.0,        # C block T_max cap (heater max 2600 C)
        'T_min_floor_C': 1400.0,  # C lowest allowed T_min (constraint; T_min is a sizing output)
        'min_wall': 0.30,         # m min carbon block wall between neighboring cavities (constraint);
                                  #   stick cavities turned 45 deg to the checkerboard grid
        'swing_min': 200.0, 'swing_max': 1000.0,   # C allowed swing (constraint)
    },
    'limits': {'D_tank_max': 80.0, 'H_tank_max': 30.0},
    # stick / heater pattern (thermal/layout.py): 'checkerboard' | 'hex6' | 'honeycomb' | 'hex3'. Every stick
    # fully surrounded by heaters (perimeter heaters); below 20 sticks only the feasible (Tier A) counts
    'layout': {'pattern': 'checkerboard'},
    # heater current leads through the top insulation (thermal/heater_leads.py). table: path of a lead
    # table (HL.build_lead_table) -> every design gets its leads' cost and losses interpolated from it
    # at its heater current, t_top and block T_max, and the element graphite covers the block height
    # only (the leads replace the length through the roof). None -> leads not modeled (the element
    # runs on through the top insulation, as before).
    'leads': {'table': None, 'n_per_heater': 2},
    # screening fidelity (sensitivity study 2026-11-25, p87 pilot designs vs DETAILED: capex + energy within
    # 0.6% mean / 1.4% max, RTE 0.1 pts, 0.44x the time of dz 0.5 / 4096 rays / Newton 1e-9)
    'fidelity': {'dz': 1.0, 'nrad': 5, 'dt_scale': 2.0, 'vane_rays': 2 ** 11, 'heater_ar_tol': 0.03,
                 'newton_tol': 1e-7},
}

# name, lower, upper, integer, description
DESIGN_VARS = [
    ('liner_side', 0.20, 0.60, False, 'liner side length [m]'),
    ('ps_frac', 0.0, 1.0, False, 'powerstick side: 0.10 m + frac x (room in liner - 0.10)'),
    ('L', 3.0, 6.0, False, 'stick length [m]'),
    ('H_frac', 0.0, 1.0, False, 'block height: L + dz_min + frac x (H_max - L - dz_min)'),
    ('avg_flux', 5.0, 20.0, False, 'cell flux target [W_t/cm2 absorbed heat] (continuous)'),
    ('shade_8th', 2, 48, True, 'shade thickness i x 1/8 in (1/4 - 6 in)'),
    ('t_side', 0.5, 3.0, False, 'tank side insulation [m]'),
    ('t_top', 0.5, 3.0, False, 'tank top insulation [m]'),
    ('L_bot', 2.0, 4.0, False, 'bottom stack under the hot zone (support columns + Thermax) [m]'),
    ('T_max_C', 1800.0, 2500.0, False, 'block T_max [C] (capped at geometry.T_cap_C); T_min from shade-open sizing'),
]
VAR_NAMES = [v[0] for v in DESIGN_VARS]
BOUNDS = [(v[1], v[2]) for v in DESIGN_VARS]
INTEGRALITY = np.array([v[3] for v in DESIGN_VARS])
OPT_DEFAULTS['design_vars'] = [list(v) for v in DESIGN_VARS]
# Optional design variable (min_capex and max_rte modes, added by build_opt when not listed): the heater-lead loss weight
# [$/MWh]. Not an electricity price: each lead-table point holds the leads that minimize lead capex + w x
# lifetime lead energy lost for a grid of w (heater_leads.LEAD_W_GRID), i.e. the range from the cheapest,
# lossy lead (w = 0) to low-loss ones; the optimizer picks w with the rest of the design, so the leads
# are the cheapest that, with the rest of the plant, meet the RTE target.
LEAD_W_VAR = ('lead_w', 0.0, 400.0, False, 'heater lead loss weight [$/MWh] (lead table capex vs loss range)')
# Optional design variable, off unless listed in design_vars (Nate decides when): the 2J_SS cells' bottom-gap offset
# [eV] below the efficiency optimum (more power per cm2 at some efficiency; cells.case '2J_SS' only)
CELL_DEG_VAR = ('cell_dEg', -0.40, 0.0, False, '2J_SS cell bottom-gap offset [eV] (0 = most efficient)')
# Optional design variable (added by build_opt when opt heater.voltage_var, the default; Nate 2026-12-22): the heater
# DC supply voltage [V]. It sets the current I = P / V (leads), the tube element and the arc clearance
HEATER_V_VAR = ('heater_V', 60.0, 1000.0, False, 'heater DC supply voltage [V]')
# Optional design variable, off unless listed in design_vars (2026-12-22): the heater -> cavity wall gap [m] the heater
# search starts from (never below the mechanical / arc clearance, heater_gap). The search puts the cavity at its minimum
# and cuts the power; with arcing off that minimum is tight, the wall runs hot and the power stays high, so the
# optimizer trades a wider gap (more cavity) against heater power with this
HEATER_GAP_VAR = ('heater_gap', 0.025, 0.6, False, 'heater -> cavity wall gap [m] (at least the min clearance)')
OPTIONAL_VARS = ('lead_w', 'cell_dEg', 'heater_V', 'heater_gap')


def design_vars(opt):
    """The run's optimized variables: opt['design_vars'] (the notebook inputs cell), else
    DESIGN_VARS. Names must be exactly VAR_NAMES (any order) plus optionally OPTIONAL_VARS; bounds can
    change. -> list of (name, lo, hi, integer, description)."""
    dv = [tuple(v) for v in ((opt or {}).get('design_vars') or DESIGN_VARS)]
    names = [v[0] for v in dv]
    if sorted(n for n in names if n not in OPTIONAL_VARS) != sorted(VAR_NAMES) or len(set(names)) != len(names):
        raise ValueError(f"design_vars must name each of {VAR_NAMES} once (optionally {list(OPTIONAL_VARS)}), "
                         f"got {names}")
    for name, lo, hi, *_ in dv:
        if not lo <= hi:
            raise ValueError(f"design_vars {name}: lower {lo} must not be above upper {hi}")
    return dv


def var_bounds(opt):
    """[(lo, hi)] of every design variable (lo == hi: pinned at that value, not searched)."""
    return [(float(v[1]), float(v[2])) for v in design_vars(opt)]


def var_integrality(opt):
    return np.array([bool(v[3]) for v in design_vars(opt)])


def free_mask(opt):
    """True for the searched design variables, False for pinned ones (lower bound == upper bound)."""
    return np.array([hi > lo for lo, hi in var_bounds(opt)])


def _span(lo, hi):
    """Bound widths for normalizing x (1 for pinned variables)."""
    return np.where(np.asarray(hi) > np.asarray(lo), np.asarray(hi) - np.asarray(lo), 1.0)


def _unit(x, opt):
    """x normalized to this run's bounds (0..1), pinned variables 0: warm-start distances are measured over
    the searched variables only (a seed run's design at another value of a pinned variable still counts)."""
    lo, hi = np.array(var_bounds(opt)).T
    return np.where(free_mask(opt), (np.asarray(x, float) - lo) / _span(lo, hi), 0.0)


def pinned(opt):
    """opt['pinned']: a run whose sizing and heater are fixed instead of searched, e.g. a Pilot plant built
    from the NOAK optimum (thermal/matched.py): dict(label, source_run, sizing=dict(T_min_C, volume_factor),
    heater=dict(P_heater, area_ratio)); {} = a normal run."""
    return (opt or {}).get('pinned') or {}


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


def _flat(d, pre=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def scenario_name(opt):
    """Active cost scenario ('pilot' / 'foak' / 'noak') or None."""
    from .cost_scenarios import SCENARIOS
    sc = ((opt or {}).get('economics') or {}).get('cost_scenario')
    if sc in (None, '', False) or str(sc).lower() == 'none':
        return None
    sc = str(sc).lower()
    if sc not in SCENARIOS:
        raise ValueError(f"economics.cost_scenario must be one of {sorted(SCENARIOS)} (any case) or None, not {sc!r}")
    return sc


def apply_scenario(opt, given=None):
    """opt with the active cost scenario's values on top (idempotent). opt['_sources']
    records, per dotted key, 'inputs' (given, e.g. the notebook inputs cell) or 'scenario X'."""
    from .cost_scenarios import SCENARIOS
    sc = scenario_name(opt)
    src = dict(opt.get('_sources') or {})
    if given is not None:
        src.update({k: 'inputs' for k in _flat(given)})
    out = merge(opt, SCENARIOS[sc]) if sc else copy.deepcopy(opt)
    if sc:
        src.update({k: f"scenario {sc.upper()}" for k in _flat(SCENARIOS[sc])})
    ov = opt.get('overrides') or {}
    if ov:                                       # case overrides win over the scenario
        out = merge(out, ov)
        out['overrides'] = copy.deepcopy(ov)
        src.update({k: 'case override' for k in _flat(ov)})
    out['_sources'] = src
    return out


def objective_mode(opt):
    """'lifetime_cost' (capex + opex), 'min_capex' (capex + O&M opex at an RTE target) or 'max_rte'
    (the highest net RTE, capex as a tie-breaker)."""
    m = str(((opt or {}).get('objective') or {}).get('mode') or 'lifetime_cost').lower()
    if m not in OBJECTIVE_MODES:
        raise ValueError(f"objective.mode must be one of {OBJECTIVE_MODES}, not {m!r}")
    return m


def capex_modes(opt):
    """True for the modes without an electricity price ('min_capex', 'max_rte'): lead table with the
    loss-weight axis and the lead_w design variable."""
    return objective_mode(opt) in ('min_capex', 'max_rte')


def rte_floor(opt):
    """The net RTE a design must reach: rte_target (min_capex mode), none (max_rte) or rte_min (0 = none)."""
    ob = (opt or {}).get('objective') or {}
    m = objective_mode(opt)
    if m == 'min_capex':
        return float(ob.get('rte_target') or 0.0)
    if m == 'max_rte':
        return 0.0
    return float(ob.get('rte_min') or 0.0)


def obj_cost(r):
    """The cost of a design by its run's mode: obj_cost (lifetime cost = capex + opex, or capex + O&M opex in
    the min_capex and max_rte modes), lifetime_cost for older records."""
    v = r.get('obj_cost')
    return r.get('lifetime_cost') if v is None else v


def obj_rank(r):
    """What designs are ranked by (lower = better) in their run's mode: obj_cost; 'max_rte' records:
    100 x (1 - RTE) + MAX_RTE_CAPEX_W x (capex + O&M opex) (RTE points; $1000M = 1 point), scaled by 1e6 so it
    sorts like a cost."""
    if r.get('objective_mode') == 'max_rte' and r.get('RTE') is not None:
        return 1e6 * (100.0 * (1.0 - r['RTE']) + MAX_RTE_CAPEX_W * float(r.get('capex_total') or 0.0))
    return obj_cost(r)


def with_lead_w(opt, lo=None, hi=None):
    """opt with the lead_w design variable (LEAD_W_VAR) added if missing, bounds lo / hi if given
    (lo == hi pins it, e.g. when the heater leads are not modeled)."""
    dv = [list(v) for v in design_vars(opt)]
    row = next((v for v in dv if v[0] == 'lead_w'), None)
    if row is None:
        row = list(LEAD_W_VAR)
        dv.append(row)
    if lo is not None:
        row[1] = float(lo)
    if hi is not None:
        row[2] = float(hi)
    return merge(opt, {'design_vars': dv})


def build_opt(inputs):
    """Optimizer inputs for a run: OPT_DEFAULTS < `inputs` (the notebook inputs cell) < the
    cost scenario named in inputs['economics']['cost_scenario'] < inputs['overrides']. Checks
    design_vars, the objective and the tank_costs keys; the min_capex and max_rte modes add the lead_w variable,
    heater.voltage_var (default) the heater_V variable (not with a voltage_override)."""
    opt = apply_scenario(merge(OPT_DEFAULTS, inputs), given=inputs)
    design_vars(opt)
    if objective_mode(opt) == 'min_capex':
        t = (opt.get('objective') or {}).get('rte_target')
        if t is None or not 0.0 <= float(t) < 1.0:
            raise ValueError(f"objective.mode 'min_capex' needs objective.rte_target as a fraction (e.g. 0.30), got {t!r}")
    if capex_modes(opt) and 'lead_w' not in [v[0] for v in design_vars(opt)]:
        opt = with_lead_w(opt)
    h = opt.get('heater') or {}
    if h.get('voltage_var') and not h.get('voltage_override') and             'heater_V' not in [v[0] for v in design_vars(opt)]:
        opt = merge(opt, {'design_vars': [list(v) for v in design_vars(opt)] + [list(HEATER_V_VAR)]})
    bad = set(opt.get('tank_costs') or {}) - set(tk.TANK_DEFAULTS['costs'])
    if bad:
        raise KeyError(f"tank_costs: unknown keys {sorted(bad)} (see tank.TANK_DEFAULTS['costs'])")
    return opt


def _central(v):
    """Central value of a YAML [low, central, high] cost triple (or a scalar)."""
    return float(np.broadcast_to(np.asarray(v, float), (3,))[1])


def _with_central(old, v):
    """Triple `old` with its central value set to v (low / high widened to include it)."""
    if isinstance(old, (list, tuple)) and len(old) == 3:
        return [min(float(old[0]), v), float(v), max(float(old[2]), v)]
    return float(v)


def apply_tank_costs(cfg_tank, opt):
    """YAML tank section with the optimizer's cost inputs: tank_costs (central values),
    costs.iso_graphite_per_kg -> column_graphite_per_kg, and the economics the tank model
    reports lost heat with (elec_price, heater_eff = eta_in)."""
    c = cfg_tank.setdefault('costs', {})
    over = dict(opt.get('tank_costs') or {})
    iso = (opt.get('costs') or {}).get('iso_graphite_per_kg')
    if iso is not None:
        over['column_graphite_per_kg'] = iso
    if storage_name(opt) == 'iso_graphite':          # iso graphite block: the iso graphite (column) price
        over['storage_graphite_per_kg'] = over.get('column_graphite_per_kg') or _central(
            c.get('column_graphite_per_kg', tk.TANK_DEFAULTS['costs']['column_graphite_per_kg']))
    elif storage_name(opt) != BASE_STORAGE:          # petcoke bed: its price on the storage-medium line
        over['storage_graphite_per_kg'] = petcoke_price(opt)
    for k, v in over.items():
        if v is None:
            continue
        if k not in tk.TANK_DEFAULTS['costs']:
            raise KeyError(f"tank_costs: unknown key {k!r}")
        c[k] = _with_central(c.get(k, tk.TANK_DEFAULTS['costs'][k]), float(v))
    eco = opt.get('economics') or {}
    cfg_tank['economics'] = dict(cfg_tank.get('economics') or {}, elec_price=eco.get('elec_price', 87.0),
                                 heater_eff=eco.get('eta_in', 0.9))
    return cfg_tank


def storage_name(opt):
    """The run's storage medium: opt['storage']['material'] (default 'carbon_block', the solid block; the old name
    'graphite' is accepted)."""
    from .properties import STORAGE_MATERIALS, storage_key
    name = storage_key(((opt or {}).get('storage') or {}).get('material'))
    if name not in STORAGE_MATERIALS:
        raise ValueError(f"storage.material must be one of {STORAGE_MATERIALS}, not {name!r}")
    return name


def petcoke_price(opt):
    """Petcoke $/kg: opt['costs']['petcoke_per_kg'], default bed.PRICE_PER_KG."""
    from .bed import PRICE_PER_KG
    v = ((opt or {}).get('costs') or {}).get('petcoke_per_kg')
    return float(PRICE_PER_KG if v is None else v)


def with_walls(st, m, r_cav, counts, cfg, el=None):
    """A particulate bed's cavity-wall plates for the plant (thermal/bed.py wall_design): Janssen pressure with
    the real wall perimeter (stick cavities + N_h / N_ps heater cavities per stick), plate thicknesses for the
    stick and heater cavity sides, then the stick inputs with the plates' plan areas (layout spacing, bed
    volume, plate mass). -> (StickInputs, wall dict or None for the carbon block)."""
    mat = m.storage.mat
    if not mat.bulk:
        return st, None
    from . import bed as BED
    col = dict(tk.TANK_DEFAULTS['columns'], **((cfg.get('tank') or {}).get('columns') or {}))
    S = math.pi * m.r_in / 2
    cav = heater_cavity(el, r_cav) if el else dict(a=math.pi * r_cav / 2, b=math.pi * r_cav / 2)
    S_h = cav['a']              # the plate span: the long side (a hairpin's rectangle taken as a square of it)
    w = BED.wall_design(float(mat.rho(m.T_max)), float(m.H_block), st.T_max, S, S_h, m.r_in, m.r_out,
                        counts[1] / counts[0], col, wall=(cfg.get('storage') or {}).get('wall'))
    A_h_out = (cav['a'] + 2 * w['t_h']) * (cav['b'] + 2 * w['t_h'])
    st = dataclasses.replace(st, A_hcav_default=A_h_out, wall_t=w['t_s'], wall_A_h=A_h_out - cav['a'] * cav['b'],
                             wall_rho=w['rho'])
    return st, w


# --------------------------------------------------------------------------
# Design vector <-> physical design
# --------------------------------------------------------------------------
def decode(x, opt):
    """x (DESIGN_VARS order) -> physical design dict."""
    g = opt['geometry']
    v = dict(zip([dv[0] for dv in design_vars(opt)], np.asarray(x, float)))
    liner = v['liner_side']
    ps_hi = min(0.40, liner - 2 * g['ps_liner_gap'])
    ps = 0.10 + v['ps_frac'] * max(ps_hi - 0.10, 0.0)
    L = v['L']
    dz0 = g.get('min_lower_zone', 0.25)           # always a lower zone (floor, liner bottom, pad)
    H = L + dz0 + v['H_frac'] * max(g['H_max'] - L - dz0, 0.0)
    flux = float(v['avg_flux'])
    shade_t = int(round(v['shade_8th'])) * INCH / 8
    d = dict(liner_side=liner, ps_side=ps, L=L, H_block=H, avg_flux=flux, shade_thickness=shade_t,
             t_side=v['t_side'], t_top=v['t_top'], L_bot=v['L_bot'], T_max_C=min(v['T_max_C'], g['T_cap_C']))
    if 'lead_w' in v:
        d['lead_w'] = float(v['lead_w'])
    if 'cell_dEg' in v:
        d['cell_dEg'] = float(v['cell_dEg'])
    if 'heater_V' in v:
        d['heater_V'] = float(v['heater_V'])
    if 'heater_gap' in v:
        d['heater_gap'] = float(v['heater_gap'])
    return d


def encode(design, opt):
    """Physical design dict -> x (inverse of decode, clipped to the bounds)."""
    g = opt['geometry']
    liner, L = design['liner_side'], design['L']
    ps_hi = min(0.40, liner - 2 * g['ps_liner_gap'])
    v = dict(liner_side=liner, ps_frac=(design['ps_side'] - 0.10) / max(ps_hi - 0.10, 1e-9), L=L,
             H_frac=(design['H_block'] - L - g.get('min_lower_zone', 0.25))
             / max(g['H_max'] - L - g.get('min_lower_zone', 0.25), 1e-9), avg_flux=design['avg_flux'],
             shade_8th=round(design['shade_thickness'] / (INCH / 8)), t_side=design['t_side'],
             t_top=design['t_top'], L_bot=design.get('L_bot', 2.0), T_max_C=design['T_max_C'])
    dv = design_vars(opt)
    if any(d[0] == 'lead_w' for d in dv):    # older designs (no lead_w): the middle of its bounds
        lo_w, hi_w = next((d[1], d[2]) for d in dv if d[0] == 'lead_w')
        v['lead_w'] = design.get('lead_w', 0.5 * (lo_w + hi_w))
    if any(d[0] == 'cell_dEg' for d in dv):  # designs without it: the run's cells.dEg (0 = most efficient)
        v['cell_dEg'] = design.get('cell_dEg', float((opt.get('cells') or {}).get('dEg') or 0.0))
    if any(d[0] == 'heater_V' for d in dv):  # designs without it: the run's supply voltage, else mid-bounds
        lo_v, hi_v = next((d[1], d[2]) for d in dv if d[0] == 'heater_V')
        v['heater_V'] = design.get('heater_V') or supply_voltage({}, opt) or 0.5 * (lo_v + hi_v)
    if any(d[0] == 'heater_gap' for d in dv):  # designs without it: its lower bound (the minimum-gap rule)
        v['heater_gap'] = design.get('heater_gap', next(d[1] for d in dv if d[0] == 'heater_gap'))
    return np.clip(np.array([v[d[0]] for d in dv], float), [d[1] for d in dv], [d[2] for d in dv])


def design_from_cfg(cfg):
    """The design currently in a model YAML (for a baseline / starting point); None when the YAML holds
    no design (the optimizer YAML: the design variables are set per design by design_cfg)."""
    s, p, sh, t = cfg.get('storage') or {}, cfg['powerstick'], cfg.get('shade', {}), cfg.get('tank', {})
    if any(s.get(k) is None for k in ('L', 'avg_flux', 'T_min', 'block_temp_range')) or \
            any(p.get(k) is None for k in ('liner_side_len', 'side_len')):
        return None
    L = float(s['L'])
    return dict(liner_side=p['liner_side_len'], ps_side=p['side_len'], L=L,
                H_block=float(s.get('block_height') or L), avg_flux=float(s['avg_flux']),
                shade_thickness=float(sh.get('thickness', 0.0254)), t_side=float(t.get('t_side', 1.0)),
                t_top=float(t.get('t_top', 1.0)), L_bot=float(t.get('L_bot', 2.0)),
                T_max_C=float(s['T_min']) - C2K + float(s['block_temp_range']),
                T_min_guess_C=float(s['T_min']) - C2K)


def supply_voltage(cfg, opt):
    """Heater supply voltage [V] of a run: opt heater.voltage_override, else a design's own voltage (config
    heater.voltage_design, set by design_cfg from heater_V), else opt heater.voltage (cost scenario), else the YAML
    heater.voltage (None if none is given)."""
    h = (opt or {}).get('heater') or {}
    hc = (cfg or {}).get('heater') or {}
    # voltage_design: a design's own heater_V (design_cfg), kept when the design's config goes through case_cfg
    # again (cycle.run_cycle on cycle_setup's config); before 2026-12-24 the full-cycle check fell back to the
    # scenario voltage here
    for v in (h.get('voltage_override'), hc.get('voltage_design'), h.get('voltage'), hc.get('voltage')):
        if v:
            return float(v)
    return None


def case_cfg(base_cfg, opt):
    """base_cfg (deep copy) with the run's optimizer-input overrides of YAML physics applied: the heater
    supply voltage (supply_voltage), the powerstick coolant temperature (powerstick.cooling_temp_C).
    Sensitivity runner (2026-12-25): opt['yaml_overrides'] (a nested dict of YAML settings) is merged on first
    (dicts merge, lists replace), and opt['properties'] (material property overrides: storage_rho / storage_cp /
    storage_k / thermax_k_mult) is applied to thermal.properties in this process (it resets to the code
    defaults when absent). Both travel inside opt, so they reach the spawned pool workers."""
    from . import properties as _props
    _props.apply_overrides((opt or {}).get('properties'))
    yo = (opt or {}).get('yaml_overrides')
    cfg = merge(base_cfg, yo) if yo else copy.deepcopy(base_cfg)
    V = supply_voltage(cfg, opt)
    if V:
        cfg.setdefault('heater', {})['voltage'] = V
    T_cool = ((opt or {}).get('powerstick') or {}).get('cooling_temp_C')
    if T_cool is not None:
        cfg.setdefault('powerstick', {})['cooling_temp'] = float(T_cool) + C2K
    gc = (opt or {}).get('gas_curtain')          # gas director (thermal/gas_curtain.py): the run's overrides
    if gc:
        cfg['gas_curtain'] = merge(cfg.get('gas_curtain') or {}, gc)
    return cfg


def cell_design_info(m, r):
    """Cells of a sized design (bandgap-designed cases): dict(case, T_design_C, Eg_eV, Et_eV, lam_g_um, dEg, label,
    T_liner_plateau_C = [min, max] liner inner-face temperature while the shades regulate) or None."""
    ci = getattr(m, 'cells', None)
    if not ci:
        return None
    out = dict(case=ci['case'], T_design_C=ci['T_design_K'] - C2K, Eg_eV=ci['Eg_eV'], lam_g_um=ci['lam_g_um'],
               dEg=ci.get('dEg', 0.0), Et_eV=ci.get('Et_eV'), label=ci.get('label'), source=ci.get('source'))
    try:
        fs, on = np.asarray(r['f_shade'], float), np.asarray(r['ps_active'], bool)
        TL = np.asarray(r['T_liner'], float)[:len(fs)]
        reg = on[:len(TL)] & (fs[:len(TL)] > m.f_shade_min + 1e-6) & (fs[:len(TL)] < m.f_shade_max - 1e-6)
        if reg.any():
            out['T_liner_plateau_C'] = [float(TL[reg].min() - C2K), float(TL[reg].max() - C2K)]
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return out


def set_cells(cfg, opt):
    """Put the run's TPV cell model (opt['cells'], set by the cost scenario) into cfg['powerstick'] (in place)."""
    cl = opt.get('cells') or {}
    p = cfg['powerstick']
    p['cell_efficiency'] = cl.get('efficiency')          # a number: flat efficiency (wins over the case)
    p['cell_case'] = cl.get('case')                      # None = the quadratic fit; '2J_opt' / '3J_opt' / '2J_SS'
    p['cell_design_T'] = None if cl.get('design_T_C') is None else float(cl['design_T_C']) + C2K
    p['cell_dEg'] = float(cl.get('dEg') or 0.0)          # 2J_SS bottom-gap offset [eV]
    p['cell_table'] = cl.get('table')                    # 2J_SS table file (None: data/ss_tandem_2J.npz)
    return cfg


def design_cfg(base_cfg, d, opt):
    """Model config for a physical design (inputs from base_cfg and opt)."""
    f = opt['fidelity']
    cfg = case_cfg(base_cfg, opt)
    cfg['end_time'] = max(float(cfg.get('end_time') or 0.0), 4 * opt['duration_hr'] * 3600)   # run to the T_min cutoff
    s, p = cfg.setdefault('storage', {}), cfg['powerstick']
    s['L'], s['block_height'] = d['L'], d['H_block']
    if cfg['heater'].get('max_power_per_m') is None:      # cap = max_power_per_m x block height
        raise KeyError("YAML heater.max_power_per_m is missing: run the YAML cell of tinless system model.ipynb")
    cfg['heater'].pop('max_power', None)
    s['avg_flux'], s['duration_hr'] = d['avg_flux'], opt['duration_hr']
    if storage_name(opt) != BASE_STORAGE:                # storage medium (default: the YAML's, the carbon block)
        s['material'] = storage_name(opt)
    g = opt['geometry']
    T_lo = d.get('T_min_guess_C', d['T_max_C'] - opt['sizing']['swing_guess'])   # sizing start
    T_lo = min(max(T_lo, d['T_max_C'] - g['swing_max']), d['T_max_C'] - g['swing_min'])
    s['T_min'], s['block_temp_range'] = T_lo + C2K, d['T_max_C'] - T_lo
    s['volume_factor'] = float(d.get('volume_factor_guess', 1.0) or 1.0)   # sizing start (warm start)
    s['num_ax_segments'] = max(10, int(round(d['H_block'] / f['dz'])))
    s['num_rad_segments'] = f['nrad']
    p['liner_side_len'], p['side_len'] = d['liner_side'], d['ps_side']
    set_cells(cfg, opt)
    if d.get('heater_V') and not (opt.get('heater') or {}).get('voltage_override'):
        cfg['heater']['voltage'] = float(d['heater_V'])   # design variable (the voltage study's override wins)
        cfg['heater']['voltage_design'] = float(d['heater_V'])   # kept by case_cfg (full-cycle check)
    if d.get('heater_gap') is not None:
        cfg['heater']['gap'] = float(d['heater_gap'])     # design variable: the heater search's minimum gap
    cfg['heater']['type'] = heater_type(opt, cfg)
    if cfg['heater']['type'] == 'hairpin':               # leg clearance at V, lead diameters at this t_top / T_max
        hp = dict(cfg['heater'].get('hairpin') or {}, **((opt.get('heater') or {}).get('hairpin') or {}))
        hp['leg_clearance'] = leg_clearance(opt, cfg)
        hp['lead_D'] = lead_D_table(opt, d['t_top'], d['T_max_C'], w=d.get('lead_w'))
        cfg['heater']['hairpin'] = hp
    if d.get('cell_dEg') is not None:                    # optional design variable (2J_SS bottom-gap offset)
        p['cell_dEg'] = float(d['cell_dEg'])
    cfg.setdefault('shade', {})['thickness'] = d['shade_thickness']
    rad = cfg.setdefault('radiation', {})
    rad['vane_rays'] = f['vane_rays']
    rad['newton_tol'] = f.get('newton_tol', 1e-9)
    rad['vf_cache_dir'] = None                 # every design is a new geometry
    t = cfg.setdefault('tank', {})
    t['t_side'], t['t_top'] = d['t_side'], d['t_top']
    if 'L_bot' in d:                           # older logged designs have no L_bot: YAML value
        t['L_bot'] = d['L_bot']
    t['P_rated'], t['duration_hr'] = opt['P_rated'], opt['duration_hr']
    # the design's own pattern (a record of a multi-pattern run carries it), else the run's (first) pattern
    t['layout'] = d.get('layout') or layout_patterns(opt)[0]
    t['block_axial_losses'] = True
    apply_tank_costs(t, opt)                   # cost rates from the optimizer inputs / scenario
    return cfg


DEPOSITION_SURFACES = ('all', 'bare', 'none')


def deposition_surfaces(opt):
    """Where carbon deposits on the stick (opt['deposition']['surfaces']): 'all' (cells and bare area),
    'bare' (none on the cells) or 'none' (none on the stick)."""
    v = str(((opt or {}).get('deposition') or {}).get('surfaces') or 'all').lower()
    if v not in DEPOSITION_SURFACES:
        raise ValueError(f"deposition.surfaces must be one of {DEPOSITION_SURFACES}, not {v!r}")
    return v


def deposition_model(opt):
    """'film' (thin-film deposit optics, thermal/deposit_optics.py) or 'linear' (the model before 2026-12-30)."""
    v = str(((opt or {}).get('deposition') or {}).get('model') or 'film').lower()
    if v not in ('film', 'linear'):
        raise ValueError(f"deposition.model must be 'film' or 'linear', not {v!r}")
    return v


def deposition_plan(opt, r_f, surf):
    """The per-cycle deposit and maintenance thresholds of a design -> dict(dep_nm per cycle on the bare area,
    d_rep, d_cln [nm, the model's units], model, unit). film: 2.0 g/cm3 film nm (the rate model's carbon x 0.93,
    x rate_factor); linear: the rate model's nm and the D thresholds x d_dead."""
    dep = dict(OPT_DEFAULTS['deposition'], **(opt.get('deposition') or {}))   # older saved opts: new keys filled
    mdl = deposition_model(opt)
    if surf == 'none':
        dep_nm = 0.0
    elif mdl == 'film':
        from .deposit_optics import film_nm
        C = r_f.get('dep_C_nm')
        dep_nm = (film_nm(C, r_f.get('dep_metal_nm', 0.0)) if C is not None
                  else film_nm(r_f.get('dep_total_nm', 0.0))) * float(dep.get('rate_factor', 1.0))
    else:
        dep_nm = float(r_f.get('dep_total_nm', 0.0))
    if mdl == 'film':
        d_rep, d_cln = float(dep['cell_replace_nm']), float(dep['bare_clean_nm'])
    else:
        d_rep, d_cln = dep['cell_replace_D'] * dep['d_dead_nm'], dep['bare_clean_D'] * dep['d_dead_nm']
    return dict(dep_nm=dep_nm, d_rep=d_rep if surf == 'all' else np.inf, d_cln=d_cln, model=mdl)


def degradation_state(opt, d_cell, d_bare):
    """cfg['degradation'] for the averaging run at deposits d_cell / d_bare [nm] (build.py)."""
    dep = dict(OPT_DEFAULTS['deposition'], **(opt.get('deposition') or {}))
    if deposition_model(opt) == 'film':
        return dict(cell_nm=d_cell, bare_nm=d_bare, cell_front=dep.get('cell_front', 'coated'),
                    optical_factor=float(dep.get('optical_factor', 1.0)),
                    tandem_factor=float(dep.get('tandem_factor', 1.1)))
    return dict(cell=d_cell / dep['d_dead_nm'], bare=d_bare / dep['d_dead_nm'], emis_end=dep['emis_end'])


def deposition_schedule(dep_life, d_rep, d_cln, cell_factor=1.0):
    """Cell replacements, bare-area cleanings and the life-mean deposits of one stick slot.
    dep_life [nm]: bare-area deposit over the life with no resets (the rate model's); cells get cell_factor x it
    (gas director, thermal/gas_curtain.py; 1 = none) and are replaced at d_rep of their own deposit; the bare area
    is cleaned at d_cln and at every replacement, the cleanings counting from the last replacement. Counted in
    bare-area deposit, a replacement comes every d_rep_b = d_rep / cell_factor. -> dict(d_rep_b, n_rep,
    clean_at (bare-area deposit [nm] at each cleaning alone, not at a replacement), n_clean, Dc_mean, Db_mean [nm],
    clean_ks: when the replacements fall on cleanings (or there are none), the cleanings as multiples k of d_cln,
    else None)"""
    d_rep_b = d_rep / cell_factor if cell_factor > 0 else np.inf
    n_rep = _n_events(dep_life, d_rep_b)
    ratio = d_rep_b / d_cln if d_cln > 0 else np.inf
    clean_ks = None
    if not np.isfinite(ratio) or abs(ratio - round(ratio)) < 1e-6:     # replacements on cleanings (or none)
        n_reset = _n_events(dep_life, d_cln)                   # bare resets, incl. at replacements
        clean_ks = [k for k in range(1, n_reset + 1)             # cleanings alone (not at a replacement)
                    if not np.isfinite(d_rep_b) or abs(k * d_cln / d_rep_b - round(k * d_cln / d_rep_b)) > 1e-6]
        clean_at = [k * d_cln for k in clean_ks]
    else:                                                      # gas director: cleanings restart at each replacement
        clean_at = []
        for j in range(n_rep + 1):
            s0 = j * d_rep_b
            end = min(s0 + d_rep_b, dep_life)
            k = 1
            while s0 + k * d_cln < end - 1e-9 * d_cln:
                clean_at.append(s0 + k * d_cln)
                k += 1
    Dc_mean, Db_mean = lifetime_mean_D(dep_life, d_rep_b, d_cln)
    return dict(d_rep_b=d_rep_b, n_rep=n_rep, clean_ks=clean_ks, clean_at=clean_at, n_clean=len(clean_at),
                Dc_mean=Dc_mean * cell_factor, Db_mean=Db_mean)


def lifetime_mean_D(dep_life, d_rep, d_cln, n=200001):
    """Cycle-averaged deposit [nm] on the cells and on the bare area over the life.
    dep_life: deposit over the life with no resets; cells reset every d_rep, bare area every
    d_cln and at each cell replacement (d_rep = inf: never replaced). Deposit is linear in cycles,
    so a uniform grid in deposit is a uniform grid in cycles."""
    if dep_life <= 0:
        return 0.0, 0.0
    x = np.linspace(0.0, dep_life, n)
    dc = np.mod(x, d_rep) if 0 < d_rep < np.inf else x
    db = np.mod(dc, d_cln) if d_cln > 0 else dc
    return float(dc.mean()), float(db.mean())


def liner_shade_costs(m, t_top, cost):
    """Per-stick liner and shade hardware cost [$] for a built model m (build_tinless).
    Liner: grafoil walls 4 x side x L at liner_wall_per_m2, CFC floor side^2 x
    liner_floor_area_factor at liner_floor_per_m2. Shade: 8 RGF vanes (width = vane length
    l, thickness t) over the full block height, an axle per vane through the top
    insulation, and the drive (one motor per vane, or one motor + linkage per stick)."""
    s, L, H = m.liner_side_len, m.L, m.H_block
    liner = (cost['liner_wall_per_m2'] * 4 * s * L
             + cost['liner_floor_per_m2'] * cost['liner_floor_area_factor'] * s ** 2) if m.liner_bool else 0.0
    out = dict(liner=liner, shade=0.0, shade_rgf_m3=0.0, shade_parts={})
    if not m.shade_bool:
        return out
    lay = m.vane_lay
    l = lay['l'] if lay is not None else m.shade_side_len / (1 + np.sqrt(2))   # octagon panel width
    t = lay['t'] if lay is not None else m.shade_thickness
    n = 8
    V = n * l * t * H
    drive = cost.get('shade_drive', 'linkage')
    if drive == 'per_vane':
        c_drive = n * cost['shade_motor']
    elif drive == 'linkage':
        c_drive = cost['shade_motor'] + cost['shade_linkage']
    else:
        raise ValueError(f"costs.shade_drive must be 'linkage' or 'per_vane', not {drive!r}")
    parts = dict(rgf=cost['shade_rgf_per_m3'] * V,
                 axles=n * cost['shade_axle_per_m'] * (t_top + cost['shade_axle_extra']),
                 drive=c_drive)
    out.update(shade=sum(parts.values()), shade_rgf_m3=V, shade_parts=parts)
    return out


# --------------------------------------------------------------------------
# Pipeline pieces
# --------------------------------------------------------------------------
def _with_heater_ar(m, cfg, ar, P=None):
    c = copy.deepcopy(cfg)
    c['heater']['area_ratio'] = float(ar)
    if P is not None:
        c['heater']['max_power'] = float(P)
    m2 = SimpleNamespace(**vars(m))
    m2.cfg = c
    return m2, c


def _charge(m, cfg, ar, end_hr, dt_scale, P=None, sink_obj=None):
    m2, c = _with_heater_ar(m, cfg, ar, P)
    hm = build_heater(m2, area_ratio=ar)
    sink = (sink_obj or tk.cell_loss_sink(m2, c['tank'])).for_storage(hm.storage)
    kw = dict(hm.run_kwargs, dt=hm.run_kwargs['dt'] * dt_scale)
    r = hm.sim.run_heating_simulation(hm.heater, end_time=end_hr * 3600, Q_sink_fn=sink, **kw)
    Ta, t = r['T_avg'], r['time']
    done = Ta[-1] >= hm.T_max
    t_c = float(np.interp(hm.T_max, Ta[-2:], t[-2:])) / 3600 if done else np.inf
    dt = np.diff(t)
    return dict(ar=float(ar), t_charge=t_c, E_heater=float(np.sum(r['Q_heater'][1:] * dt)),
                E_sink=float(np.sum(r['Q_sink'][1:] * dt)), T_heater_max=float(r['T_heater'].max()),
                r_cav=hm.r_in, P_heater=hm.heater.max_power,
                element={k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in hm.element.items()})


def heater_gap(opt, cfg):
    """Minimum clearance heater element -> cavity wall [m] (at the square cavity's face centers, the
    closest points): geometry.heater_min_gap if it is a number, else the larger of the mechanical clearance
    geometry.heater_gap_mech (25 mm) and the arcing clearance of the heater supply voltage,
    V / heater_arc_V_per_in (1000 V/in, arcing effectively off: 200 V -> 5 mm; at 7.5 V/in 60 V -> 8 in),
    V = config heater.voltage (the design's heater_V). A design's heater_gap (config heater.gap) widens it."""
    g = opt['geometry']
    want = float(cfg['heater'].get('gap') or 0.0)        # design variable heater_gap (0: none)
    if g.get('heater_min_gap') is not None:
        return max(float(g['heater_min_gap']), want)
    V = float(cfg['heater'].get('voltage') or 0.0)
    if V <= 0:
        raise ValueError("heater gap from the arc clearance needs heater.voltage (or set geometry.heater_min_gap)")
    if cfg['heater'].get('type') == 'hairpin':     # supply center-tapped to the grounded block: a leg is <= V / 2 from it
        V = 0.5 * V
    return max(float(g.get('heater_gap_mech') or 0.0), V / float(g.get('heater_arc_V_per_in', 7.5)) * 0.0254, want)


def heater_type(opt, cfg):
    """'tube' or 'hairpin': opt heater.type, else the YAML heater.type, else 'tube'."""
    t = (opt.get('heater') or {}).get('type') or cfg['heater'].get('type') or 'tube'
    if t not in ('tube', 'hairpin'):
        raise ValueError(f"heater.type {t!r}: 'tube' or 'hairpin'")
    return t


def leg_clearance(opt, cfg):
    """Hairpin leg-leg clearance [m], surface to surface: the legs are the full supply voltage V apart at the
    top, so the larger of the mechanical clearance and V / heater_arc_V_per_in; geometry.heater_min_gap
    (a number) fixes it, as it fixes the wall gap."""
    g = opt['geometry']
    if g.get('heater_min_gap') is not None:
        return float(g['heater_min_gap'])
    V = float(cfg['heater'].get('voltage') or 0.0)
    return max(float(g.get('heater_gap_mech') or 0.0), V / float(g.get('heater_arc_V_per_in', 7.5)) * 0.0254)


def lead_D_table(opt, t_top, T_max_C, w=None):
    """Hot-end diameter [m] of the run's optimal heater leads vs current, at this design's top insulation and
    block T_max (the lead table's current grid) -> {'I_A', 'D_m'}, or None without a lead table."""
    lt = lead_table(opt)
    if lt is None:
        return None
    I = [float(x) * 1e3 for x in lt.axes[0]]
    return {'I_A': I, 'D_m': [lt.d_hot(i, t_top, T_max_C, w=w) for i in I]}


def charge_window(opt, t_dis_hr, cycle_hr=None):
    """Time the heaters get per cycle [h]: charge_hr, or the cycle minus the discharge (stick in until the
    cutoff, which runs past the rated duration) when that is shorter, e.g. 24 h cycle, 12 h charge, 12 h
    discharge reaching its cutoff after 12.5 h -> 11.5 h. <= 0: the discharge fills the cycle."""
    cyc = float(cycle_hr) if cycle_hr else 8760.0 / opt['economics']['cycles_per_year']
    return min(float(opt['charge_hr']), cyc - float(t_dis_hr))


def heater_search(m, cfg, opt):
    """Heater power and cavity for t_charge <= charge_hr. The power cap is YAML
    heater.max_power_per_m x heater length (= block height).
      - cavity at its minimum (a square of side 2 (element radius + heater_gap), the gap at its face
        centers; the 1-D heater cell uses its perimeter-equivalent radius 4 (r_h + gap) / pi; the gap is the arc clearance of the
        heater voltage, or a fixed geometry.heater_min_gap; a hairpin: the rectangle with that gap all round its
        two legs, heater.cavity_min_rcav) meets the target at the cap: the heater
        power is cut to the smallest that still meets it (electrics costed on that);
      - otherwise the cavity grows at the cap: smallest area_ratio that meets it.
    The element is sized for each power tried (thermal.heater.element: a tube from the
    voltage, wall ratio and resistivity), and the minimum cavity follows its radius.
    -> dict(ok, violation, ar, t_charge, P_heater, element, ...)."""
    h = cfg['heater']
    target = opt['charge_hr']
    dts = opt['fidelity']['dt_scale']
    tol = opt['fidelity']['heater_ar_tol']
    T_lo = float(m.T_min)

    gap = heater_gap(opt, cfg)
    sink_obj = tk.cell_loss_sink(m, cfg['tank'])   # roof / floor sink, once per search (all charges)

    def ar_min(P):                       # cavity at the minimum heater gap (square / hairpin rectangle), element sized for P
        el = heater_element(h, m.H_block, T_lo, P=P)
        return cavity_min_rcav(el, gap) / el['r_h']

    if h['max_temperature'] <= m.T_max + 1.0:
        return dict(ok=False, violation=(m.T_max + 1.0 - h['max_temperature']) / 100.0,
                    reason='heater max temperature <= block T_max')
    st = m.storage
    V = (math.pi * (st.block.rad_out ** 2 - st.block.rad_in ** 2) * m.H_block
         * float(h.get('cell_graphite_ratio') or 1.0))       # graphite per heater (N_ps / N_h of a stick cell)
    E_blk = st.mat.rho(m.T_max) * st.mat.cp(m.T_max) * V * (m.T_max - m.T_min)
    P_cap = heater_max_power(h, m.H_block)
    t_floor = E_blk / P_cap / 3600
    if t_floor > target:
        return dict(ok=False, violation=t_floor / target - 1, reason='charge power-limited above target')
    end_hr = 1.5 * target
    ar_lo = ar_min(P_cap)
    c_lo = _charge(m, cfg, ar_lo, end_hr, dts, sink_obj=sink_obj)
    if c_lo['t_charge'] <= target:
        # minimum cavity is enough at the cap: smallest heater power that still meets the target
        P_lo, P_hi, c_hi = E_blk / (target * 3600), P_cap, c_lo
        while P_hi / P_lo > 1 + tol:
            P_mid = math.sqrt(P_lo * P_hi)
            c_mid = _charge(m, cfg, ar_min(P_mid), end_hr, dts, P=P_mid, sink_obj=sink_obj)
            if c_mid['t_charge'] <= target:
                P_hi, c_hi = P_mid, c_mid
            else:
                P_lo = P_mid
        return dict(ok=True, violation=0.0, min_gap=gap, **c_hi)
    ar_hi, c_hi = ar_lo, c_lo
    for _ in range(8):
        ar_hi *= 1.6
        c_hi = _charge(m, cfg, ar_hi, end_hr, dts, sink_obj=sink_obj)
        if c_hi['t_charge'] <= target:
            break
    else:
        tc = c_hi['t_charge']
        return dict(ok=False, violation=(tc / target - 1) if np.isfinite(tc) else 1.0,
                    reason='charge time not met at any cavity size')
    while ar_hi / ar_lo > 1 + tol:
        ar_mid = math.sqrt(ar_lo * ar_hi)
        c_mid = _charge(m, cfg, ar_mid, end_hr, dts, sink_obj=sink_obj)
        if c_mid['t_charge'] <= target:
            ar_hi, c_hi = ar_mid, c_mid
        else:
            ar_lo = ar_mid
    return dict(ok=True, violation=0.0, min_gap=gap, **c_hi)


def pinned_discharge(cfg, opt, T_max_C):
    """Pinned run (opt['pinned']['sizing']): the clean discharge with T_min and the block volume factor as
    given instead of the shade-open sizing. -> the fields of sizing.shade_open_resize's result that
    evaluate_design uses."""
    p = pinned(opt)['sizing']
    c = copy.deepcopy(cfg)
    s = c['storage']
    T_lo = float(p['T_min_C'])
    s['T_min'], s['block_temp_range'] = T_lo + C2K, float(T_max_C) - T_lo
    s['volume_factor'] = float(p['volume_factor'])
    m, r = run_discharge(c, **_run_kw(c, opt))
    return SimpleNamespace(cfg=c, m=m, r=r, T_min=T_lo + C2K, swing=float(T_max_C) - T_lo,
                           volume_factor=s['volume_factor'], converged=True, below_floor=False, T_open=np.nan,
                           history=[dict(it=0, T_min=T_lo + C2K, volume_factor=s['volume_factor'], r_out=float(m.r_out),
                                         pinned=True)])


def pinned_area_ratio(ph, h, H, T_min):
    """Heater cavity / element radius ratio of a pinned heater: from its pinned cavity radius r_cav [m]
    (perimeter-equivalent; the element sized for the pinned power at this run's supply voltage, so the
    cavity keeps its size when the element changes), else its pinned area_ratio."""
    if ph.get('r_cav'):
        return float(ph['r_cav']) / heater_element(h, H, float(T_min), P=float(ph['P_heater']))['r_h']
    return float(ph['area_ratio'])


def pinned_heater(m, cfg, opt):
    """Pinned run (opt['pinned']['heater']): the heater power and cavity (r_cav, else area ratio) as given,
    the element sized for that power at the run's supply voltage; one charge
    run of the heater cell (cell_graphite_ratio set by the caller) instead of the heater search. The charge
    time is an output (no charge_hr constraint; the cycle-time constraint still applies).
    -> dict like heater_search's (ok, violation, ar, t_charge, P_heater, element, E_sink, r_cav, ...)."""
    ph = pinned(opt)['heater']
    h = cfg['heater']
    P, ar = float(ph['P_heater']), pinned_area_ratio(ph, h, m.H_block, float(m.T_min))
    if h['max_temperature'] <= m.T_max + 1.0:
        return dict(ok=False, violation=(m.T_max + 1.0 - h['max_temperature']) / 100.0,
                    reason='heater max temperature <= block T_max')
    gap = heater_gap(opt, cfg)
    el = heater_element(h, m.H_block, float(m.T_min), P=P)
    c = _charge(m, cfg, ar, 2.0 * opt['charge_hr'], opt['fidelity']['dt_scale'], P=P)
    if not np.isfinite(c['t_charge']):
        return dict(c, ok=False, violation=1.0, min_gap=gap, pinned=True,
                    reason=f"pinned heater: charge not finished within {2 * opt['charge_hr']:g} h")
    return dict(c, ok=True, violation=0.0, min_gap=gap, pinned=True,
                gap_ok=bool(c['r_cav'] >= cavity_min_rcav(el, gap) - 1e-6))


def cycle_setup(base_cfg, row, opt_det):
    """Config and run_cycle keyword arguments for the full-cycle check of a logged design (row) at the
    fidelity in opt_det: sized as the optimizer sized it (shade-open sizing from the row's T_min, then the
    heater search for charge_hr), or for a pinned run with its pinned T_min, block volume factor, heater
    power and cavity (no sizing, no heater search). -> (cfg, kwargs)"""
    d = dict(row['design'], T_min_guess_C=row['T_min_C'])
    cfg = design_cfg(base_cfg, d, opt_det)
    p = pinned(opt_det)
    if p:
        s, h = cfg['storage'], cfg['heater']
        T_lo = float(p['sizing']['T_min_C'])
        s['T_min'], s['block_temp_range'] = T_lo + C2K, d['T_max_C'] - T_lo
        s['volume_factor'] = float(p['sizing']['volume_factor'])
        h['max_power'] = float(p['heater']['P_heater'])
        h['area_ratio'] = pinned_area_ratio(p['heater'], h, float(s['block_height']), float(s['T_min']))
        return cfg, dict(charge_hr=None, resize_block=False, size_heater_cavity=False, lead_w=d.get('lead_w'))
    sz = opt_det['sizing']
    return cfg, dict(charge_hr=opt_det['charge_hr'], resize_block=True, size_heater_cavity=True,
                     resize_kw=dict(tol_T=sz['tol_T'], tol_t=sz['tol_t'], max_iter=sz['max_iter'],
                                    T_min_floor=opt_det['geometry']['T_min_floor_C'] + C2K),
                     lead_w=d.get('lead_w'))


def _run_kw(cfg, opt):
    """Screening run settings for sizing.run_discharge."""
    dts = opt['fidelity']['dt_scale']
    return dict(dt_scale=dts, dt_at_shade_limit=float(cfg['dt_long']) * dts, stop_at_cutoff=True)


def _discharge(cfg, opt, degradation=None, deposition=True):
    c = copy.deepcopy(cfg)
    if degradation:
        c['degradation'] = degradation
    m, r = run_discharge(c, deposition=deposition, **_run_kw(c, opt))
    return m, r, tk.stick_from_run(m, r), discharge_metrics(m, r, opt)


def discharge_metrics(m, r, opt):
    """Heat rejection, peak power and cell-flux band statistics over the stick-in period
    (time-weighted). Flux = Q_cell / active cell area, as the shade controller uses."""
    t = np.asarray(r['time'], float)
    on = np.asarray(r['ps_active'][1:], bool)
    w = np.diff(t) * on
    T_on = float(w.sum())
    P_el = np.asarray(r['P_elec'][1:], float)
    Q_rej = np.asarray(r['Q_rad'][1:], float) - P_el      # heat into the stick not converted
    ps = m.powerstick
    A_act = 4 * ps.width * ps.height * getattr(ps, "f_cov", 1.0 - ps.f_bare) * ps.f_active * 1e4
    q = np.asarray(r['Q_cell'][1:], float) / A_act
    q_t = float(m.avg_flux)
    E_rad = float((w * np.asarray(r['Q_rad'][1:], float)).sum())       # heat into the stick
    E_sink = float((w * np.asarray(r['Q_sink'][1:], float)).sum())     # roof + floor losses, stick in
    if T_on <= 0:
        return dict(Q_rej_peak=0.0, E_rej=0.0, P_elec_peak=0.0, t_on_hr=0.0, E_rad=0.0, E_sink=0.0,
                    E_released=0.0, E_cell=0.0, E_el=0.0, E_gap=0.0)
    tol = opt.get('flux_band_tol', 0.005)
    above, below = q > q_t * (1 + tol), q < q_t * (1 - tol)
    band = ~above & ~below
    E_el = float((w * P_el).sum())                                      # DC
    E_cell = float((w * np.asarray(r['Q_cell'][1:], float)).sum())     # absorbed by the active cells
    Q_gap = r.get('Q_gap')                                             # gas-director curtain gap
    E_gap = float((w * np.asarray(Q_gap[1:], float)).sum()) if Q_gap is not None and len(Q_gap) == len(t) else 0.0
    mean = float((w * q).sum() / T_on)
    return dict(
        Q_rej_peak=float(Q_rej[on].max()), E_rej=float((w * Q_rej).sum()), P_elec_peak=float(P_el[on].max()),
        t_on_hr=T_on / 3600, flux_target=q_t, E_rad=E_rad, E_sink=E_sink, E_released=E_rad + E_sink,
        E_cell=E_cell, E_el=E_el, E_gap=E_gap,
        frac_above=float((w * above).sum() / T_on), frac_band=float((w * band).sum() / T_on),
        frac_below=float((w * below).sum() / T_on),
        E_frac_above=float((w * P_el * above).sum() / E_el), E_frac_below=float((w * P_el * below).sum() / E_el),
        flux_mean=mean, flux_std=float(np.sqrt((w * (q - mean) ** 2).sum() / T_on)),
        flux_rms_dev=float(np.sqrt((w * (q - q_t) ** 2).sum() / T_on)),   # about the target
        flux_max=float(q[on].max()), flux_end=float(q[on][-1]), P_elec_end=float(P_el[on][-1]),
    )


def gas_director_info(m, gcs, mf, md, N, E_blower, dep_nm, f_dep_c, surf):
    """The gas director of an evaluated design (run report and batch columns), or None when it is off.
    Gap heat: per stick, life average (clean and worn runs), while the stick is in."""
    if not gcs.get('enabled'):
        return None
    ps = m.powerstick
    E_gap = 0.5 * (mf.get('E_gap', 0.0) + md.get('E_gap', 0.0))
    E_cell = 0.5 * (mf.get('E_cell', 0.0) + md.get('E_cell', 0.0))
    T_on = 0.5 * (mf.get('t_on_hr', 0.0) + md.get('t_on_hr', 0.0)) * 3600
    return dict(f_bare=ps.f_bare, f_gap=ps.f_gap, f_cell=ps.f_cell, f_inact=ps.f_inact, f_cov=ps.f_cov,
                eps_gap=ps.eps_gap, Q_gap_kW=E_gap / T_on / 1e3 if T_on > 0 else 0.0,
                gap_pct_of_cell=E_gap / E_cell * 100 if E_cell else 0.0, E_gap_MWh=N * E_gap / 3.6e9,
                w_slot_mm=gcs['w_slot'] * 1e3, V_dot_m3s=gcs['V_dot'], P_blower_kW=gcs['P_blower_W'] / 1e3,
                P_blower_plant_kW=N * gcs['P_blower_W'] / 1e3, E_blower_MWh=E_blower / 3.6e9,
                cell_deposition_factor=gcs['cell_deposition_factor'], cell_factor_applied=f_dep_c,
                d_nm=dep_nm, d_cells_nm=dep_nm * f_dep_c if surf == 'all' else 0.0)


def _n_events(total, step):
    """Resets strictly before end of life when a quantity grows by `total` and is reset
    every `step`."""
    if total <= 0 or not np.isfinite(step) or step <= 0:
        return 0
    return max(int(math.ceil(total / step - 1e-9)) - 1, 0)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def _plant(st, cfg, eo):
    """Tank pass 1 (clean stick) for the side + edge share, then the plant sized on the AC stick.
    -> (pass 1, plant, side + edge penalty fraction)"""
    t1 = tk.tank_system(st, cfg['tank'])
    pf = t1.stick_correction['penalty_frac']
    E_ac = st.E_stick_e * (1 - pf) * eo
    tank = tk.tank_system(dataclasses.replace(st, P_stick=E_ac / st.t_discharge, E_stick_e=E_ac), cfg['tank'])
    return t1, tank, pf


def plant_counts(st, m, cfg, opt, n_iter=4):
    """(N_ps, N_h) of the layout before the heater search: the plant sized with a provisional heater
    (power = its share of the stick cells' swing heat / charge_hr, capped; cavity at the minimum gap),
    iterated on the heaters-per-stick ratio (a few ms per pass)."""
    from .layout import PATTERNS, pattern
    h = cfg['heater']
    eo = opt['economics']['eta_out']
    ph = pinned(opt).get('heater')
    if ph:                               # pinned heater: its cavity as given
        el = heater_element(h, m.H_block, float(m.T_min), P=float(ph['P_heater']))
        A = heater_cavity(el, pinned_area_ratio(ph, h, m.H_block, float(m.T_min)) * el['r_h'])['A']
        _, tank, _ = _plant(dataclasses.replace(st, A_hcav_default=A), cfg, eo)
        return tank.hz.N_ps, tank.hz.N_h
    gap = heater_gap(opt, cfg)
    ratio = 1.0 / PATTERNS[pattern(cfg['tank'].get('layout'))]['rho']
    counts = None
    for _ in range(n_iter):
        P0 = min(st.E_stick_th * ratio / (opt['charge_hr'] * 3600), heater_max_power(h, m.H_block))
        el = heater_element(h, m.H_block, float(m.T_min), P=P0)
        A = heater_cavity(el, cavity_min_rcav(el, gap))['A']       # square, or the hairpin's rectangle
        _, tank, _ = _plant(dataclasses.replace(st, A_hcav_default=A), cfg, eo)
        new = (tank.hz.N_ps, tank.hz.N_h)
        if new == counts:
            break
        counts, ratio = new, new[0] / new[1]
    return counts


def layout_patterns(opt):
    """The layout patterns a run evaluates: opt['layout']['pattern'] = one name, a list, or 'all'."""
    from .layout import PATTERNS, pattern
    p = (opt.get('layout') or {}).get('pattern', 'checkerboard')
    if p is None or str(p).lower() == 'all':
        return list(PATTERNS)
    if isinstance(p, (list, tuple)):
        return [pattern(x) for x in p]
    return [pattern(p)]


def evaluate_design(d, base_cfg, opt):
    """Full evaluation of a physical design -> metrics dict (capex_total, RTE, violations, ...).
    Several layout patterns (opt['layout']['pattern'] a list or 'all'): the shade-open sizing, the
    deposition and the worn-cell discharge are shared (the stick cell does not depend on the layout;
    the sizing's roof / floor sink uses the first pattern's provisional plant), then the heater search,
    plant, energy and capex run per pattern; the record is the best pattern's (lowest objective), with
    every pattern's summary in 'by_layout' and the pattern in 'layout' / design['layout']."""
    opt = apply_scenario(opt)                  # no-op when build_opt already applied it
    pats = layout_patterns(opt)
    eco, cost, dep, par = opt['economics'], opt['costs'], opt['deposition'], opt['parasitics']
    lt = lead_table(opt)                       # heater lead table (None: leads not modeled)
    cfg = design_cfg(base_cfg, dict(d, layout=pats[0]), opt)      # sizing sink: the first pattern's plant
    out = dict(design=d)
    viol = {}
    g, sz = opt['geometry'], opt['sizing']
    pin_sz = pinned(opt).get('sizing')
    # 1. shade-open sizing on the clean discharge: T_min and block volume (deposition per
    #    cycle from the final run; the stick is in only during discharge). Pinned run: T_min and the
    #    block volume factor given (one clean discharge to that T_min instead of the sizing)
    try:
        if pin_sz:
            so = pinned_discharge(cfg, opt, d['T_max_C'])
        else:
            so = shade_open_resize(cfg, tol_T=sz['tol_T'], tol_t=sz['tol_t'], max_iter=sz['max_iter'],
                                   T_min_floor=g['T_min_floor_C'] + C2K, verbose=False, **_run_kw(cfg, opt))
    except FluxUnreachable:
        out.update(violations={'flux': 1.0}, feasible=False,
                   heater={'reason': 'target flux not reached with the shades fully open (from the start or '
                                     'right after it: held only at T_max)'})
        return out
    except CellDesignOutOfRange as e:              # 2J_SS: the flux target needs cells off the table's T_design axis
        out.update(violations={'cell_design': 1.0}, feasible=False, heater={'reason': str(e)})
        return out
    cfg = so.cfg
    out['cell_design'] = cell_design_info(so.m, so.r)
    T_min_C = so.T_min - C2K
    out.update(T_min_C=T_min_C, swing=so.swing, volume_factor=so.volume_factor, sizing_runs=len(so.history),
               sizing_converged=so.converged, sizing_history=so.history)
    if so.below_floor:
        T_last = np.nanmin([so.T_open, so.T_min - 100.0]) - C2K
        viol['T_min'] = max(g['T_min_floor_C'] - T_last, 1.0) / 100.0
    if so.swing < g['swing_min']:
        viol['swing'] = (g['swing_min'] - so.swing) / 100.0
    if so.swing > g['swing_max']:
        viol['swing'] = (so.swing - g['swing_max']) / 100.0
    if viol:
        out.update(violations=viol, feasible=False, heater={'reason': 'sizing outside the T_min / swing limits'})
        return out
    m, r_f = so.m, so.r
    st_f, mf = tk.stick_from_run(m, r_f), discharge_metrics(m, r_f, opt)
    cfg0, st_f0 = cfg, st_f
    # deposition.surfaces: 'bare' = no deposit on the cells (never replaced), 'none' = no deposit on the stick
    surf = deposition_surfaces(opt)
    plan = deposition_plan(opt, r_f, surf)
    dep_nm = plan['dep_nm']                                    # nm per cycle on the bare area (no curtain factor)
    cyc_life = eco['cycles_per_year'] * eco['lifetime_yr']
    dep_life = dep_nm * cyc_life                               # nm on one stick slot over the life
    # gas director (thermal/gas_curtain.py): deposit on the cells = cell_deposition_factor x the rate model's,
    # bare area (incl. the gas directors) unchanged. Everything below counts in bare-area deposit: the cells reach
    # their replacement deposit d_rep after d_rep / factor of it
    gcs = GC.curtain_state(cfg0, m.powerstick.width, m.L)
    f_dep_c = gcs['cell_deposition_factor'] if surf == 'all' else 1.0
    d_rep, d_cln = plan['d_rep'], plan['d_cln']
    # Performance over the life = the average over every cycle. Deposition grows linearly with
    # cycles; the cell deposit saw-tooths (reset at replacements), the bare deposit too (reset at cleanings and
    # at replacements), with a partial last interval. Performance ~linear in the deposit, so the clean run
    # averaged with one run at TWICE the lifetime-mean deposits gives the lifetime average.
    sch = deposition_schedule(dep_life, d_rep, d_cln, f_dep_c)
    d_rep_b, n_rep, n_clean = sch['d_rep_b'], sch['n_rep'], sch['n_clean']
    Dc_mean, Db_mean = sch['Dc_mean'], sch['Db_mean']
    if surf != 'all':                                          # clean cells
        Dc_mean = 0.0
    d_c_end, d_b_end = 2 * Dc_mean, 2 * Db_mean               # nm, the averaging run's deposits
    deg_state = degradation_state(opt, d_c_end, d_b_end)
    d_dead = float(dep.get('d_dead_nm', 10.0))
    D_c = d_c_end / d_dead if plan['model'] == 'linear' else d_c_end   # reported: D (linear) or nm
    D_b = d_b_end / d_dead if plan['model'] == 'linear' else d_b_end

    deg_cache = {}

    def degraded():
        """Lifetime-average equivalent state (no new deposition in this run); once per design."""
        if 'v' not in deg_cache:
            if max(d_c_end, d_b_end) > (1e-4 * d_dead if plan['model'] == 'linear' else 1e-3):
                m_d_, r_d_, st_d_, md_ = _discharge(cfg0, opt, degradation=deg_state, deposition=False)
                deg_cache['optics'] = getattr(m_d_, 'deposit_optics', None)
            else:
                r_d_, st_d_, md_ = r_f, st_f0, mf
            deg_cache['v'] = (r_d_, st_d_, md_)
        return deg_cache['v']
    out0 = out

    def one(p):
        """The plant, energy and capex of this design with layout pattern p."""
        cfg = copy.deepcopy(cfg0)
        cfg['tank']['layout'] = p
        out = dict(out0, design=dict(d, layout=p) if len(pats) > 1 else d)
        viol = {}
        st_f = st_f0
        # 2. stick / heater counts of the layout (perimeter heaters: N_h != N_ps in general), then the heater
        #    search on a heater cell holding N_ps / N_h of a stick cell's graphite; the plant is re-sized
        #    with the searched cavity and the search repeated once if the counts changed
        m0 = build_tinless(cfg, geometry_only=True)
        eo = eco['eta_out']
        # charge window: charge_hr, or less when the cycle leaves less (cycle - discharge to the cutoff;
        # a short-hold cycle, e.g. 12 h charge + 12 h discharge in 24 h): the heater is sized for that
        t_win = charge_window(opt, st_f0.t_discharge / 3600)
        if t_win <= 0:
            out.update(violations={'cycle_time': -t_win / opt['charge_hr'] + 0.01}, feasible=False,
                       heater={'reason': 'the discharge fills the cycle: no time left to charge'})
            return out
        opt_h = opt if t_win >= opt['charge_hr'] else merge(opt, {'charge_hr': t_win})
        out['charge_window_hr'] = t_win
        counts = plant_counts(st_f, m0, cfg, opt_h)
        tank = pf = wall = None
        if pinned(opt).get('heater'):               # pinned heater: its power and cavity, one charge run
            cfg['heater']['cell_graphite_ratio'] = counts[0] / counts[1]
            hs = pinned_heater(m0, cfg, opt)
            if hs['ok']:
                st_f = dataclasses.replace(st_f, A_hcav_default=heater_cavity(hs['element'], hs['r_cav'])['A'])
                st_f, wall = with_walls(st_f, m, hs['r_cav'], counts, cfg, el=hs['element'])
                _, tank, pf = _plant(st_f, cfg, eo)
        for _ in range(0 if pinned(opt).get('heater') else 2):
            cfg['heater']['cell_graphite_ratio'] = counts[0] / counts[1]
            hs = heater_search(m0, cfg, opt_h)
            if not hs['ok']:
                break
            st_f = dataclasses.replace(st_f, A_hcav_default=heater_cavity(hs['element'], hs['r_cav'])['A'])   # searched
            st_f, wall = with_walls(st_f, m, hs['r_cav'], counts, cfg, el=hs['element'])   # petcoke bed: wall plates
            _, tank, pf = _plant(st_f, cfg, eo)
            if (tank.hz.N_ps, tank.hz.N_h) == counts:
                break
            counts = (tank.hz.N_ps, tank.hz.N_h)
        out['heater'] = {k: v for k, v in hs.items()}
        out.update(N_ps=counts[0], N_h=counts[1], layout=p,
                   heater_cell_graphite_ratio=cfg['heater']['cell_graphite_ratio'])
        if not hs['ok']:
            viol['charge'] = hs['violation']
            out.update(violations=viol, feasible=False)
            return out
        cfg['heater']['area_ratio'] = hs['ar']
        hz, geo, c = tank.hz, tank.geo, tank.cfg
        N, N_h = hz.N_ps, hz.N_h
        # graphite walls between neighboring cavities of the layout
        hcav = heater_cavity(hs['element'], hs['r_cav'])
        rot_info = {}
        pitch, webs = tk.cavity_webs(m.r_in, m.r_out, hs['r_cav'], layout=hz.layout,
                                     t_s=wall['t_s'] if wall else 0.0, t_h=wall['t_h'] if wall else 0.0,
                                     hcav_ab=(hcav['a'], hcav['b']) if hs['element'].get('type') == 'hairpin' else None,
                                     info=rot_info)
        out.update(heater_cavity_a=hcav['a'], heater_cavity_b=hcav['b'], heater_cavity_gap=hcav['gap'],
                   cavity_rot=rot_info.get('rot'), heater_cavity_rot=rot_info.get('hrot'))
        out.update(pitch=pitch, webs=webs, min_wall=min(webs.values()), layout_tier=hz.cluster['tier'],
                   layout_group=hz.cluster['group'])
        if out['min_wall'] < g['min_wall']:
            viol['wall'] = (g['min_wall'] - out['min_wall']) / g['min_wall']
            out.update(violations=viol, feasible=False)
            return out
        # 3. tank (sized above): pass 1 (clean) for the side + edge share, then on the clean AC stick
        E_f_ac = st_f.E_stick_e * (1 - pf) * eo
        # 4. lifetime-average equivalent state (shared by the layouts)
        r_d, st_d, md = degraded()
        E_d_ac = st_d.E_stick_e * (1 - pf) * eo
        # constraints
        if hz.energy_mismatch < -sz['tol_t']:                      # within the sizing tolerance
            viol['energy'] = -hz.energy_mismatch
        lim = opt['limits']
        if geo.D_tank > lim['D_tank_max']:
            viol['D_tank'] = geo.D_tank / lim['D_tank_max'] - 1
        if geo.H_tank > lim['H_tank_max']:
            viol['H_tank'] = geo.H_tank / lim['H_tank_max'] - 1
        fl = tank.floor_design
        T_lim = tk.floor_limit(c)                    # floor design limit (else API 650 Annex M)
        if max(fl['T_floor_max'], fl['T_floor_col']) > T_lim:
            viol['floor_T'] = max(fl['T_floor_max'], fl['T_floor_col']) / T_lim - 1
        if tank.foundation_pressure > c['soil_allowable']:
            viol['foundation'] = tank.foundation_pressure / c['soil_allowable'] - 1
        cycle_hr = 8760.0 / eco['cycles_per_year']
        t_dis_f, t_dis_d = st_f.t_discharge / 3600, st_d.t_discharge / 3600
        t_dis = 0.5 * (t_dis_f + t_dis_d)
        t_hold = cycle_hr - hs['t_charge'] - t_dis
        if cycle_hr - hs['t_charge'] - max(t_dis_f, t_dis_d) < 0:
            viol['cycle_time'] = (hs['t_charge'] + max(t_dis_f, t_dis_d)) / cycle_hr - 1
        # 5. energy per cycle [J], lifetime-average cells
        T_max_C = st_f.T_max
        T_mid = 0.5 * (st_f.T_min + st_f.T_max)
        L_mid = tk.losses(T_mid, T_mid, T_mid, geo, hz, tank.cols, c)
        # steady cycle: the heaters put back the heat the discharge released (the block is not
        # emptied to a uniform T_min, so the uniform-start charge run would over-count it) plus
        # the roof + floor losses during the charge; side + edge losses on top
        E_released = 0.5 * (mf['E_released'] + md['E_released'])
        E_charge_heat = (N * E_released + N_h * hs['E_sink']                # heater cells: N_h of them
                         + (L_mid['Q_side'] + L_mid['Q_edge']) * hs['t_charge'] * 3600)
        # RTE = conversion only (heater supply, inverters, cells, stick non-cell area, parasitic loads); every
        # insulation and heater-lead loss is the standing loss, kept apart (hold times in service are unknown)
        t_hold_s = max(t_hold, 0.0) * 3600
        P_hold_heat = tank.loss_fn(T_max_C)                                 # W at T_max, stick out, door closed
        # heater leads (lead table): per lead at this design's current, t_top and block T_max. Joule heat
        # while charging is electricity bought; the heat they drain from the storage (charging: net, < 0
        # when Joule heat flows down into the block; idle = the discharge here, the hold in the standby;
        # graphite joint open) is put back by the heaters; the heat they reject (terminal clamp, or a
        # water-cooled last zone) loads the heat rejection
        ld = None
        E_lead_joule = E_lead_drain = E_lead_rej = 0.0
        P_lead_drain_idle = P_lead_rej_idle = 0.0                           # W, plant, leads idle
        if lt:
            le = lead_energies(lt, opt, hs['P_heater'], heater_voltage(hs['element'], cfg), c['t_top'], T_max_C,
                               hs['t_charge'] * 3600, t_dis * 3600, N_h, w=d.get('lead_w'))
            ld, E_lead_joule, E_lead_drain, E_lead_rej = le['ld'], le['E_joule'], le['E_drain'], le['E_rej']
            E_charge_heat += E_lead_drain
            P_lead_drain_idle = le['n'] * ld['drain_idle']
            P_lead_rej_idle = le['n'] * max(ld['Q_rej_idle'], 0.0)
        ei, w_rej = eco['eta_in'], par['heat_rejection_kWe_per_kWth']
        E_hold_heat = (P_hold_heat + P_lead_drain_idle) * t_hold_s
        E_in_all = (E_charge_heat + E_lead_joule + E_hold_heat) / ei       # all AC bought per design cycle
        E_out = N * 0.5 * (E_f_ac + E_d_ac)
        P_floor_fan = tank.loss_peak['P_fan']
        E_floor_fan = P_floor_fan * (hs['t_charge'] + t_dis) * 3600         # while charging and discharging
        E_rej_stick = w_rej * N * 0.5 * (mf['E_rej'] + md['E_rej'])         # fans on the sticks' heat
        E_rej_lead = w_rej * (E_lead_rej + P_lead_rej_idle * t_hold_s)      # fans on the leads' heat, whole cycle
        E_floor_hold = P_floor_fan * t_hold_s
        # gas-director blowers: N sticks while discharging (an electric parasitic, like the floor fans)
        E_blower = N * gcs['P_blower_W'] * t_dis * 3600
        # RTE: the heat the sticks take (side + edge share off, as the output) bought through the heater supply
        Q_stick = N * (1 - pf) * 0.5 * (mf['E_rad'] + md['E_rad'])
        E_in = Q_stick / ei
        E_net = E_out - E_floor_fan - E_rej_stick - E_blower
        RTE, RTE_gross = E_net / E_in, E_out / E_in
        # standing loss per design cycle: heat lost through the insulation and the leads (Joule heat included),
        # bought through the heater supply, + the fans on the leads' heat + the floor fans during the hold
        Q_standing = E_in_all * ei - Q_stick
        E_standing = E_in_all - E_in + E_rej_lead + E_floor_hold
        days = cycle_hr / 24.0
        E_net_all = E_net - E_rej_lead - E_floor_hold
        RTE_hold = E_net_all / E_in_all                                     # every loss of the design cycle
        # hold rate (standby): grid electricity per hour of hold [W] at T_max, stick out, leads idle
        E_hold_par = (P_floor_fan + w_rej * P_lead_rej_idle) * t_hold_s
        P_standby = (P_hold_heat + P_lead_drain_idle) / ei + P_floor_fan + w_rej * P_lead_rej_idle
        # average cell efficiency = DC / heat absorbed by the active cells, life average; the
        # absorbed heat is scaled to the plant like the output (side + edge share)
        E_abs = mf['E_cell'] + md['E_cell']
        eta_cell = (mf['E_el'] + md['E_el']) / E_abs if E_abs > 0 else np.nan
        E_cell_abs = N * (1 - pf) * 0.5 * E_abs
        rte_min = rte_floor(opt)                  # rte_target (min_capex) or rte_min
        if RTE < rte_min:
            viol['rte'] = 1 - RTE / rte_min
        standing_pct_day = Q_standing / days / hz.E_th * 100
        s_max = (opt.get('objective') or {}).get('standing_max')
        if s_max and standing_pct_day > float(s_max):
            viol['standing'] = standing_pct_day / float(s_max) - 1
        # capex
        ps = m.powerstick
        A_cell_cm2 = 4 * ps.width * m.L * ps.f_cov * 1e4         # cell-covered area (gas director: less)
        cell_cost = cost['cell_per_cm2'] * A_cell_cm2
        stick_cost = cell_cost + cost['stick_per_m'] * m.L + cost['stick_fixed']
        ls = liner_shade_costs(m, cfg['tank']['t_top'], cost)
        P_heat_kW = hs['P_heater'] / 1e3
        # element graphite: block height only when the leads are modeled (they replace the length
        # through the roof insulation); else the element runs on through the top insulation
        m_heater = element_mass(hs['element'], hz.H_block + (0.0 if lt else c['t_top']))   # kg
        heater_per_kg = cost.get('heater_graphite_per_kg')
        if heater_per_kg is None:                                # iso-molded graphite, as the support columns
            heater_per_kg = _central(c['costs']['column_graphite_per_kg'])
        hc_parts = {'fixed': float(cost.get('heater_fixed', 0.0) or 0.0), 'graphite': m_heater * heater_per_kg}
        if hs['element'].get('type') == 'hairpin':               # CFC bus bar joining the legs at the bottom
            hc_parts['cfc_bus'] = float(hs['element']['m_bus']) * float(cost.get('cfc_per_kg', 300.0))
        hc = dict(total=sum(hc_parts.values()), parts=hc_parts)
        P_ac_peak = N * max(mf['P_elec_peak'], md['P_elec_peak']) * eo
        inv_kW = max(opt['P_rated'], P_ac_peak) / 1e3
        Q_rej_plant = N * max(mf['Q_rej_peak'], md['Q_rej_peak'])  # W, sticks at their discharge peak
        P_lead_J = 0.0                                           # W lead Joule per heater at full power
        if ld:
            n_ph = int(opt['leads'].get('n_per_heater', 2))
            P_lead_J = n_ph * ld['Q_J_charge']
            # plant cooling: the sticks' discharge peak + the idle leads, or the leads while charging
            Q_rej_plant = max(Q_rej_plant + N_h * n_ph * max(ld['Q_rej_idle'], 0.0),
                              N_h * n_ph * max(ld['Q_rej_charge'], 0.0))
        Q_rej_peak = Q_rej_plant / N                             # per stick slot (reported)
        P_chg_ac = N_h * (hs['P_heater'] + P_lead_J) / eco['eta_in']   # plant peak draw: all heaters at full power
        ic_kW = max(P_chg_ac, P_ac_peak) / 1e3                  # grid connection: the larger of charge and output
        lines = {
            'tank (containment, insulation, supports, foundation)': tank.cost['total'][1],
            ('storage petcoke' if wall else 'storage carbon block'): tank.cost['storage_graphite'][1],
            'powersticks': N * stick_cost,
            'liners (grafoil walls, CFC floor)': N * ls['liner'],
            'shades (RGF vanes, axles, drives)': N * ls['shade'],
            'heaters': N_h * (hc['total'] + cost['charge_electrics_per_kW'] * (P_heat_kW + P_lead_J / 1e3)),
            'inverters': cost['inverter_per_kW'] * inv_kW,
            'grid interconnect': cost['interconnect_per_kW'] * ic_kW,
            'heat rejection': cost['heat_rejection_per_kWth'] * Q_rej_plant / 1e3,
        }
        if wall:                                                 # petcoke bed: iso-graphite plate boxes
            lines['cavity walls (iso graphite)'] = hz.m_walls * _central(c['costs']['column_graphite_per_kg'])
        if ld:
            # material + joints (per ampere, interpolated) + a water-cooled last zone's fixed cost per lead
            lines['heater leads'] = (N_h * int(opt['leads'].get('n_per_heater', 2))
                                     * (ld['material'] + ld['joints'] + float(lt.data.get('cooling_per_lead') or 0.0)))
        # capex = the installed cost; opex = O&M (cell replacements, bare-area cleanings) + the electricity
        # bought to cover the energy lost (one price for charge and discharge: the net electricity bill),
        # present value at economics.discount_rate.
        # capex_total = capex + O&M opex: the capex modes' objective (the field name is kept for older logs)
        soft = 1 + eco['soft_cost_frac']
        capex0 = soft * sum(lines.values())
        rep_cost = soft * N * cell_cost
        clean_cost = soft * N * cost['bare_clean_per_stick']
        def per_yr(step):
            return step / dep_nm / eco['cycles_per_year'] if dep_nm > 0 else np.inf

        # opex discounted to the start of operation at economics.discount_rate (real): replacement k at year
        # k x its interval, cleaning k likewise, the electricity an equal yearly cost at each year's end
        r_disc = float(eco.get('discount_rate', 0.0) or 0.0)
        pv = (lambda t: (1.0 + r_disc) ** -t) if r_disc else (lambda t: 1.0)
        Y = float(eco['lifetime_yr'])
        annuity = (1.0 - (1.0 + r_disc) ** -Y) / r_disc if r_disc else Y
        opex_om_nom = n_rep * rep_cost + n_clean * clean_cost
        opex_om = (rep_cost * sum(pv(k * per_yr(d_rep_b)) for k in range(1, n_rep + 1))
                   + clean_cost * (sum(pv(k * per_yr(d_cln)) for k in sch['clean_ks']) if sch['clean_ks'] is not None
                                   else sum(pv(per_yr(x)) for x in sch['clean_at'])))
        capex_total = capex0 + opex_om
        # electricity: the whole design cycle's loss (conversion + standing), $ per year
        loss_yr = eco['elec_price'] * (E_in_all - E_net_all) / 3.6e9 * eco['cycles_per_year']
        loss_cost, loss_cost_nom = loss_yr * annuity, loss_yr * Y
        f_std = E_standing / (E_in_all - E_net_all) if E_in_all > E_net_all else 0.0   # standing share

        MWh = 1 / 3.6e9
        out.update(
            feasible=not viol, violations=viol, lifetime_cost=capex_total + loss_cost, loss_cost=loss_cost,
            obj_cost=capex_total if capex_modes(opt) else capex_total + loss_cost,
            capex=capex0, opex=opex_om + loss_cost, opex_om=opex_om, opex_elec=loss_cost,
            opex_om_nominal=opex_om_nom, opex_elec_nominal=loss_cost_nom, discount_rate=r_disc,
            deposition_surfaces=surf,
            opex_elec_standing=loss_cost * f_std, opex_elec_conversion=loss_cost * (1 - f_std),
            E_lost_life_MWh=(E_in_all - E_net_all) * MWh * cyc_life, rte_floor=rte_min, objective_mode=objective_mode(opt),
            capex_total=capex_total, capex0=capex0, capex_lines=lines,
            rep_cost=rep_cost, n_rep=n_rep, rep_interval_yr=per_yr(d_rep_b), n_clean=n_clean,
            clean_interval_yr=per_yr(d_cln), clean_cost=clean_cost, D_cell_end=D_c, D_bare_end=D_b,
            deposition_model=plan['model'], d_cell_end_nm=d_c_end, d_bare_end_nm=d_b_end,
            cell_replace_nm=d_rep, bare_clean_nm=d_cln, deposit_optics=deg_cache.get('optics'),
            RTE=RTE, RTE_gross=RTE_gross, eta_cell=eta_cell, RTE_frac_cell=RTE / eta_cell, RTE_hold=RTE_hold,
            P_standby_kW=P_standby / 1e3, E_standby_MWh_day=P_standby * 86400 / 3.6e9,
            standby_pct_day=P_standby * 86400 / E_net * 100 if E_net > 0 else np.nan,
            standing_MWh_day=E_standing / days * MWh, standing_pct_day=standing_pct_day,
            standing_max=float(s_max) if s_max else None, E_standing_MWh=E_standing * MWh,
            Q_standing_MWh=Q_standing * MWh, Q_stick_MWh=Q_stick * MWh,
            E_in_all_MWh=E_in_all * MWh, E_net_all_MWh=E_net_all * MWh,
            standing_parts_MWh=dict(
                insulation=(Q_standing - E_lead_joule - E_lead_drain - P_lead_drain_idle * t_hold_s) * MWh,
                leads=(E_lead_joule + E_lead_drain + P_lead_drain_idle * t_hold_s) * MWh,
                heater_supply=(E_in_all - E_in) * (1 - ei) * MWh,
                fans=(E_rej_lead + E_floor_hold) * MWh),
            E_cell_abs_MWh=E_cell_abs * MWh, E_dc_MWh=E_out / eo * MWh, E_out_MWh=E_out * MWh, E_net_MWh=E_net * MWh, E_in_MWh=E_in * MWh,
            E_hold_MWh=(E_hold_heat / eco['eta_in'] + E_hold_par) * MWh, E_floor_fan_MWh=E_floor_fan * MWh,
            E_rej_fan_MWh=E_rej_stick * MWh, E_rej_lead_MWh=E_rej_lead * MWh, E_floor_hold_MWh=E_floor_hold * MWh,
            P_floor_fan_kW=P_floor_fan / 1e3,
            gas_director=gas_director_info(m, gcs, mf, md, N, E_blower, dep_nm, f_dep_c, surf),
            E_blower_MWh=E_blower * MWh,
            N_ps=N, N_h=N_h, D_hot=hz.D_hot, D_tank=geo.D_tank, H_tank=geo.H_tank,
            energy_mismatch=hz.energy_mismatch, dep_nm_per_cycle=dep_nm,
            E_stick_fresh_kWh=st_f.E_stick_e / 3.6e6, E_stick_deg_kWh=st_d.E_stick_e / 3.6e6,
            P_stick_fresh_kW=st_f.P_stick / 1e3, t_discharge_hr=t_dis_f, t_discharge_deg_hr=t_dis_d,
            m_heater_kg=m_heater, heater_per_kg=heater_per_kg, heater_cost_each=hc['total'],
            heater_cost_parts=hc['parts'], cost_scenario=scenario_name(opt),
            t_charge_hr=hs['t_charge'], t_hold_hr=t_hold, heater_area_ratio=hs['ar'], heater_cavity_D=2 * hs['r_cav'], heater_cavity_side=math.pi * hs['r_cav'] / 2,
            side_edge_frac=pf, loss_pct_day=tank.loss_cycle['Q_total'] * 86400 / hz.E_th * 100,
            Q_rej_peak_kW=Q_rej_peak / 1e3, inverter_kW=inv_kW, interconnect_kW=ic_kW, P_charge_ac_kW=P_chg_ac / 1e3,
            T_floor_max_C=fl['T_floor_max'], T_floor_col_C=fl['T_floor_col'], v_air=fl.get('v_air', c['floor']['v_air']),
            foundation_kPa=tank.foundation_pressure / 1e3,
            r_in=m.r_in, r_out=m.r_out, liner_cost=ls['liner'], shade_cost=ls['shade'],
            shade_rgf_m3=ls['shade_rgf_m3'], shade_parts=ls['shade_parts'],
            flux_fresh=mf, flux_deg=md, tank_warnings=tank.warnings, columns=tk.column_record(tank),
            leads=ld, E_lead_joule_MWh=E_lead_joule * MWh, E_lead_drain_MWh=E_lead_drain * MWh,
            E_lead_lost_MWh=(E_lead_joule + E_lead_drain) * MWh,
            storage_material=m.storage.mat.name, m_storage_t=hz.m_graphite / 1e3,
        )
        if wall:
            out.update(wall=dict(wall, t_thermal=(m.wall or {}).get('t_s'), m_t=hz.m_walls / 1e3,
                                 cost=lines['cavity walls (iso graphite)']))
        return out

    res = {p: one(p) for p in pats}
    if len(pats) == 1:
        return res[pats[0]]
    best = min(pats, key=lambda p: objective_from(res[p]))
    out = res[best]
    out['by_layout'] = {p: dict(feasible=bool(r.get('feasible')), f=objective_from(r), lifetime_cost=r.get('lifetime_cost'),
                                obj_cost=r.get('obj_cost'), capex_total=r.get('capex_total'),
                                capex0=r.get('capex0'), RTE=r.get('RTE'), N_ps=r.get('N_ps'), N_h=r.get('N_h'),
                                violations=r.get('violations'), energy_mismatch=r.get('energy_mismatch'),
                                objective_mode=r.get('objective_mode'))
                        for p, r in res.items()}
    return out


def layout_bests(rows):
    """Best feasible design of each layout pattern in a run's log: from the 'by_layout' summaries of
    multi-pattern runs (every design is evaluated with every pattern) and the records' own pattern.
    -> {pattern: dict(lifetime_cost, obj_cost, capex0, RTE, N_ps, N_h, energy_mismatch, row)}, best first
    (by obj_rank: the run's objective)"""
    best = {}
    for r in rows:
        cands = {p: dict(v, objective_mode=v.get('objective_mode') or r.get('objective_mode'))
                 for p, v in (r.get('by_layout') or {}).items()}
        if r.get('feasible') and r.get('layout') and r['layout'] not in cands:
            cands[r['layout']] = dict(feasible=True, lifetime_cost=r['lifetime_cost'], obj_cost=obj_cost(r),
                                      capex_total=r.get('capex_total'), capex0=r.get('capex0'),
                                      RTE=r.get('RTE'), N_ps=r.get('N_ps'), N_h=r.get('N_h'),
                                      energy_mismatch=r.get('energy_mismatch'), objective_mode=r.get('objective_mode'))
        for p, v in cands.items():
            if obj_cost(v) is None:
                continue
            c = obj_rank(v)
            if v.get('feasible') and (p not in best or c < obj_rank(best[p])):
                best[p] = dict(v, obj_cost=obj_cost(v), row=r)
    return dict(sorted(best.items(), key=lambda kv: obj_rank(kv[1])))


_LEAD_TABLES = {}


def lead_table(opt):
    """The run's lead table (heater_leads.LeadTable) from opt['leads']['table'] (loaded once per
    process), or None."""
    path = ((opt or {}).get('leads') or {}).get('table')
    if not path:
        return None
    if path not in _LEAD_TABLES:
        from .heater_leads import LeadTable
        with open(path) as fh:
            _LEAD_TABLES[path] = LeadTable(json.load(fh), path)
    return _LEAD_TABLES[path]


def heater_voltage(element, cfg):
    """Heater supply voltage [V]: the element's (tube) or the YAML heater.voltage."""
    V = float((element or {}).get('V') or cfg['heater'].get('voltage') or 0.0)
    if V <= 0:
        raise ValueError("heater leads need the heater voltage (heater.voltage)")
    return V


def lead_energies(lt, opt, P_heater, V, t_top, T_max_C, t_charge_s, t_idle_s, N, w=None):
    """Heater leads of N heaters from the lead table lt, at heater power P_heater [W] and voltage V
    (current P / V), top insulation t_top [m] and block T_max_C (and loss weight w [$/MWh] for a table
    with a loss-weight axis: the min_capex mode's lead_w). Joule heat while charging is
    electricity bought; the heat drained from the storage (charging: net, < 0 when Joule heat flows
    down into the block; idle = hold + discharge) is put back by the heaters; the heat rejected
    (terminal clamp, or a water-cooled last zone) loads the heat rejection.
    -> dict(ld = per-lead table values, n (leads, plant), n_per_heater, I [A], P_J [W lead Joule per
    heater at full power], E_joule, E_drain, E_rej [J per cycle, plant])."""
    n_ph = int(opt['leads'].get('n_per_heater', 2))
    ld = lt(P_heater / V, t_top, T_max_C) if w is None else lt(P_heater / V, t_top, T_max_C, w=w)
    n = N * n_ph
    return dict(ld=ld, n=n, n_per_heater=n_ph, I=P_heater / V, P_J=n_ph * ld['Q_J_charge'],
                E_joule=n * ld['Q_J_charge'] * t_charge_s,
                E_drain=n * (ld['drain_charge'] * t_charge_s + ld['drain_idle'] * t_idle_s),
                E_rej=n * (max(ld['Q_rej_charge'], 0.0) * t_charge_s + max(ld['Q_rej_idle'], 0.0) * t_idle_s))


def objective_from(res):
    if res.get('error'):
        return FAILED
    if not res.get('feasible'):
        return INFEASIBLE + 1e3 * float(sum(res['violations'].values()))
    return obj_rank(res) / 1e6


class Objective:
    """Picklable objective for differential_evolution (workers). Logs every evaluation
    to <log_dir>/evals_<pid>.jsonl. Warm start (opt sizing.warm_start): every sized design is added
    to <log_dir>/warm_<pid>.jsonl (normalized x, swing, volume factor; the seed runs' designs in
    warm_seed.jsonl); a new design starts its shade-open sizing from the nearest one within
    sizing.warm_dist."""

    def __init__(self, base_cfg, opt, log_dir=None, quiet=True):
        self.base_cfg, self.opt, self.log_dir, self.quiet = base_cfg, opt, log_dir, quiet
        self._warm, self._woff = [], {}

    def _warm_rows(self):
        """Warm-start records of the run so far (new lines of every warm_*.jsonl since the last call)."""
        import glob
        for fn in glob.glob(os.path.join(self.log_dir, 'warm_*.jsonl')):
            try:
                with open(fn) as fh:
                    fh.seek(self._woff.get(fn, 0))
                    for ln in fh:
                        if ln.endswith('\n'):
                            try:
                                self._warm.append(json.loads(ln))
                            except ValueError:
                                pass
                    self._woff[fn] = fh.tell()
            except OSError:
                pass
        return self._warm

    def _warm_start(self, x, d):
        sz = self.opt['sizing']
        if not (self.log_dir and sz.get('warm_start', True)):
            return None
        rows = self._warm_rows()
        if not rows:
            return None
        u = _unit(x, self.opt)
        U = np.array([r['u'] for r in rows])
        dist = np.sqrt(((U - u) ** 2).sum(axis=1))
        k = int(np.argmin(dist))
        if dist[k] > sz.get('warm_dist', 0.25):
            return None
        r = rows[k]
        d['T_min_guess_C'] = d['T_max_C'] - r['swing']
        d['volume_factor_guess'] = r['volume_factor']
        return dict(dist=float(dist[k]), swing=r['swing'], volume_factor=r['volume_factor'])

    def _warm_record(self, x, res):
        if not (self.log_dir and res.get('sizing_converged') and np.isfinite(res.get('swing', np.nan))):
            return
        u = _unit(x, self.opt).tolist()
        with open(os.path.join(self.log_dir, f'warm_{os.getpid()}.jsonl'), 'a') as fh:
            fh.write(json.dumps(dict(u=u, swing=float(res['swing']), volume_factor=float(res['volume_factor']))) + '\n')

    def __call__(self, x):
        t0 = time.perf_counter()
        d = decode(x, self.opt)
        warm = self._warm_start(x, d)
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf) if self.quiet else contextlib.nullcontext():
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    res = evaluate_design(d, self.base_cfg, self.opt)
        except Exception as e:                              # infeasible geometry, solver failure
            res = dict(design=d, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=3))
        f = objective_from(res)
        if isinstance(res.get('design'), dict):
            res['design'] = {k: v for k, v in res['design'].items() if k not in ('T_min_guess_C', 'volume_factor_guess')}
        res.update(f=f, x=list(map(float, x)), x_names=[v[0] for v in design_vars(self.opt)],
                   wall_s=time.perf_counter() - t0, warm_start=warm)
        self._warm_record(x, res)
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            with open(os.path.join(self.log_dir, f'evals_{os.getpid()}.jsonl'), 'a') as fh:
                fh.write(json.dumps(_jsonable(res), default=str) + '\n')   # never let the log stop a run
        return f


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):                # numpy float / int / bool scalars (np.bool_ broke the log)
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    return o


def load_log(log_dir):
    """All logged evaluations (list of dicts), oldest first."""
    rows = []
    if not os.path.isdir(log_dir):
        return rows
    for fn in sorted(os.listdir(log_dir)):
        if fn.startswith('evals_') and fn.endswith('.jsonl'):
            with open(os.path.join(log_dir, fn)) as fh:
                rows += [json.loads(l) for l in fh if l.strip()]
    return rows


def seed_ranked(rows, opt):
    """Seed candidates from earlier runs' log records, best first by THIS run's objective: lifetime_cost
    mode: their feasible designs by lifetime cost; min_capex mode: designs feasible apart from their own
    RTE floor, those reaching this run's rte_target first (by capex + O&M opex), then the near misses (by
    RTE shortfall), so a neighboring RTE target's run seeds this one; max_rte mode: designs feasible apart
    from their own RTE floor, highest RTE first."""
    m = objective_mode(opt)
    if m == 'lifetime_cost':
        return sorted([r for r in (rows or []) if r.get('feasible') and r.get('design')],
                      key=lambda r: r['lifetime_cost'])
    ok = [r for r in (rows or []) if r.get('design') and 'capex_total' in r and r.get('RTE') is not None
          and set(r.get('violations') or {}) <= {'rte'}]
    if m == 'max_rte':
        return sorted(ok, key=lambda r: (-r['RTE'], r['capex_total']))
    t = rte_floor(opt)
    return sorted(ok, key=lambda r: (r['RTE'] < t, max(t - r['RTE'], 0.0), r['capex_total']))


def seed_population(opt, popsize, seed_rows, seed_frac=0.3, x0=None, seed=0):
    """Initial DE population: up to seed_frac of it from the best feasible designs of seed_rows (earlier
    runs' log records, by lifetime cost; encoded with this run's bounds, duplicates dropped), the rest a
    scrambled Sobol sample of the bounds. Pinned variables (lower == upper) are not counted in the
    population size and not compared for duplicates. -> (popsize x n_free, n_vars) array"""
    from scipy.stats import qmc
    b = np.array(var_bounds(opt))
    integ = var_integrality(opt)
    n = len(b)
    n_pop = popsize * max(int(free_mask(opt).sum()), 1)
    feas = seed_ranked(seed_rows, opt)
    X, seen = [], set()
    for r in feas:
        if len(X) >= int(seed_frac * n_pop):
            break
        x = np.clip(encode(r['design'], opt), b[:, 0], b[:, 1])   # a seed outside this run's bounds: onto them
        x[integ] = np.round(x[integ])
        key = tuple(np.round(_unit(x, opt), 3))
        if key not in seen:
            seen.add(key)
            X.append(x)
    m = n_pop - len(X)
    if m > 0:
        S = b[:, 0] + qmc.Sobol(n, scramble=True, seed=seed).random(m) * (b[:, 1] - b[:, 0])   # pinned: lo == hi
        S[:, integ] = np.round(S[:, integ])
        X += list(S)
    X = np.array(X)
    if x0 is not None:
        X[-1] = np.asarray(x0, float)
    return X


def write_warm_seed(opt, log_dir, seed_rows):
    """Warm-start records (normalized x with this run's bounds, swing, volume factor) of the seed runs'
    sized designs -> <log_dir>/warm_seed.jsonl"""
    os.makedirs(log_dir, exist_ok=True)
    n = 0
    with open(os.path.join(log_dir, 'warm_seed.jsonl'), 'w') as fh:
        for r in seed_rows or []:
            if not (r.get('sizing_converged') and r.get('design') and r.get('swing') is not None):
                continue
            try:
                u = _unit(encode(r['design'], opt), opt).tolist()
            except (KeyError, TypeError, ValueError):
                continue
            fh.write(json.dumps(dict(u=u, swing=float(r['swing']), volume_factor=float(r['volume_factor']))) + '\n')
            n += 1
    return n


def population_diversity(pop, opt):
    """Spread of a DE population in normalized design variables (each variable scaled to its
    bounds): mean over the variables of the population's standard deviation. A uniform random
    population is ~0.29; a collapsed one -> 0."""
    b = np.array(var_bounds(opt), float)
    pop = np.asarray(pop, float)
    if pop.shape[-1] != len(b):                     # population of the searched variables only (pinned run)
        b = b[free_mask(opt)]
    lo, hi = b.T
    z = (pop - lo) / _span(lo, hi)
    return float(np.mean(np.std(z, axis=0)))


class StallStop:
    """Generation bookkeeping for run_de: best objective and population diversity per generation,
    and the stagnation stop: after min_gen generations, stop when the best objective has improved
    by less than stall_tol (relative) over the last stall_gens generations. nofeas_gens (0 = off): stop
    after that many generations without a feasible design (e.g. an RTE target no design reaches)."""

    def __init__(self, opt, stall_gens=12, stall_tol=0.0025, min_gen=20, nofeas_gens=0):
        self.opt, self.stall_gens, self.stall_tol, self.min_gen = opt, stall_gens, stall_tol, min_gen
        self.nofeas_gens = int(nofeas_gens or 0)
        self.best, self.diversity, self.reason, self.no_feasible = [], [], None, False

    def update(self, res):
        """-> info dict(gen, best, diversity, gain (relative improvement over the window or None),
        stop (bool), reason, no_feasible (stopped for want of a feasible design))"""
        self.best.append(float(res.fun))
        self.diversity.append(population_diversity(res.population, self.opt))
        g = len(self.best)
        gain = None
        if g > self.stall_gens:
            old = self.best[-1 - self.stall_gens]
            gain = (old - self.best[-1]) / max(abs(old), 1e-12)
        stop = bool(self.stall_gens and g >= self.min_gen and gain is not None and gain < self.stall_tol)
        if stop:
            self.reason = (f"stalled: best improved {gain * 100:.2f} % over the last {self.stall_gens} generations "
                           f"(< {self.stall_tol * 100:g} %)")
        if self.nofeas_gens and g >= self.nofeas_gens and self.best[-1] >= INFEASIBLE:
            stop, self.no_feasible = True, True
            self.reason = f"no feasible design after {g} generations"
        return dict(gen=g, best=self.best[-1], diversity=self.diversity[-1], gain=gain, stop=stop, reason=self.reason,
                    no_feasible=self.no_feasible)


def _accepts_info(cb):
    import inspect
    try:
        ps = [p for p in inspect.signature(cb).parameters.values()
              if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        return len(ps) >= 3 or 'info' in inspect.signature(cb).parameters
    except (TypeError, ValueError):
        return False


class _Pinned:
    """Objective over the free design variables only: fills in the pinned values (picklable)."""

    def __init__(self, f, x_pinned, free):
        self.f, self.x_pinned, self.free = f, np.asarray(x_pinned, float), np.asarray(free, bool)

    def full(self, x):
        xf = self.x_pinned.copy()
        xf[self.free] = x
        return xf

    def __call__(self, x):
        return self.f(self.full(x))


def run_de(base_cfg, opt, log_dir, maxiter=30, popsize=10, workers=20, seed=0, x0=None, tol=1e-3,
           callback=None, seed_rows=None, seed_frac=0.3, stall_gens=12, stall_tol=0.0025, min_gen=20,
           nofeas_gens=0):
    """differential_evolution over the run's design_vars (opt['design_vars'], else DESIGN_VARS)
    in a process pool (one thread per worker). seed_rows: log records of earlier runs: their best
    feasible designs seed up to seed_frac of the initial population (seed_population) and all their
    sized designs the sizing warm start (write_warm_seed).
    Stopping: maxiter generations, scipy's population-spread test (tol), or the stagnation stop
    (StallStop: after min_gen generations, best improved < stall_tol over stall_gens generations;
    stall_gens 0 / None = off), or no feasible design after nofeas_gens generations (0 = off).
    callback(xk, convergence) or callback(xk, convergence, info) once per
    generation (info: StallStop.update dict incl. the population diversity); returning True stops.
    The result gets .stall (the StallStop: best / diversity per generation, reason)."""
    import multiprocessing as mp
    from scipy.optimize import differential_evolution
    env = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    for k in env:
        os.environ[k] = '1'
    opt = apply_scenario(opt)
    obj = Objective(base_cfg, opt, log_dir)
    stall = StallStop(opt, stall_gens or 0, stall_tol, min_gen, nofeas_gens)
    # pinned variables (lower == upper bound): the search runs over the free ones only
    b = np.array(var_bounds(opt), float)
    free = free_mask(opt)
    if not free.any():                              # nothing to search: the one design
        x = b[:, 0].copy()
        f = obj(x)
        return SimpleNamespace(x=x, fun=f, nit=0, nfev=1, population=x[None, :], stall=stall,
                               message='every design variable pinned: one evaluation')
    fun = obj if free.all() else _Pinned(obj, b[:, 0], free)
    init = 'sobol'
    if seed_rows:
        init = seed_population(opt, popsize, seed_rows, seed_frac, x0=x0, seed=seed)[:, free]
        x0 = None                                   # already in the population
        if opt['sizing'].get('warm_start', True):
            write_warm_seed(opt, log_dir, seed_rows)
    if x0 is not None:
        x0 = np.asarray(x0, float)[free]
    with_info = callback is not None and _accepts_info(callback)

    def _gen(intermediate_result):                 # scipy >= 1.12: the whole population each generation
        info = stall.update(intermediate_result)
        user_stop = False
        if callback is not None:
            args = (np.copy(intermediate_result.x), intermediate_result.convergence)
            user_stop = bool(callback(*args, info) if with_info else callback(*args))
        return info['stop'] or user_stop
    try:
        with mp.get_context('spawn').Pool(workers) as pool:
            res = differential_evolution(fun, [tuple(v) for v in b[free]], integrality=var_integrality(opt)[free],
                                         maxiter=maxiter, popsize=popsize,
                                         seed=seed, x0=x0, tol=tol, polish=False, updating='deferred',
                                         workers=pool.map, init=init, callback=_gen)
        if not free.all():                          # full design vector (pinned values filled in)
            res.x_free = res.x
            res.x = fun.full(res.x)
        res.stall = stall
        if stall.reason:
            res.message = stall.reason
    finally:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return res


DETAILED = {'dz': 1 / 3, 'nrad': 5, 'dt_scale': 1.0, 'vane_rays': 2 ** 14, 'heater_ar_tol': 0.01, 'newton_tol': 1e-9}


def _every(yr):
    """'every 15.1 yr', or 'never' for no deposit there (an infinite interval; also 'inf' text from a JSON log)."""
    try:
        yr = float(yr)
    except (TypeError, ValueError):
        yr = None
    return f"every {yr:.1f} yr" if yr is not None and np.isfinite(yr) else 'never'


def summary(res):
    """Printable one-design report (multi-line str)."""
    d = res['design']
    L = [f"Design: liner {d['liner_side']*1e3:.0f} mm, powerstick {d['ps_side']*1e3:.0f} mm, L {d['L']:.2f} m, "
         f"block H {d['H_block']:.2f} m, flux {d['avg_flux']:.1f} W_t/cm2, shade {d['shade_thickness']/INCH:.2f} in, "
         f"insulation side {d['t_side']:.2f} / top {d['t_top']:.2f} m, bottom stack {d.get('L_bot', float('nan')):.2f} m, "
         f"T_max {d['T_max_C']:.0f} C" + (f", lead loss weight {d['lead_w']:.0f} $/MWh" if 'lead_w' in d else '')
         + (f", heater {d['heater_V']:.0f} V" if 'heater_V' in d else '')
         + (f", heater gap {d['heater_gap'] * 1e3:.0f} mm" if 'heater_gap' in d else '')]
    if res.get('error'):
        return '\n'.join(L + [f"FAILED: {res['error']}"])
    h = res.get('heater', {})
    if 'capex_total' not in res:
        return '\n'.join(L + [f"INFEASIBLE before sizing: {res.get('violations')} ({h.get('reason', '')})"])
    ff = res['flux_fresh']

    def _hcav_str(r):
        ca, cb = r.get('heater_cavity_a'), r.get('heater_cavity_b')
        if ca and cb and abs(ca - cb) > 1e-6:
            return f"{ca * 1e3:.0f} x {cb * 1e3:.0f} mm (hairpin)"
        return f"{r.get('heater_cavity_side', r['heater_cavity_D']) * 1e3:.0f} mm square"

    L += [
        f"Plant: {res['N_ps']} sticks + {res.get('N_h', res['N_ps'])} heaters ({res.get('layout', 'checkerboard')}), hot zone {res['D_hot']:.1f} m, tank {res['D_tank']:.1f} x {res['H_tank']:.1f} m; "
        f"stick cavity {math.pi * res['r_in'] / 2 * 1e3:.0f} mm square, cell outer radius {res['r_out']:.3f} m, T {res['T_min_C']:.0f}-{d['T_max_C']:.0f} C (shade-open sizing: "
        f"volume x{res['volume_factor']:.3f}, {res['sizing_runs']} runs{'' if res['sizing_converged'] else ', NOT converged'}); heater {res['heater'].get('P_heater', 0)/1e3:,.0f} kW, cavity {_hcav_str(res)} "
        f"(area_ratio {res['heater_area_ratio']:.2f})"
        + (f"; element {describe_heater(h['element'])}, {res.get('m_heater_kg', np.nan):,.0f} kg" if h.get('element') else ''),
        f"Layout: stick-heater spacing {res['pitch']:.3f} m, block walls " + ', '.join(f"{k} {v*1e3:.0f}" for k, v in res['webs'].items())
        + " mm",
        *([f"Floor (design-day air {res.get('v_air', float('nan')):.1f} m/s): max {res['T_floor_max_C']:.0f} C, "
           f"column hot spot {res['T_floor_col_C']:.0f} C; foundation {res['foundation_kPa']:.0f} kPa"]
          if 'T_floor_col_C' in res else []),
        f"Cycle: charge {res['t_charge_hr']:.1f} h, hold {res['t_hold_hr']:.1f} h, discharge {res['t_discharge_hr']:.1f} h clean / "
        f"{res['t_discharge_deg_hr']:.1f} h at 2x life-mean wear; energy vs target {res['energy_mismatch']*100:+.1f}% (clean); "
        f"insulation heat loss {res['loss_pct_day']:.2f} %/day of the stored heat (cycle average)"
        + (f"; standby {res['E_standby_MWh_day']:,.1f} MWh/day of grid electricity during a hold"
           if 'E_standby_MWh_day' in res else ''),
        *([f"Standing loss (insulation + heater leads, design-cycle average): {res['standing_pct_day']:.2f} %/day of "
           f"the stored heat, {res['standing_MWh_day']:,.1f} MWh/day of grid electricity ("
           + ', '.join(f"{k.replace('_', ' ')} {v:,.0f}" for k, v in res['standing_parts_MWh'].items())
           + " MWh per cycle)" + (f"; cap {res['standing_max']:.2f} %/day" if res.get('standing_max') else '')]
          if 'standing_pct_day' in res else []),
        f"Per stick: {res['E_stick_fresh_kWh']:,.0f} kWh clean, {0.5*(res['E_stick_fresh_kWh']+res['E_stick_deg_kWh']):,.0f} kWh "
        f"life average ({res['E_stick_deg_kWh']:,.0f} kWh at "
        + (f"deposit {res['d_cell_end_nm']:.3f} nm cells / {res['d_bare_end_nm']:.3f} nm bare"
           if res.get('deposition_model', 'linear') == 'film' else
           f"D_cell {res['D_cell_end']:.3f} / D_bare {res['D_bare_end']:.3f}")
        + f" = 2x life-mean wear); deposition {res['dep_nm_per_cycle']*1e3:.2f} pm/cycle"
        + {'bare': ' (bare area only: cells clean)', 'none': ' (switched off)'}.get(res.get('deposition_surfaces'), ''),
        f"Maintenance: {res['n_rep']} cell replacements ({_every(res['rep_interval_yr'])}), "
        f"{res['n_clean']} bare-area cleanings besides ({_every(res['clean_interval_yr'])})",
        f"Flux (clean): {ff.get('frac_above', 0)*100:.0f}% of stick-in time above target, {ff.get('frac_band', 0)*100:.0f}% at "
        f"target, {ff.get('frac_below', 0)*100:.0f}% below; std {ff.get('flux_std', 0):.2f} W_t/cm2, rms about target "
        f"{ff.get('flux_rms_dev', 0):.2f}, max {ff.get('flux_max', 0):.1f}, end {ff.get('flux_end', 0):.1f}",
        f"Per cycle: out {res['E_out_MWh']:,.0f} MWh AC - fans {res['E_floor_fan_MWh']:,.1f} "
        f"floor (charge + discharge) / {res['E_rej_fan_MWh']:,.1f} heat rejection (sticks) = {res['E_net_MWh']:,.0f} MWh net; "
        f"in {res['E_in_MWh']:,.0f} MWh for the heat the sticks take"
        + (f"; all AC bought {res['E_in_all_MWh']:,.0f} MWh, net {res['E_net_all_MWh']:,.0f} MWh" if 'E_in_all_MWh' in res else ''),
        f"Round trip (conversion: heater supply, inverters, cells, stick, parasitic loads): {res['RTE']*100:.2f}% net "
        f"({res['RTE_gross']*100:.1f}% before parasitic loads)"
        + (f"; {res['RTE_hold']*100:.2f}% with every loss of the design cycle ({res['t_hold_hr']:.0f} h hold)"
           if 'RTE_hold' in res else ''),
        f"Capex ${res['capex0']/1e6:.1f}M initial (incl. soft costs): " + ', '.join(
            f"{k.split(' (')[0]} ${v/1e6:.1f}M" for k, v in res['capex_lines'].items())
        + f"; inverters {res['inverter_kW']/1e3:.1f} MW, interconnect {res['interconnect_kW']/1e3:.1f} MW "
        f"(charge {res['P_charge_ac_kW']/1e3:.1f} MW); cell replacement ${res['rep_cost']/1e6:.1f}M each"
        + (f"; heater element ${res['heater_cost_each']:,.0f} each" if 'heater_cost_each' in res else '')
        + (f"; cost scenario {res['cost_scenario'].upper()}" if res.get('cost_scenario') else ''),
        f"CAPEX ${res['capex0']/1e6:,.1f}M installed; OPEX over the life"
        + (f" (present value at {res['discount_rate']*100:g}%)" if res.get('discount_rate') else '')
        + f": O&M ${(res['capex_total'] - res['capex0'])/1e6:,.1f}M (cell replacements, cleanings)"
        + ('' if res.get('objective_mode') in ('min_capex', 'max_rte') else
           f" + electricity ${res['loss_cost']/1e6:,.1f}M (energy lost at the price); objective (capex + opex) "
           f"${res['lifetime_cost']/1e6:,.1f}M")
        + ('; objective (capex + O&M opex) ' + f"${res['capex_total']/1e6:,.1f}M"
           if res.get('objective_mode') in ('min_capex', 'max_rte') else '')
        + f"; energy lost over the life {res.get('E_lost_life_MWh', float('nan')):,.0f} MWh"
        + (f"; RTE floor {res['rte_floor']*100:.2f}%" if res.get('rte_floor') else '')
        + ('' if res['feasible'] else f"  INFEASIBLE {res['violations']}"),
    ]
    return '\n'.join(L)


def pareto(rows, allow=('rte',)):
    """Non-dominated designs (min capex_total, max RTE) among rows whose only violations
    are in `allow` (the RTE floor does not disqualify a design from the front)."""
    ok = [r for r in rows if 'capex_total' in r and set(r.get('violations') or {}) <= set(allow)]
    ok.sort(key=lambda r: (r['capex_total'], -r['RTE']))
    front, best = [], -np.inf
    for r in ok:
        if r['RTE'] > best:
            front.append(r)
            best = r['RTE']
    return front


def evaluate(design, base_cfg, opt, fidelity=None, quiet=True):
    """evaluate_design with optional fidelity override (e.g. DETAILED), stdout silenced."""
    o = merge(opt, {'fidelity': fidelity}) if fidelity else opt
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = evaluate_design(design, base_cfg, o)
    res['f'] = objective_from(res)
    return res
