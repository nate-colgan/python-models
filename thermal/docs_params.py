"""Appendix C of the model documentation: every parameter assumption in one table.

Each entry: (parameter, what it is, value or correlation, source, importance 1-5, confidence 1-5). The value is
a string or a function of the document context (ctx: base_cfg = the example case's input-file config, opt = the
optimizer inputs with the cost scenario applied), so numbers stay current with the inputs. Importance and
confidence are rough judgments made before the sensitivity study; sources and ratings reviewed and corrected
by Nate in the 2026-12-10 documentation (his edits are kept here). Edit the ratings and sources here.

  importance  5 = first-order effect on capex, RTE or feasibility; 1 = negligible
  confidence  5 = measured or vendor data for this material / part; 4 = published data or a standard;
              3 = engineering estimate with some basis; 2 = rough estimate; 1 = placeholder
"""
from .cost_scenarios import SCENARIOS


def _get(d, path, default=None):
    for k in path.split('.'):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _f(v, fmt='{:g}', unit=''):
    if v is None:
        return 'None'
    if isinstance(v, (list, tuple)):
        return ' / '.join(_f(x, fmt) for x in v) + (f" {unit}" if unit else '')
    try:
        return fmt.format(v) + (f" {unit}" if unit else '')
    except (ValueError, TypeError):
        return f"{v}{' ' + unit if unit else ''}"


def _heater_V(ctx):
    """Heater supply voltage: the heater_V design variable's bounds (else the scenario values)."""
    dv = {v[0]: v for v in (_get(ctx['opt'], 'design_vars') or [])}
    if 'heater_V' in dv:
        return f"design variable {dv['heater_V'][1]:g}-{dv['heater_V'][2]:g} V"
    vals = ' / '.join(_f(_get(SCENARIOS[s], 'heater.voltage')) for s in ('pilot', 'foak', 'noak'))
    return f"Pilot / FOAK / NOAK: {vals} V"


def _tank_defaults():
    from .tank import TANK_DEFAULTS
    return TANK_DEFAULTS


def O_(path, unit='', fmt='{:g}', scale=1.0, note=''):
    """Value from the optimizer inputs (scenario applied)."""
    def f(ctx):
        v = _get(ctx['opt'], path)
        v = v * scale if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None else v
        return _f(v, fmt, unit) + ((note if note.startswith(',') else f" {note}") if note else '')
    return f


def Y_(path, unit='', fmt='{:g}', scale=1.0, note=''):
    """Value from the example case's input-file config."""
    def f(ctx):
        v = _get(ctx['base_cfg'], path)
        v = v * scale if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None else v
        return _f(v, fmt, unit) + (f" {note}" if note else '')
    return f


def S_(path, unit='', fmt='{:g}', inputs=True):
    """Pilot / FOAK / NOAK values of a cost-scenario key (+ the inputs-cell value used without a scenario)."""
    def f(ctx):
        vals = ' / '.join(_f(_get(SCENARIOS[s], path), fmt) for s in ('pilot', 'foak', 'noak'))
        out = f"Pilot / FOAK / NOAK: {vals}{' ' + unit if unit else ''}"
        if inputs:
            raw = _get(ctx.get('opt_inputs') or {}, path)
            if raw is not None:
                out += f" (no scenario: {_f(raw, fmt)})"
        return out
    return f


def G_(key, unit=''):
    """Gas director setting (input-file section gas_curtain, code defaults filled in)."""
    def f(ctx):
        from .gas_curtain import settings
        return _f(settings(ctx['base_cfg'])[key], unit=unit)
    return f


def _D_(key, what):
    """Degradation level D with the deposit and the effect it stands for (D = deposit / d_dead, linear)."""
    def f(ctx):
        D, d_dead = _get(ctx['opt'], f'deposition.{key}'), _get(ctx['opt'], 'deposition.d_dead_nm')
        return f"{D:g} ({D * d_dead:g}nm, {D * 100:g}% {what})"
    return f


# (group, [(parameter, what it is, value, source, importance, confidence), ...])
PARAMS = [
    ('Product and operation', [
        ('P_rated', 'plant AC export rating', O_('P_rated', 'MW', scale=1e-6, note='(batch: Pilot 1, NOAK 25 MW)'),
         'product definition', 5, 5),
        ('duration_hr', 'discharge time at the rated power (energy target)', O_('duration_hr', 'h'),
         'product definition', 5, 5),
        ('charge_hr', 'design charge time; sizes the heater power', O_('charge_hr', 'h', note=', could vary'),
         'Product definition', 4, 4),
        ('cycles_per_year', 'cycle length (sets the hold time and the number of cycles)',
         lambda c: f"{8760 / c['opt']['economics']['cycles_per_year']:.0f} h cycle, "
                   f"{c['opt']['economics']['cycles_per_year']:.1f} cycles/yr; batch modes daily / weekly / monthly",
         "Assume constant cycling, real dispatch unknown", 4, 2),
        ('lifetime_yr', 'plant life', O_('economics.lifetime_yr', 'yr'), 'Product definition', 3, 3),
        ('synchronous operation', 'every stick and heater cell runs the same cycle at the same time',
         'all cells identical (one stick cell + one heater cell)', 'model simplification (Nate: not pursued yet)',
         3, 3),
    ]),
    ('Economics', [
        ('eta_in', 'heater power supply efficiency (AC -> heater)', S_('economics.eta_in'),
         'Fourth Power cost model v6 (cost_scenarios.py)', 3, 3),
        ('eta_out', 'inverter efficiency (DC -> AC)', S_('economics.eta_out'), 'cost model v6', 4, 4),
        ('soft_cost_frac', 'tax, freight, soft costs on capex and O&M', S_('economics.soft_cost_frac'),
         'cost model v6', 4, 2),
        ('discount_rate', 'real discount rate for the opex (present value)', O_('economics.discount_rate'),
         'Nate estimate', 3, 2),
        ('elec_price', 'electricity price, price runs only (charge and discharge)', O_('economics.elec_price', '$/MWh'),
         'scenario input', 3, 2),
        ('standing_max', 'cap on the standing loss in RTE-target / max-RTE runs',
         '1 %/day of the stored heat (STANDING_MAX in [opt_batch])',
         'Nate input', 4, 2),
        ('rte_tol', 'RTE-target band width', O_('objective.rte_tol', note='(0.1 point)'), 'Nate', 1, 5),
    ]),
    ('TPV cells and powerstick', [
        ('cell model', 'cell efficiency model per scenario',
         "Pilot: quadratic fit in emitter T with flux derate (John's 1eV current cell model); FOAK / NOAK: "
         "Sylvia's optimized 2-junction tandem model: FOAK bull (her Dec 7 v3, cells.case 2J_SS), NOAK bear "
         "(her Dec 9 v4, cells.case 2J_SS_bear)",
         'John, Sylvia Spruytte; NOAK bear: Nate 2026-12-24', 5, 3),
        ('2J_SS parameters', 'tandem cell model inputs',
         'bull: blackbody emitter, view factor 1, R_sub 0.98, f_parasitic 0.10, Voc = Eg - 0.2 V, -2 mV/K, '
         'diode maximum power point, R_th 0.5 K cm2/W, 25 C sink; bear: gray 0.88 emitter, 10% of the above-gap '
         'light reflected, f_parasitic 0.10 / 0.90, Voc = Eg - 0.3 V, fill factor 0.85, otherwise as bull',
         'Sylvia spec, docs/tpv_ss_tandem_cell_spec.md; v4: docs/Sylvia_v4_cell_model.md', 5, 3),
        ('cell emissivity table', 'absorptance per band: active / bare / inactive area',
         lambda c: '; '.join((f"{b[0][0]:g}-bandgap" if i == 0 else f"bandgap-{b[0][1]:g} um")
                             + f": {b[1]:g} / {b[2]:g} / {b[3]:g}"
                             for i, b in enumerate((_get(c['base_cfg'], 'emissivity_tables') or [{}])[0].get('value', []))),
         'Nate input file, based on convos with John, Alex on cell and Au emissivity (2J_SS replaces the active-cell '
         'values with its own)', 4, 3),
        ('f_bare', 'bare fraction of the stick face', Y_('powerstick.f_bare'), 'input file (design estimate)', 3, 3),
        ('f_active', 'active fraction of the cell-covered face', Y_('powerstick.f_active'),
         'input file (design estimate)', 4, 3),
        ('cooling_temp', 'module coolant temperature',
         lambda c: (f"{_get(c['base_cfg'], 'powerstick.cooling_temp') - 273.15:.0f} C (input file); NOAK "
                    f"{_get(SCENARIOS['noak'], 'powerstick.cooling_temp_C'):g} C (scenario)"),
         'input file; NOAK 40 C: Nate 2026-12-24', 2, 4),
        ('bare_temp_rise', 'bare stick areas and the bottom cap run this much above the coolant (fixed offset; '
                           'a thermal resistance could replace it later); sets the default bottom-cap T',
         lambda c: f"{float(_get(c['base_cfg'], 'powerstick.bare_temp_rise') or 25.0):.0f} K",
         'Nate (2026-12-10); bare-area T not used elsewhere yet (stick emission neglected)', 1, 3),
        ('cell_per_cm2', 'cell cost per cm2 of cell-covered face (also each replacement)',
         S_('costs.cell_per_cm2', '$/cm2', '{:.3g}'), 'cost model v6 (Pilot = all-in module cost)', 5, 2),
        ('stick_per_m, stick_fixed', 'stick body cost per m and per stick',
         lambda c: S_('costs.stick_per_m', '$/m')(c) + '; ' + S_('costs.stick_fixed', '$/stick')(c),
         'Nate assumption', 2, 1),
        ('ps_liner_gap', 'minimum stick-to-liner clearance per side', O_('geometry.ps_liner_gap', 'm'),
         'Nate assumption', 2, 3),
    ]),
    ('Carbon deposition and maintenance', [
        ('deposition rate', 'carbon deposit rate on the stick',
         'graphite sublimation pressure (Brewer) x C-in-argon diffusion x CFD correction factor, '
         'D = 1e-5 (T/298)^1.75 x 3.5 m2/s',
         "vapor pressure: Brewer et al.; x3.5 convection factor: Nate's CFD (shape-dependent, probably conservative)",
         4, 2),
        ('deposit optics', 'effect of the deposit on the cells (below-gap absorptance up, part of the above-gap '
         'light absorbed) and on the gold inactive and bare areas (emissivity up); 1 nm = 200 ng/cm2 (2.0 g/cm3 film)',
         lambda c: (f"thin-film fits, {_get(c['opt'], 'deposition.cell_front', 'coated')} cells; at 1 nm and 2000 C: "
                    "below-gap absorptance +0.020, 2.2% of the above-gap light lost (x1.1 for tandems), gold "
                    "emissivity +0.0019" if _get(c['opt'], 'deposition.model', 'film') == 'film'
                    else f"linear: cells dead at {_get(c['opt'], 'deposition.d_dead_nm'):g} nm, emissivity to "
                         f"{_get(c['opt'], 'deposition.emis_end'):g}"),
         'transfer-matrix thin-film optics, amorphous carbon (Hagemann), evaporated gold (Olmon); '
         'docs/carbon_deposit_optical_model.md (2026-12-30)', 4, 2),
        ('cell_replace_nm', 'cells replaced when their deposit reaches this', O_('deposition.cell_replace_nm', 'nm'),
         'assumption (1 nm = the old 10 % occlusion point)', 4, 2),
        ('bare_clean_nm', 'bare area (gold; gas directors with the curtain on) cleaned at this deposit',
         O_('deposition.bare_clean_nm', 'nm'), 'Assumption, need to keep gold-coated areas very clean', 2, 1),
        ('optical_factor', 'multiplier on the deposit in the optics (amorphous carbon 1, graphite-like ~4)',
         O_('deposition.optical_factor'), 'deposit optics note; the MTR deposition test is meant to set it', 3, 2),
        ('bare_clean_per_stick', 'cost per stick per bare-area cleaning', O_('costs.bare_clean_per_stick', '$'),
         'Assumption', 2, 1),
        ('no deposition while retracted', 'stick out and door closed during charge and hold',
         'no deposit, no door heat loss modeled', 'assumption (door loss to be added later)', 3, 3),
    ]),
    ('Gas director (option, off by default)', [
        ('gas director f_bare', 'bare stick fraction with gas directors (replaces f_bare)', G_('f_bare'),
         "Nate's gas director spec (docs/gas_director_implementation.md)", 4, 2),
        ('f_gap', 'curtain gap (supply + return slots) fraction of the stick face', G_('f_gap'), 'Nate spec', 3, 2),
        ('gap_emissivity', 'curtain gap absorptance, every band, never darkens', G_('gap_emissivity'),
         'Nate spec (open slot taken as black)', 2, 3),
        ('supply_fraction', 'share of the gap that is supply slot', G_('supply_fraction'), 'Nate spec', 1, 3),
        ('velocity', 'argon velocity at the supply slot exit', G_('velocity', 'm/s'), 'Nate spec (CFD case)', 2, 2),
        ('dp', 'blower pressure rise (slots, ducts, cooler, filter)', G_('dp', 'Pa'), 'Nate spec (assumption)', 2, 1),
        ('eta_blower', 'blower efficiency', G_('eta_blower'), 'Nate spec', 1, 3),
        ('cell_deposition_factor', 'deposit on the cells / without the gas director (bare area unchanged)',
         lambda c: G_('cell_deposition_factor')(c) + '; deposition batch also 0.1 and 0.01',
         'CFD estimate, 1 mm slots at 5 m/s (Nate spec); swept, not modeled', 5, 1),
    ]),
    ('Radiation surfaces', [
        ('graphite emissivity, emitter', 'liner inner face the cells see', Y_('graphite_emissivity.emitter'),
         'measured IG210 spectral (Hi-TRACE, Zenodo 6033315), T-independent, 0.948 -> 0.526 over 1-20 um', 5, 4),
        ('graphite emissivity, gray', 'every other graphite surface', Y_('graphite_emissivity.gray'),
         'Planck mean of IG210 (0.845-0.917 over 1000-2600 C)', 3, 4),
        ('shade surface emissivity', 'RGF vane faces and liner-bottom pad', Y_('shade.surface_emissivity'),
         'input file (estimate for hot rigid graphite felt)', 3, 3),
        ('liner', 'liner material and wall thickness',
         lambda c: f"{_get(c['base_cfg'], 'liner_material')}, {_get(c['base_cfg'], 'powerstick.liner_thickness') * 1e3:g} mm",
         'Assumption of future liner development (thin plates) Also considering grafoil cylinder', 3, 2),
        ('shade thickness', 'RGF vane thickness', '3 in (pinned: cost and RTE flat across 1/4-6 in)', 'Sensitivity study',
         2, 4),
        ('vane gaps', 'closed corner gap / open clearance',
         lambda c: f"{_get(c['base_cfg'], 'shade.corner_gap') * 1e3:.2f} / {_get(c['base_cfg'], 'shade.vane_clearance') * 1e3:g} mm",
         'input file', 2, 3),
    ]),
    ('Storage medium', [
        ('storage carbon block density', 'block density (baked carbon at FOAK / NOAK)', '1450 kg/m3, constant',
         'Colin, anode block source?', 5, 2),
        ('storage carbon block cp', 'block specific heat', '2000 J/kg K, constant',
         'Estimate for typical Carbon material', 5, 2),
        ('storage carbon block k', 'block conductivity', '20 W/m K, constant',
         'Colin, anode block source?', 4, 2),
        ('iso graphite properties', 'iso_graphite block and columns',
         'rho 1860 kg/m3; cp Entegris fit (~2050-2180 J/kg K at 1700-2500 C); k table 115 -> 34 W/m K (20-2400 C)',
         'Entegris data', 3, 4),
        ('storage_graphite_per_kg', 'storage block price', S_('tank_costs.storage_graphite_per_kg', '$/kg'),
         'cost model v6 (FOAK / NOAK = baked anode-type carbon)', 5, 3),
        ('petcoke price', 'petcoke bed price', '$0.25/kg, every scenario', 'Cost model', 3, 3),
        ('petcoke bed k', 'effective bed conductivity',
         'VDI Heat Atlas D6.3 (Zehner-Bauer-Schlunder + radiation), phi 0.0077, C_f 1.25, argon 1 atm',
         'Claude', 3, 3),
        ('petcoke fill', 'solid fraction of the bed', '25 mm spheres 0.62; 25 + 2 mm mix 0.80',
         'random packing of spheres; mix estimate', 3, 3),
        ('Janssen wall load', 'bed pressure on the cavity walls', 'mu 0.3, K 0.4', 'typical granular values (Claude)', 2, 2),
        ('T_cap_C', 'block T_max cap',
         lambda c: O_('geometry.T_cap_C', 'C')(c) + f" (heater max {_get(c['base_cfg'], 'heater.max_temperature') - 273.15:.0f} C)",
         'Nate, maybe not needed', 4, 3),
        ('T_min_floor_C', 'lowest allowed T_min', O_('geometry.T_min_floor_C', 'C'), 'Nate, maybe not needed', 2, 3),
        ('swing limits', 'allowed T_max - T_min',
         lambda c: f"{c['opt']['geometry']['swing_min']:g}-{c['opt']['geometry']['swing_max']:g} C", 'Nate, maybe not needed', 2, 2),
        ('min_wall', 'minimum carbon block wall between cavities', O_('geometry.min_wall', 'm'), 'Nate (structural guess)',
         3, 2),
    ]),
    ('Heater', [
        ('heater voltage', 'DC supply voltage at full power: the design variable heater_V (the scenario values only '
         'fill in designs without it)', _heater_V,
         'Colin; design variable 60-1000 V: Nate 2026-12-22', 3, 3),
        ('element', 'tube element: wall / OD up to wall_max / wall_ratio OD, fixed wall above; legs in series',
         lambda c: (f"wall/OD {_get(c['base_cfg'], 'heater.wall_ratio'):g}"
                    + (f" to {_get(c['base_cfg'], 'heater.wall_max') / _get(c['base_cfg'], 'heater.wall_ratio') * 1e3:.0f} mm OD, "
                       f"{_get(c['base_cfg'], 'heater.wall_max') * 1e3:g} mm wall above"
                       if _get(c['base_cfg'], 'heater.wall_max') else '')
                    + f", {_get(c['base_cfg'], 'heater.legs')} leg"),
         'Nate guess, based on Demo; fixed 5 mm wall above 50 mm OD: Nate 2026-12-22', 2, 2),
        ('heater type', "element type: 'tube' (one graphite tube) or 'hairpin' (two legs + CFC bus bar, rectangular "
         "cavity)", lambda c: str((c['opt'].get('heater') or {}).get('type') or _get(c['base_cfg'], 'heater.type') or 'tube'),
         'hairpin option: Nate 2026-12-24', 2, 2),
        ('cfc_per_kg', 'CFC price (hairpin bus bar)', O_('costs.cfc_per_kg', '$/kg', note='(every scenario)'),
         'US retail plate prices found online (Claude); Chinese volume $13-40/kg', 1, 1),
        ('heater graphite resistivity', 'element resistivity vs T',
         'Mersen data 18-2002 C (min ~10.2 uOhm m near 950 C), extrapolated linearly above (12.2 at 2600 C)',
         'Mersen 2020 data; extrapolation above 2002 C', 3, 4),
        ('heater max temperature', 'element surface limit', lambda c: f"{_get(c['base_cfg'], 'heater.max_temperature') - 273.15:.0f} C", 'Nate input', 4, 3),
        ('max_power_per_m', 'heater power cap per m of block height', Y_('heater.max_power_per_m', 'W/m'),
         'Nate input, probably not needed', 1, 2),
        ('heater_arc_V_per_in', 'arcing clearance across the heater gap', O_('geometry.heater_arc_V_per_in', 'V/in'),
         'estimate for hot argon (Colin) was 7.5; 1000 (effectively off) by Nate 2026-12-22 to find the best voltage', 3, 2),
        ('heater_gap_mech', 'mechanical heater -> cavity wall clearance (the gap is the larger of this and the arc '
         'clearance)', O_('geometry.heater_gap_mech', 'm'), 'Nate 2026-12-22', 3, 2),
        ('heater_fixed', 'per-heater machining, terminals, assembly, install',
         S_('costs.heater_fixed', '$/heater'), 'Roughly based on graphite cost, cost model',
         2, 2),
        ('iso_graphite_per_kg', 'iso graphite price (columns, heater elements)',
         S_('costs.iso_graphite_per_kg', '$/kg'), 'cost model v6', 3, 2),
    ]),
    ('Heater leads (lead table, [opt_leads])', [
        ('lead zones', 'hot -> cold lead materials', 'graphite / tungsten / passive copper with a water-cooled clamp',
         'Sensitivity analysis, also tried stainless and molybdenum, water cooled Copper, and skipping zones', 2, 3),
        ('lead material costs', 'material prices',
         'W $2.5M/m3 (~$130/kg), Cu $0.11M/m3 (~$12/kg), graphite at the heater graphite price',
         'Placeholders (Claude)', 2, 2),
        ('tungsten minimum diameter', 'W bar minimum', '25 mm', 'Nate guess', 2, 2),
        ('lead joints', 'specific contact resistance and insert depth',
         'graphite-W WC bond ~0; W-Cu louver joint 20 uOhm cm2 (actuated), insert 1.5 D', 'Nate (typical vendor values, Claude)',
         2, 2),
        ('actuated joint max temp', 'Max Cu temp at W interface', '<= 150 C', 'Electrical contact materials (Claude)',
         2, 2),
    ]),
    ('Tank, insulation and foundation', [
        ('Thermax k', 'insulation conductivity', 'k = 0.04916 exp(0.0011 T[C]) W/m K', 'FP materials property spreadsheet',
         5, 4),
        ('Thermax density', 'insulation density', Y_('tank.thermax.rho', 'kg/m3'), 'vendor', 2, 4),
        ('column creep', 'graphite column allowable stress',
         lambda c: (f"sigma_ref {_get(c['base_cfg'], 'tank.columns.sigma_ref') / 1e6:.2f} MPa at "
                    f"{_get(c['base_cfg'], 'tank.columns.T_ref'):g} C, n {_get(c['base_cfg'], 'tank.columns.n'):g}, "
                    f"Q {_get(c['base_cfg'], 'tank.columns.Q_kcal'):g} kcal/mol"),
         '1% creep strain in 30 yr; Mike. Extrapolated from Merson-2020', 4, 3),
        ('f_3D', '3-D correction on the 1-D column heat leak', Y_('tank.columns.f_3D'), 'FEA calibration (Nate)',
         3, 3),
        ('f_foot', 'column-foot heat / 1-D column heat (floor hot spot)', Y_('tank.columns.f_foot'),
         'FEA, hot spot at the outlet column', 2, 3),
        ('column geometry', 'graphite column thickness / hot-face width / foot width',
         lambda c: f"{_get(c['base_cfg'], 'tank.columns.thickness'):g} / {_get(c['base_cfg'], 'tank.columns.w_max'):g} / "
                   + (f"{_get(c['base_cfg'], 'tank.columns.w_min'):g} m" if _get(c['base_cfg'], 'tank.columns.w_min')
                      else "set by buckling (no minimum width); round below the thickness"),
         'input file (v3 design); foot from buckling, round sections: Nate 2026-12-23', 2, 3),
        ('storage-block brick', 'brick length x width; each rests on 2 columns, so one column carries at most half '
         'a brick (area per column = the smaller of that and the w_max creep capacity)',
         lambda c: (f"{_get(c['base_cfg'], 'tank.columns.block_length'):g} x "
                    f"{_get(c['base_cfg'], 'tank.columns.block_width'):g} m"
                    if _get(c['base_cfg'], 'tank.columns.block_length') else 'none (capacity area)'),
         'rule: Nate 2026-12-23; size a placeholder (Claude)', 4, 1),
        ('column buckling', 'Euler check at the neck over L_bot: graphite modulus, effective-length factor, '
         'required margin (the neck grows to meet it)',
         lambda c: (f"E {_get(c['base_cfg'], 'tank.columns.E_graphite', 10e9) / 1e9:g} GPa, K "
                    f"{_get(c['base_cfg'], 'tank.columns.buckling_K', 1.0):g}, P_cr >= "
                    f"{_get(c['base_cfg'], 'tank.columns.buckling_sf', 3.0):g} F"),
         'check: Nate 2026-12-23; E (ISO-68 class), K and margin placeholders (Claude)', 3, 2),
        ('oxide posts', 'oxide material, allowable and graphite-oxide joint T; graphite flare; the post section is '
                        'the larger of F / sigma_ox and the graphite section at T1 (never narrower than the column '
                        'base, Nate 2026-12-31)',
         lambda c: (f"{_get(c['base_cfg'], 'tank.columns.oxide', 'dense_alumina')}, "
                    f"{_get(c['base_cfg'], 'tank.columns.sigma_ox') / 1e6:g} MPa, joint at "
                    f"{_get(c['base_cfg'], 'tank.columns.T1'):g} C; flare "
                    + (f"{_get(c['base_cfg'], 'tank.columns.flare_angle'):g} deg"
                       if _get(c['base_cfg'], 'tank.columns.flare_angle', None) else 'off')),
         'input file; dense alumina and 45 deg flare: Nate 2026-12-21; 10 MPa an estimate (no creep data)', 2, 2),
        ('base RGF sheet', 'rigid graphite felt under the whole storage zone (between the block and the column tops '
                           'and bottom Thermax): thickness, density, allowable bearing under the column heads',
         lambda c: (lambda r: f"{float(r['thickness'] or 0) * 1e3:.1f} mm, {r['rho']:g} kg/m3, "
                              f"{r['sigma_allow'] / 1e6:g} MPa")(
             dict(_tank_defaults()['base_rgf'], **(_get(c['base_cfg'], 'tank.base_rgf') or {}))),
         'thickness: Nate 2026-12-26 (2 in); density and allowable placeholders (Claude)', 3, 2),
        ('floor limit', 'floor design temperature limit', Y_('tank.floor.T_limit_design', 'C', note='(API 650 Annex M: 200 C)'),
         'design choice under API 650. Headroom to allow for LOCA transient, maybe not needed', 3, 2),
        ('floor cooling', 'floor air velocity (sized per design: the lowest meeting the floor limit on the '
                          'design day), fan efficiency, fins',
         lambda c: ((f"sized {_get(c['base_cfg'], 'tank.floor.v_air_min') or 1:g}-"
                     f"{_get(c['base_cfg'], 'tank.floor.v_air_max') or 20:g} m/s"
                     if _get(c['base_cfg'], 'tank.floor.v_air_auto', True) else
                     f"{_get(c['base_cfg'], 'tank.floor.v_air'):g} m/s fixed") + f", eta_fan {_get(c['base_cfg'], 'tank.floor.eta_fan'):g}, "
                    f"fins {_get(c['base_cfg'], 'tank.floor.fin_h') * 1e3:g} mm at {_get(c['base_cfg'], 'tank.floor.fin_pitch') * 1e3:g} mm pitch"),
         'input file; air speed sized per design since 2026-12-10 (was fixed, not optimized)', 2, 3),
        ('ambient', 'annual-mean ambient / design-day floor air',
         lambda c: f"{_get(c['base_cfg'], 'tank.T_amb'):g} / {_get(c['base_cfg'], 'tank.T_air_design'):g} C",
         'site assumption', 2, 3),
        ('shell heat transfer', 'shell to ambient h, emissivity; headspace h',
         lambda c: (f"{_get(c['base_cfg'], 'tank.shell.h_out'):g} W/m2K, {_get(c['base_cfg'], 'tank.shell.emissivity'):g}; "
                    f"{_get(c['base_cfg'], 'tank.shell.h_headspace'):g} W/m2K"), 'Nate assumption, based on FEA', 2, 3),
        ('soil_allowable', 'foundation bearing limit', Y_('tank.soil_allowable', 'kPa', scale=1e-3), 'site assumption (Claude)', 3, 2),
        ('foundation layers', 'HT slab / cellular glass / structural mat',
         lambda c: (f"{_get(c['base_cfg'], 'tank.foundation.slab_t'):g} / {_get(c['base_cfg'], 'tank.foundation.cellular_glass_t'):g} / "
                    f"{_get(c['base_cfg'], 'tank.costs.mat_thickness'):g} m"), 'Placeholders, based on FEA', 2, 2),
        ('hung_kg_per_pair', 'mass hung from the deck per stick + heater pair',
         Y_('tank.foundation.hung_kg_per_pair', 'kg'), 'placeholder', 1, 1),
        ('headspace and clearances', 'stick withdrawal headspace, deck allowance, shell clearance',
         lambda c: f"H_wd = L + t_top, H_deck {_get(c['base_cfg'], 'tank.H_deck'):g} m, c_shell {_get(c['base_cfg'], 'tank.c_shell'):g} m",
         'input file (H_wd marked assumption)', 2, 3),
        ('tank size limits', 'tank diameter / height', lambda c: f"{c['opt']['limits']['D_tank_max']:g} / {c['opt']['limits']['H_tank_max']:g} m",
         'Claude', 3, 2),
        ('tank steel', 'shell, bottom, roof (field-erected) / deck',
         lambda c: f"{_get(c['opt'], 'tank_costs.steel_per_t'):g} / {_get(c['opt'], 'tank_costs.deck_per_t'):g} $/t (scenarios: 5030)",
         'cost model v6 / inputs', 4, 3),
        ('Thermax price', 'insulation price', O_('tank_costs.thermax_per_kg', '$/kg'), 'Cost model', 4, 3),
        ('base RGF price', 'RGF board price (base sheet)',
         lambda c: f"{_get(c['opt'], 'tank_costs.base_rgf_per_m3') or _tank_defaults()['costs']['base_rgf_per_m3'][1]:,.0f} $/m3",
         "placeholder: the shade vanes' RGF price (Claude)", 3, 1),
        ('floor, slab, mat', 'floor plate + fins / HT slab / structural mat',
         lambda c: (f"{_get(c['opt'], 'tank_costs.floor_per_m2'):g} $/m2 / {_get(c['opt'], 'tank_costs.slab_per_m2'):g} $/m2 / "
                    f"{_get(c['opt'], 'tank_costs.mat_per_m3'):g} $/m3"), 'Claude', 2, 2),
        ('other tank costs', 'oxide, gas tightness, penetrations, tie grid, cellular glass, floor fans',
         lambda c: (f"oxide {_get(c['opt'], 'tank_costs.oxide_per_kg'):g} $/kg, gas-tight {_get(c['opt'], 'tank_costs.gas_tight_fixed'):,.0f} $, "
                    f"{_get(c['opt'], 'tank_costs.per_penetration'):g} $/penetration, {_get(c['opt'], 'tank_costs.tie_grid'):g} $/column, "
                    f"{_get(c['opt'], 'tank_costs.cellular_glass_per_m2'):g} $/m2, fans {_get(c['opt'], 'tank_costs.fans_per_m3s'):,.0f} $ per m3/s"),
         'Claude', 2, 2),
        ('door loss', 'heat loss through the closed stick door during charge and hold', 'not modeled', 'open item', 3, 1),
    ]),
    ('Balance of plant', [
        ('interconnect_per_kW', 'grid connection, inverters, heater power supply, sized on max(peak charge, peak '
                                'output)',
         S_('costs.interconnect_per_kW', '$/kW'), 'cost model v6 (LBNL storage average ~$151/kW)', 4, 3),
        ('heat_rejection_per_kWth', 'dry cooler cost per kW_th rejected', S_('costs.heat_rejection_per_kWth', '$/kWth'),
         'cost model v6 (IEA SHC Task 48: $61-134 in 2014)', 4, 3),
        ('heat_rejection_kWe_per_kWth', 'dry-cooler fans + pumps per kW_th rejected',
         S_('parasitics.heat_rejection_kWe_per_kWth', fmt='{:.2g}'), 'Colin, industry state of the art', 5, 3),
        ('liner costs', 'grafoil walls / CFC floor (x area factor)',
         lambda c: (f"{_get(c['opt'], 'costs.liner_wall_per_m2'):g} / {_get(c['opt'], 'costs.liner_floor_per_m2'):g} $/m2 "
                    f"x {_get(c['opt'], 'costs.liner_floor_area_factor'):g}"), 'placeholders', 1, 2),
        ('shade costs', 'RGF vanes, axles, motor, linkage',
         lambda c: (f"{_get(c['opt'], 'costs.shade_rgf_per_m3'):,.0f} $/m3, {_get(c['opt'], 'costs.shade_axle_per_m'):g} $/m, "
                    f"{_get(c['opt'], 'costs.shade_motor'):g} $/motor, {_get(c['opt'], 'costs.shade_linkage'):g} $/stick"),
         'placeholders', 1, 2),
    ]),
    ('Numerics', [
        ('screening fidelity', 'optimizer search settings',
         lambda c: ', '.join(f"{k} {v:g}" for k, v in c['opt']['fidelity'].items() if isinstance(v, (int, float))),
         'fidelity study 2026-11-25: capex + energy within 0.6% mean / 1.4% max of detailed, RTE 0.1 point', 2, 4),
        ('sizing tolerances', 'shade-open sizing convergence',
         lambda c: f"tol_T {c['opt']['sizing']['tol_T']:g} K, tol_t {c['opt']['sizing']['tol_t']:g}", 'assumption', 1, 4),
        ('axial mesh', 'block axial segments', 'one per block ring; 2% accuracy target', 'Sensitivity study', 1, 4),
    ]),
]


def sec_parameters(doc, ctx):
    """Appendix C: every parameter assumption, with value, source and rough importance / confidence."""
    doc.h1('Appendix C. Parameter assumptions')
    doc.p("Every parameter the results depend on, in one place: what it is, the value or correlation in use for this "
          "build (read from the input file and the optimizer inputs; cost scenario values as Pilot / FOAK / NOAK), "
          "where it came from, and two rough ratings from 1 to 5. These ratings are judgments made before the "
          "sensitivity study, from what the optimizer runs have shown so far; they are meant to be corrected.")
    doc.bl([
        "Importance: how much the parameter moves capex, RTE or which designs are feasible. 5 = first-order, "
        "1 = negligible.",
        "Confidence in the value: 5 = measured or vendor data for this material or part; 4 = published data or a "
        "standard; 3 = engineering estimate with some basis; 2 = rough estimate; 1 = placeholder.",
        "High importance with low confidence (both shown in color) is where better data or the sensitivity study "
        "matters most.",
    ])
    for group, rows in PARAMS:
        doc.h2(group)
        out = []
        for name, what, val, src, imp, conf in rows:
            try:
                v = val(ctx) if callable(val) else val
            except Exception as e:                      # noqa: BLE001
                v = f"(not available: {type(e).__name__})"
            flag = {'color': 'B5520A', 'bold': True} if imp >= 4 and conf <= 2 else {}
            out.append([name, what, v, src, (str(imp), flag), (str(conf), flag)])
        doc.table(['parameter', 'what it is', 'value or correlation', 'source', 'imp.', 'conf.'], out,
                  widths=[1.3, 1.55, 1.95, 1.6, 0.35, 0.4], size=7)
