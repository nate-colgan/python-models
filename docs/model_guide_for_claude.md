# Tinless thermal battery model: working guide for Claude

This file is context for Claude (desktop app / claude.ai project). Read it together with
`docs/tinless_model_documentation.docx`. The documentation covers the physics, equations,
inputs and numerical settings in detail. This guide covers the rest:

- how the code and notebooks are used day to day;
- why the model is set up the way it is: decisions and their reasons;
- what changed after the documentation was generated;
- results so far;
- what is deliberately not modeled;
- pitfalls.

The user is Nate, who owns the model. Treat his stated decisions below as settled unless he reopens them.
Last updated 2026-11-23 (commit after `ca392810`).

---

## 1. What the system is (one paragraph)

The plant is a 25 MW AC, 50 h thermal battery:

- **Storage:** a large carbon block (baked carbon; called 'graphite' in older code and docs) in an insulated steel tank, under argon.
- **Charging:** resistive heaters in round cavities heat the block, up to about 2400 °C.
- **Discharging:** thermophotovoltaic (TPV) "powersticks" are inserted into square cavities. Each stick is surrounded by a graphite liner and 8 rotating graphite-felt shade vanes. The vanes throttle the radiation so the cells see a constant target flux.
- **Layout:** stick and heater cavities sit on a checkerboard in one continuous graphite matrix. The stick cavities are rotated 45° to the grid.
- **Weekly cycle:** a 50 h charge, about 68 h hold and a 50 h discharge (168 h).
- **Stick position:** the stick is inserted only during discharge. During charge and hold it is retracted and a door closes the hole.

## 2. Repository map (what matters)

| Path | Role |
|---|---|
| `tinless_model_input.yaml` | All physics inputs. **Generated** by cell `a8c3d501` of `tinless system model.ipynb`; never edit the file directly (see §6). |
| `tinless system model.ipynb` | Single-design work. `a8c3d501` writes the YAML, `b2e4f810` builds and runs one discharge, `shade_open_resize`, `full_cycle` (charge→hold→discharge ledger), `heat_sim_01` / `heat_bisect_01` (heater), `tank_sys01` (plant), plus `scratch_*` study cells. |
| `tinless system optimizer.ipynb` | System optimizer driver. Cells run in order: `opt_setup`, `opt_inputs` (OPT_INPUTS overrides), `opt_leads` (builds the lead table every session), `opt_baseline`, `opt_run` (differential evolution), `opt_results`, `opt_scatter`, `opt_flux`, `opt_verify` (top designs at detailed fidelity), `opt_cycle` (full cycle of the optimum at detailed fidelity, 10–20 min), `opt_lead_detail` (full lead optimization of best[0] + table check -> `lead_detail` for the report), `opt_report` (Word run report), `opt_docs` (regenerates the model documentation), then the separate heater-lead optimizer: `lead_md`, `lead_inputs`, `lead_run`, `lead_plots`. |
| `thermal/build.py` | `load_config`, `build_tinless(cfg, overrides)` → model namespace `m` (stick cell); `build_heater(m, area_ratio)` (heater cell). One entry point for notebook, sweeps and optimizer. |
| `thermal/tinless.py` | `TinlessSimulation`: `run_simulation` (discharge loop) and `run_heating_simulation` (charge loop). |
| `thermal/axial.py` | Axial radiation model in use: ring-resolved cavity radiation with vane shades and the liner / liner bottom; supplies `dQ/dT_wall` for the implicit wall coupling. |
| `thermal/viewfactors.py` | Cavity view factors (Sobol Monte Carlo), vane ray trace, axial mesh. Disk cache in `radiation.vf_cache_dir`, which the optimizer turns off. |
| `thermal/components.py` | `StorageModule` / `GraphiteBlock` (radial–axial conduction), heater, etc. Block temperature: `storage.block.temp_dist[i_ax, i_rad]`, where `[:, 0]` is the inner-wall node. |
| `thermal/properties.py` | Material properties, `panel_efficiency` (TPV fit), `LINER_GRAY` (grafoil), `storage_material` (carbon block / petcoke beds / iso graphite). |
| `thermal/bed.py` | Petcoke particulate storage: bed conductivity (ZBS + radiation), Janssen wall pressure, iso-graphite cavity-wall plate sizing and its thermal resistance / heat capacity. |
| `thermal/deposition.py` | Carbon / tungsten vapour deposition on the cells and bare areas. |
| `thermal/sizing.py` | `run_discharge`, `shade_open_point`, `shade_open_resize` (block sizing). |
| `thermal/tank.py` | Plant around the per-stick results: hot-zone layout, tank, insulation, columns, floor cooling, foundation, losses, capex. Closed-form, milliseconds. **Temperatures in °C here.** |
| `thermal/cycle.py` | `run_cycle`: one full cycle with a closed energy ledger (a cost scenario or opt['cells'] in its opt also sets the cell model and heater voltage, via `optimize.set_cells` / `case_cfg`, as the optimizer does); `heater_cell_ratio` (N_ps / N_h for the model notebook's heater cells); `plot_layout`, `plot_timeseries`, `plot_losses`. |
| `thermal/optimize.py` | `OPT_DEFAULTS`, `DESIGN_VARS` (defaults; the run's are `opt['design_vars']`), `build_opt` / `apply_scenario` / `apply_tank_costs`, `decode`/`encode`, `evaluate_design`, `run_de`, `summary`, `pareto`, `DETAILED` fidelity. |
| `thermal/cost_scenarios.py` | Pilot / FOAK / NOAK cost overrides (from `docs/cost_scenarios_pilot_foak_noak.md`), the heater check values. |
| `thermal/heater.py` | Heater element: tube or hairpin (`heater.type`) sizing from power and voltage (`element`), mass, and the heater cavity it sits in (`cavity`: square for the tube, a x b rectangle for the hairpin; `cavity_min_rcav`). |
| `thermal/heater_leads.py` | Heater current-lead optimizer, separate from the system optimizer: 1-D steady lead through the top Thermax (up to 3 zones, default graphite / W / Cu; passive or water-cooled last zone), exchange with the insulation (gap gas + radiation in series with radial Thermax conduction to `r_far`, where the Thermax has its exact 1-D k(T) profile from the block T_max at the bottom face to `T_ins_cold` at the top), lifetime cost per lead with the optimizer's cost weights. `MATERIALS` library (graphite, W, Mo, Cu, Al), `lead_context`, `evaluate`, `optimize_leads`. Tests: `tests/test_heater_leads.py`. |
| `thermal/report.py` | Word run report (`write_report`) and `FigureStore`. |
| `thermal/sensitivity.py` | Sensitivity study runner driven by the assumptions workbook (§12): plan, quick pass, batch cases, results workbook. |
| `thermal/docs*.py` | Generator for the model documentation (.docx): `docs.py` (overview, cycle, optimizer incl. objective modes, cost scenarios and batch runs), `docs_secA`-`E` (inputs, physics, tank, transient, leads), `docs_secF` (cell efficiency options, IG210 graphite emissivity). Works from the slim optimizer YAML: `docs.doc_config` fills the missing keys from `tinless_model_input.yaml` and uses the example design (or the model YAML design) as the base case. |
| `docs/model_documentation_summary_for_slides.md` | Condensed walk-through of the whole documentation (incl. heater sizing and leads, section 4.8), the p87 pilot run results, prioritised review items and a slide outline; source for slide decks. |
| `tests/` | pytest suite, 40 tests. `test_regression.py` compares against `baseline_local_radiation.npz`, regenerated with `tests/make_baseline.py` when physics changes on purpose. |
| `opt_runs/<timestamp>_p<price>/` | One folder per optimizer run: `evals_<pid>.jsonl` (one JSON record per design), `inputs.json`, and after the report cell `report.docx`, `figures/`, `report_inputs.json`. Not committed. |
| `patch_*.py`, `insert_*.py`, older notebooks | Historical one-off scripts and earlier studies; not part of the current model. |

Units: the transient model works in K. `tank.py` and optimizer design fields ending in `_C`
are °C. Energies in the optimizer records are MWh per cycle (`*_MWh`) or kWh per stick.

## 3. How a design is evaluated (the optimizer pipeline in practice)

`evaluate_design(d, base_cfg, opt)` (about 70–90 s per design at screening fidelity, one core):

1. **Design to config.** `design_cfg` copies the YAML and overwrites the design variables and the screening fidelity: 0.5 m rings, 5 radial nodes, timestep ×2, 2^12 vane rays, no view-factor cache.
2. **Shade-open sizing** (`sizing.shade_open_resize`). T_max is a design variable.
   - T_min is the volume-weighted block average at which the shades reach fully open.
   - The block volume is scaled so that this happens at 50 h.
   - The sizing iterates (about 3–4 discharges) because T_min and the volume change the radial profile.
   - An infeasible flux raises `FluxUnreachable`.
3. **Heater search.** Find the smallest heater power that charges in `charge_hr` (50 h) with the cavity at its minimum gap (0.25 m). The cavity grows only if the power cap is not enough. The cap is `heater.max_power_per_m` × block height, 150 kW/m in the YAML. The heater element is resized for every power tried (`thermal/heater.py`, since 2026-11-24): a tubular graphite element (`heater.type: tube`) whose outer diameter D makes R = V²/P at `heater.voltage` (60 V DC), with wall = `wall_ratio` × D (0.1), R = ρ_e · legs² · H / A and A = π D² w (1 − w). ρ_e is the highest value of `properties.heater_graphite_resistivity` over [T_min, heater max temperature]: Mersen 2020 data, 16.5 µΩ·m at 18 °C, minimum 10.2 near 950 °C, 11.4 at 2002 °C, extrapolated linearly above that (12.2 at the 2600 °C heater max, so the design value comes from the extrapolation). The minimum cavity follows the element radius, and the charge run checks that the element can deliver the power within `max_temperature` (radiation to the cavity). Example: 576 kW → OD 273 mm × 27 mm wall, 6.25 mΩ, 9.6 kA (with the Mersen data). With `heater.type` 'hairpin' (2026-12-24) the element is two legs plus a CFC bus bar, the cavity is a rectangle around the legs (`heater.cavity`), and the 1-D heater cell sees one cylinder of radius D (1 − F_ll); see §4, "Hairpin heater".
4. **Graphite wall check.** The minimum web between neighboring cavities must be at least 0.30 m.
5. **Tank.** `tank_system` sized on the clean stick's discharge-average AC power: N_ps = ceil(P_rated / P_stick_AC).
6. **Lifetime-average wear.** A second discharge at twice the lifetime-mean degradation (`lifetime_mean_D`). Performance is the average of the clean and worn runs, which is the exact average over every cycle of the life for performance that is linear in wear.
7. **Energy per cycle, RTE, capex and opex.** Objective = capex + opex (default mode `lifetime_cost`), or capex + O&M opex at an RTE target (mode `min_capex`, §11). Definitions since 2026-12-09 in §4 'Capex, opex and RTE'. Every record carries `obj_cost`, the cost it is ranked by.

`OPT_DEFAULTS` holds everything that is not physics (economics, costs, limits, fidelity). The
notebook's `OPT_INPUTS` overrides it. Physics inputs come from the YAML.

Design variables (10):

| Variable | Range |
|---|---|
| liner side | 0.2–0.6 m |
| powerstick side | as a fraction of the room in the liner |
| stick length L | 3–10 m |
| block height | H = L + 0.25 + frac × (14 − L − 0.25) m, so the block is always at least 0.25 m taller than the stick |
| flux target | 5–20 W/cm² |
| shade thickness | 2/8–48/8 in (integer eighths) |
| side insulation | 0.5–3 m |
| top insulation | 0.5–3 m |
| bottom stack L_bot | 2–4 m |
| T_max | 1800–2500 °C |

Constraints:

- T_min ≥ 1400 °C;
- swing 200–1000 °C;
- tank D ≤ 80 m and H ≤ 30 m;
- floor maximum and column hot spot ≤ `tank.floor.T_limit_design` (120 °C);
- foundation pressure ≤ soil allowable;
- energy target met (within the 1% sizing tolerance);
- the cycle fits in 168 h;
- graphite wall ≥ 0.30 m.

Differential evolution settings: scipy, Sobol initialization, deferred updating, 20 workers,
popsize 10 (100 designs per generation), 25 generations. A full run is about 3300 designs and about 120 CPU-hours.

## 4. Decisions and their reasons (settled unless Nate reopens them)

**Objective and accounting**
- Default mode (`objective.mode: lifetime_cost`): minimize lifetime capex + `elec_price` × (AC in − net AC out) × cycles × life. The other mode, `min_capex` (§11), is Nate's main approach from 2026-12-03 on.
  - One price is used for charge and discharge. Its only job is to put a dollar value on efficiency.
  - Runs have used $75/MWh and $150/MWh; the run folder suffix `_p75` / `_p150` records which.
  - Capex is reported separately, without the electricity term.
  - Don't reintroduce separate buy/sell prices or revenue.
- **Capex, opex and RTE (Nate, 2026-12-09; MODEL_REV '2026-12-09 RTE without hold, capex installed, discounted opex'):**
  - Capex (`capex0`) = installed cost incl. soft costs, nothing else.
  - O&M opex (`opex_om`) = cell replacements + bare-area cleanings (cleanings at a replacement not counted twice), present value at `economics.discount_rate` (default 0.07 real, Nate: "devalue opex based on standard interest rates"), each event at its year. `opex_om_nominal` = undiscounted.
  - Electricity opex (`loss_cost`) = elec_price × (all AC bought − all net AC sold over the design cycle, standing losses incl. the hold; 2026-12-10) × cycles/yr × annuity factor (1 − (1+r)^−Y)/r (10.3 at 7%, 30 yr). It is the net bill (energy lost), not the gross purchase. `opex_elec_nominal` = undiscounted; split `opex_elec_conversion` / `opex_elec_standing`.
  - `capex_total` = capex + O&M opex (the min_capex / max_rte tie-break objective); `lifetime_cost` = capex + all opex (price mode).
  - **Net RTE = conversion only (Nate, 2026-12-10; MODEL_REV '2026-12-10 RTE = conversion only, standing loss apart'):** E_net / E_in with E_in = Q_stick / eta_in, Q_stick = N (1 − pf) × life-average heat into the stick (`E_rad`), E_net = AC out − floor fans (t_charge + t_dis) − heat rejection of the sticks. Covers heater supply, inverters, cells, stick non-cell area, parasitic loads. Nate: "RTE to just consider electricity in, converter losses, cell efficiency, stick non-cell losses, and parasitic loads".
  - **Standing loss** = every insulation loss (charge, hold, discharge incl. the side + edge share pf) + every heater-lead loss (Joule, drain, lead heat-rejection fans) + the heater supply's (1 − eta_in) on them + floor fans during the hold. Fields: `standing_pct_day` (heat lost per day / `hz.E_th`, design-cycle average), `standing_MWh_day` (grid electricity), `E_standing_MWh`, `standing_parts_MWh` (insulation / leads / heater_supply / fans), `E_in_all_MWh`, `E_net_all_MWh`. Closes: (E_in_all − E_net_all) = (E_in − E_net) + E_standing (tested). `RTE_hold` = E_net_all / E_in_all = the old all-in RTE (checked identical to HEAD: 39.09%). `P_standby` / `E_standby_MWh_day` = hold rate at T_max.
  - Cap `objective.standing_max` [%/day] (violation 'standing'), every mode; batch case key `standing_max` (name 'standing <= 1%/day', folder `_sl1`); [opt_batch] `STANDING_MAX` (1.0 %/day, Nate 2026-12-10; was 0.5, my pick) is added to every RTE-target / max-RTE case; price cases get none (they pay for it). `batch.check_cases` warns on a no-price case without a cap. Without a cap, min_capex / max_rte would push insulation and leads to their cheapest.
  - Cycle ledger (`cycle.py`): `is_standing(group, label)` marks the standing rows (*); `AC_in_cycle` / `net_cycle` = the RTE's; `standing_day`, `standing_pct_day`.
  - Same design (2026-12-08 NOAK $25, no lead table): RTE 42.40% (was 40.68% charge + discharge, 2026-12-09), standing 1.15 %/day = 32.8 MWh/day, all-in 39.09%. Example full cycle with leads (docs 20261210): RTE 43.2%, standing 1.43 %/day = 41.1 MWh/day, all-in 39.1%.
  - The heater-lead table (`docs_secE`) still prices lead energy undiscounted.
- **Deposition switch (Nate, 2026-12-09):** `opt['deposition']['surfaces']` = 'all' (default) | 'bare' (cells stay clean: no replacements, bare areas still deposit and get cleaned) | 'none' (no deposition anywhere, no cleanings). Batch setup key `deposition` (labels 'clean cells' / 'no deposition', folder tags `_cleancells` / `_nodep`); the batch summary puts the (storage, deposition) variants side by side, reference ('graphite', 'all'). Same design (NOAK $25 weekly, before discounting): 'all' 40.05%, 'bare' 40.75%, 'none' 40.82%. [opt_batch] `DEPOSITION_COMPARE`.
- **Gas director / gas curtain (Nate, 2026-12-15; thermal/gas_curtain.py):** argon blown across the cell faces. Input-file section `gas_curtain` (enabled false = the stick as before, bit-for-bit). On: bare 0.15 (replaces powerstick.f_bare), curtain gap 0.01 (a 4th stick area type: emissivity 1 in every band, never darkens, heat only, kept out of the 4-column emissivity table as `PowerStick.f_gap / eps_gap`), cells on f_cov = 1 - f_bare - f_gap (x f_active 0.9). Blower per stick V_dot x dp / eta (5 m/s, 5 kPa, 0.7; supply = half the gap area), discharge only, an electric parasitic in the RTE (ledger row 'gas-curtain blowers (discharge)'); gap heat = ledger row 'absorbed in curtain gap', lands in the heat rejection. Deposit on the cells x `cell_deposition_factor` (input default 0.22 from CFD), bare area unchanged; `optimize.deposition_schedule` counts in bare-area deposit (replacement every d_rep / factor, cleanings restart at each replacement). Left out for now: argon heat pickup, blower heat, extra deposit on the gas directors, hardware cost; `curtain_state()` is the one interface for a later model. Batch: deposition setting `'gas_director:<factor>'` (`BATCH.gas_director(0.1)`; case name 'gas director (cell deposit x0.1)', folder `_gd0.1`); [opt_batch] DEPOSITION_OPTIONS adds 0.1 and 0.01. Same design (Dec 11 bull NOAK weekly cheapest): net RTE 43.75% off vs 39.2% on (gap heat 9.1% of the cell heat, bare 3x); that design deposits ~0.06 pm/cycle (no cell replacements over the life), so the factor saves nothing there. Needs the axial radiation model.
- Net RTE numerator = AC out − floor-cooling fans − heat-rejection fans and pumps.
  - "Before parasitic loads" (`RTE_gross`) excludes the fans. Heat rejection uses 0.03 kW_e per kW_th.
- P_stick is the discharge-average power, not the setpoint power.
- Inverter efficiency is 98% each way. Life is 30 years with 52.1 cycles/yr. Soft costs are +30% on all capex, including replacements.
- Wear: D = deposit / 10 nm, linear.
  - Cells are replaced at D = 0.1. Bare areas are cleaned at D = 0.01.
  - The emissivity of the inactive and bare areas rises linearly to 0.8 at D = 1.
  - No deposition while the stick is retracted.
- Performance = the average over every cycle of the life (see §3 step 6). This holds both for designs whose cells are never replaced and for those with a partial last interval.

**Sizing**
- T_max is the variable; T_min and the swing are sizing outputs (shade-open sizing).
- The discharge cutoff and T_avg are volume-weighted block averages.
- The charge buys back the heat the discharge released plus the losses; the block is not reset to a uniform T_min.
- Heater power is sized to be as small as possible, because peak charging power sets the grid interconnect (charging power > output power). The interconnect is costed on max(peak charging AC, peak output AC).

**Geometry and mesh**
- `storage.num_ax_segments` = the total number of block rings over the block height (not stick steps).
- The accuracy target is 2%: speed is preferred over sub-2% accuracy. Energy-conservation checks (0.5%) are bug checks and stay tight.
- Shades are rotating vanes. Only flux feasibility matters, not the vane angle. The closed and open limits are ray-traced once per geometry, and the setpoint is held between them.
- With shades on, the stick cavity is the minimum that fits the vanes around the liner; YAML `powerstick.area_ratio` is ignored.
- Shade transmission uses straight-through (porous sheet) transmission, not diffuse.
- Heater cavity radius = element radius × `heater.area_ratio` (tube: D/2; legacy `type: rod`: 2 side_len/π).
- Minimum heater → cavity-wall gap = arcing clearance of the heater voltage, V / 7.5 V/in (Nate, 2026-11-25; `geometry.heater_arc_V_per_in`, `optimize.heater_gap`): 60 V → 8 in = 203 mm (was a fixed 0.25 m). `geometry.heater_min_gap` = a number still fixes it; runs logged before 2026-11-25 used 0.25 m.
- **Heater voltage, gap and element wall (Nate, 2026-12-22).**
  - The supply voltage is the design variable `heater_V` (`optimize.HEATER_V_VAR`, 60-1000 V). `build_opt` adds it unless `opt['heater']['voltage_var']` is False or a `voltage_override` is set; the optimizer notebook also lists it in DESIGN_VARS (lower = upper pins it). `design_cfg` writes it to `cfg['heater']['voltage']` (the voltage study's override wins); `encode` fills designs without it from the scenario voltage. `lead_context` uses a design row's `heater_V`. Matched runs pin it at the source or case voltage (`heater_voltage`), or free it via `free_vars`.
  - Arcing effectively off: `geometry.heater_arc_V_per_in` 1000 (was 7.5). Gap = max(`geometry.heater_gap_mech` 25 mm, V / arc) unless `heater_min_gap` is a number.
  - Element wall (`heater.wall_max` 0.005): t = min(wall_ratio × D, wall_max), so tubes over 50 mm OD get a 5 mm wall; D = A/(πt) + t. Nate chose this over a pure 5 mm wall or a free OD search. At a free voltage a thinner wall at the same OD is always reachable at a higher V (same element T, less current), so the voltage does the OD trade.
  - Lead table current axis `I_kA` [0.2, 0.5, 1, 2, 4, 12] (was [4, 10]); outside it the edge per-kA value is used. 3x the build time (~4.5 min per point on 20 workers).
  - Heater search unchanged (min cavity at the cap, then cut power; else grow the cavity). The element is still algebraic per power; no OD iteration.
- **Hairpin heater (Nate, 2026-12-24).** Option `opt['heater']['type'] = 'hairpin'` (batch case: `'overrides': {'heater': {'type': 'hairpin'}}, 'tag': 'hairpin'`); default None = the YAML's `heater.type`, else 'tube'. The tube is unchanged bit for bit.
  - Element (`heater._hairpin`): two round graphite tube legs hanging from the two leads, the full block height, joined at the bottom by a CFC bus bar. R = V²/P = ρ_e·2H/a + R_bus; each leg uses the tube wall rule (about twice a single tube's cross-section at the same V and P). Pitch = max(leg OD, lead hot-end OD) + leg clearance; the lead OD comes from the run's lead table (`LeadTable.d_hot`, `optimize.lead_D_table`).
  - Gaps: supply center-tapped to the grounded block, so the wall gap uses V/2 (`heater_gap`) and the leg-leg clearance uses the full V (`optimize.leg_clearance`), each at least the 25 mm mechanical gap.
  - Cavity: rectangle a = pitch + D + 2g by b = D + 2g, a + b = π r_cav (the 1-D cell keeps the perimeter-equivalent radius). `layout.webs_rect` searches the stick turn (0/45°) and the rectangle's extra turn (`HEATER_RECT_ROTATIONS`) for the thickest thinnest wall. 1-D heater radius r_h = D (1 − F_ll) (two parallel cylinders).
  - Bus bar: square CFC bar, side b³ = ρ_CFC·a·π·D / (4 ρ_e) (surface power density no more than the legs'), at least 10 mm; CFC 34 µΩ·m, 1470 kg/m³; `costs.cfc_per_kg` 300 $/kg (US retail plate prices; Chinese volume $13–40/kg; 2026-12-26 Nate: keep $300 in every scenario, CFC price / resistivity / density / 2200 C rating rows added to the assumptions workbook v8, Heater sheet). Heater cost part `cfc_bus`.
  - Tube vs hairpin batch (2026-12-26, set up in [opt_batch], not yet run): `HEATER_COMPARE`, case set 'heater' = weekly NOAK 25 MW, each heater at RTE target 0 (cheapest design) and 'max', standing loss ≤ STANDING_MAX.
  - New record keys: `heater_cavity_a`, `heater_cavity_b`, `heater_cavity_gap`, `cavity_rot`, `heater_cavity_rot`; the element dict adds `pitch`, `leg_clearance`, `D_lead`, `F_ll`, `R_legs`, `R_bus`, `P_bus`, `bus_side`, `bus_L`, `m_bus`. `heater_cavity_side` is still logged for both types.
  - Full-cycle voltage fix (affects every report since heater_V became a design variable): `design_cfg` stores `heater.voltage_design` and `supply_voltage` prefers it (`voltage_override` still wins). Before, `cycle.run_cycle` re-sized the check's heater at the scenario's 100 V (Dec 23 tower report: 40 mm tube at 333 V in the optimizer, 315 mm tube at 100 V in the cycle check).
  - Drawn as modeled: cycle plan/profile figures, plan2d and plant2d (rectangle cavities, view factor to the union of the two leg circles), batch-report plant figures, run-report rows.
  - Caveats: CFC is rated to 2200 °C in inert gas but the bar runs up to the heater max (2700 °C), so it needs a grade graphitized above service temperature (Nate asking suppliers); bus resistivity held at the room-temperature value (~0.7 % of R); the 1-D equivalent cylinder overstates the legs' surface resistance by ~6 % (conservative); petcoke wall plate uses the long side (conservative); the tube has no return conductor modeled, so tube-vs-hairpin comparisons flatter the tube.
  - Dec 22 NOAK $25/MWh optimum re-evaluated (arcing off): hairpin at a 100 mm gap about equal to the tube at 176 mm in the objective, with a third less cavity plan area. With 7.5 V/in arcing, the hairpin is best near 200 V, the tube near 130 V and ~$2M cheaper. Hairpin runs don't seed from tube runs.
  - **Gap design variable `heater_gap`** (`HEATER_GAP_VAR`, 0.025-0.6 m, optional, listed in the optimizer notebook's DESIGN_VARS): `design_cfg` -> `cfg['heater']['gap']`; `heater_gap` = max(rule, it). Why: the search puts the cavity at its minimum first, then cuts power. With the 25 mm gap the wall runs hot and the power stays high: Dec 11 NOAK optimum at 200 V: 25 mm gap -> 527 kW, $90.1M; 100 mm -> 406 kW, $84.2M; 250 mm -> 386 kW, $83.85M; at 100 V 25 mm -> 386 kW, $83.71M (logged at the old 339 mm arc gap: $85.02M). Without the variable the optimizer would push the voltage down for the wrong reason.

**Tank / plant**
- **Layouts (Nate, 2026-11-25; `thermal/layout.py`, optimizer input `layout.pattern`):** checkerboard (4 heaters around each stick, bulk 1 heater/stick), hex6 (6 around each stick, bulk 2/stick), honeycomb (3 + 3, bulk 1:1), hex3 (3 around each stick, 6 sticks around each heater, bulk 1/2). Perimeter heaters are required: every stick fully surrounded, so N_h != N_ps.
  - Below 20 sticks only Tier A counts (>= 3 mirror axes, compact, no enclosed empty slot): checkerboard 1, 4, 5, 9, 12, 13, 16; hex6 1, 3, 4, 6, 7, 10, 12, 13, 15, 16, 18, 19; honeycomb 1, 3, 6, 7, 10, 12, 13, 15, 18, 19; hex3 1, 4, 6, 9, 12, 13, 16, 18. N_ps = the smallest >= ceil(P_rated / P_stick). From 20 sticks any count, round cluster. Large plants: compare patterns by running the optimizer once per pattern (run folder suffix `_hex6` etc.).
  - Heater cell holds N_ps / N_h of a stick cell's graphite (`heater.cell_graphite_ratio`); `optimize.plant_counts` fixes the counts before the heater search. Spacing d from the plan area per stick (k d^2 = pi r_out^2 + rho A_hcav). Graphite = every cavity's lattice cell less cavities (perimeter heaters carry their graphite); hot-zone circle through the outermost cavities + d/2.
  - Runs logged before 2026-11-25 assumed N_h = N_ps with any stick count (e.g. the p87 pilot optimum's 7 + 7 is not a feasible layout now).
- Column creep basis: sigma_ref = 2.81 MPa at 2400 °C (1% strain in 30 yr). Column pitch is computed. Columns are rectangular, 230 mm thick.
- Columns per storage brick (Nate, 2026-12-23): the storage block is discrete bricks, each on 2 columns, so the area per column = min(`columns.block_length` × `block_width` / 2, the w_max creep capacity area) (`tank.column_area`; input files 1.0 × 0.5 m, a placeholder size). Every section is load-sized (F / sigma_allow(T)); sections narrower than the 230 mm thickness are round, same area (`round_below_thickness`). The neck (smallest section) is set by Euler buckling over L_bot with the neck's weakest-axis I: π² E I / (K L_bot)² = `buckling_sf` × F (E 10 GPa, K 1, sf 3: placeholders; `tank.buckling_area`), replacing the fixed 135 mm w_min (now null; a set w_min is still a floor). Round flares are cones; a round neck under a rectangular post flares round to t², then as a rectangle. Bearing plates = min(plate_area, area per column). `calibrate_f3d` keeps the v3 column (rectangle, 135 mm foot, no brick, no buckling floor): f_3D 0.846 unchanged. NOAK-like check (84 kPa, L_bot 2.18): no brick 249 columns, neck 174 mm dia, columns 330 kW; 1 × 0.5 m bricks 3660 columns of 21 kN, 101 → 89 mm dia, 507 kW; 2 × 1 m 363 kW (buckling area grows as sqrt(F), so smaller bricks lose more). MODEL_REV bumped 2026-12-23.
- Column foot (2026-12-22): the graphite flares at 45° per side (`columns.flare_angle`) from its neck out to the oxide post width, at the same thickness. The oxide posts are dense sintered alumina (`columns.oxide: dense_alumina`, k from the Munro 1997 fit, 3950 kg/m³) at `sigma_ox` 10 MPa. 10 MPa is an estimate with no creep data, and it makes the post about the neck's size. **Post = max(F / sigma_ox, graphite section at T1) (Nate 2026-12-31, MODEL_REV '2026-12-31 oxide post matches the column base'):** the buckling-sized neck (~0.013 m² on the Dec 30/31 NOAK optima) used to stand on a 0.0067 m² stress-sized post; the post now matches it (no overhang, no flare), the oxide segment is longer (0.26 → 0.46 m on the 10/1 nm optimum) and S_ox ~9% lower. The old model (`high_al`, 3 MPa, no flare) can still be selected. On the Dec 11 NOAK design the bottom loss is 376 / 259 kW at T_max / T_min, against 371 / 238 kW in the old model.
- Heat spreading: f_3D = 0.85 for the total column heat (confirmed). The floor hot spot uses f_foot = 1.21 × the 1-D column heat over a 0.36 m² bearing plate (at most the area per column, 2026-12-23).
  - Scaling the spot by f_3D under-predicted it by about 40 K against the v3 FEA.
- **Base RGF sheet (Nate, 2026-12-26).** A rigid graphite felt sheet, input-file `tank.base_rgf.thickness` (default 0.0508 m = 2 in; 0 = none), lies under the whole storage zone: between the block and the column tops and the bottom Thermax, on top of L_bot (tank taller by t). `MODEL_REV` bumped.
  - Heat in series (`tank.column_heat_rgf`, `thermax_heat`): sheet over each column head (area = head widened by 45° spreading to mid-thickness, `rgf_head_area`; an estimate), then the column; sheet then Thermax elsewhere. RGF k = `properties.ins_tcx`. One brentq on Q per column (tabulated Kirchhoff integrals), so the tank solve went 0.27 → 0.38 s.
  - Columns are still sized at the block temperature (conservative); their tops run ~400 K cooler (Dec 22 NOAK optimum: 2478 → 2056 C). `column_profile_rgf` gives the report's temperature panel.
  - Load: its weight is on the columns and the foundation (`base_rgf.rho` 180 kg/m³, placeholder). Head bearing F / A_top (~2.6 MPa) is checked against `base_rgf.sigma_allow` (1 MPa placeholder): **warning only**, not a constraint. Nate has not decided the fix (bearing cap or stronger sheet).
  - Cost line 'base RGF sheet' (insulation group): A_hot t at `tank_costs.base_rgf_per_m3` [10k, 15k, 20k] $/m³ (placeholder = shade vane RGF).
  - Dec 22 NOAK $25/MWh optimum with the sheet: capex +$1.1M, insulation + lead loss −37 kW (−1.8 %), RTE +0.13 pt, lifetime cost +$0.53M (+0.4 %). With thickness 0 the objective is identical to before.
  - `calibrate_f3d` and the v3 reference test run without the sheet (the FEA had none). Column record keys: `rgf_t`, `T_col_top_C`, `T_thx_top_C`, `rgf_bearing_MPa`, `rgf_sigma_allow_MPa`.
- The hot spot is checked under the column at the **air-outlet end**. The air warms along a single-pass path across a rectangular floor; optimizing flow paths for the round floor is out of scope for now.
- Floor limit 120 °C (`T_limit_design`). Nate lowered it from the Annex M 200 °C to keep headroom for a cooling-fan failure.
  - Floor air velocity is 10 m/s, raised from 6 m/s to meet the limit.
- Foundation pressure includes:
  - graphite;
  - hung equipment;
  - the concrete mat and the high-temperature slab;
  - cellular glass;
  - the floor plate and its fins.
- Roof and floor insulation losses act on every cell. They are a heat sink on the top and bottom block rings inside the transient runs (`tank.block_axial_losses: true`). Side and edge losses reach only perimeter cells, so they are accounted after the run.
- Storage carbon block density 1450 kg/m³, pass-through cost $1/kg (`tank_costs.storage_graphite_per_kg`). Argon cost is ignored.

**Deposition**
- The ×3.5 `conv_factor` in `deposition.py` is Nate's own correction from his deposition CFD runs (convection-enhanced transport). It is shape-dependent and probably conservative. Leave it alone.
- **Thin-film deposit optics (Nate, 2026-12-30; spec docs/carbon_deposit_optical_model.md; thermal/deposit_optics.py):** `deposition.model` 'film' (default) replaces the linear rule ('linear' = before: cells dead at d_dead 10 nm, bare / inactive emissivity linear to emis_end 0.7, thresholds cell_replace_D / bare_clean_D; kept for comparison).
  - Deposits in nm of a 2.0 g/cm3 film: the rate model's carbon nm × 0.931 (graphite density 1.86), × `rate_factor` (default 1).
  - Cells: below-gap absorptance + A_s(1 − e^(−d/d_s)) (≤ 1), P_el × (1 − k_t A_i(1 − e^(−d/d_i))), above-gap absorptance unchanged; constants by emitter T (1600/2000/2400 C, clamped; taken at the liner T of the target flux = the cells' design T for _opt / 2J_SS) and `cell_front` ('coated' default | 'uncoated'), scaled by the bin edge; k_t = `tandem_factor` 1.1 for 2J / 3J cells, 1 for the Pilot fit. Fit / flat efficiencies apply to the clean-equivalent absorbed heat (`sim.dep_below_ratio`, cells.electric_power), so the extra below-gap heat is waste heat only. Local (non-axial) radiation refuses deposit optics.
  - Gold (Nate's answers 2026-12-30): the inactive cell area is gold (+ Δε_gold(d_cell)); the bare area is gold and IS the gas directors when the curtain is on, with the un-reduced deposit (the rate model's, not × cell_deposition_factor), + Δε_gold(d_bare); cleaned with the bare area. Δε_gold = a d + b d² (to 30 nm, held there), added to the input-file emissivity (0.02 kept as the clean value: the 0.1 gas-director emissivity in the Nov shade deck was never in this model; Nate said switch to clean gold + Δε, and 0.02 ≈ clean gold 0.014–0.021).
  - Thresholds: `cell_replace_nm` 1.0, `bare_clean_nm` 0.1 (the old 0.1 × 10 nm and 0.01 × 10 nm). `optical_factor` (default 1; graphite-like carbon ~4) multiplies the deposit in the optics only.
  - Magnitude (2J_SS_bear, R_sub 0.98): ~0.6–0.7 pt of cell efficiency per 0.1 nm, ~5–6 pt at 1 nm, ~9–11 pt at 2 nm — a bit harsher at 1 nm than the old linear rule (~4 pt). Gold darkening is tiny (+0.0002 at 0.1 nm), so bare cleaning buys almost nothing now.
  - Life averaging still = clean run + one run at 2× the life-mean deposits (trapezoid); the fits bend slowly, so it understates the life-average loss by ~6 % of the loss at a 1 nm replacement point.
  - Replacement threshold is NOT a fixed-design O&M question (Nate 2026-12-30): a higher threshold can favor a hotter liner / higher flux (more deposit per cycle), so compare re-optimized runs. [opt_batch] `REPLACE_COMPARE`: (cell, bare) = (1, 0.1), (5, 0.5), (10, 1.0) nm, weekly NOAK 25 MW, $25/MWh lifetime cost (prices both O&M and lost energy), case set 'replace'.
    - **Results (2026-12-30/31):** run 1 (1/0.1, 5/0.5, 10/1 nm) and run 2 (0.25/1, 0.5/1 nm; bare at 1 nm so it is cleaned only with replacements) all found about the same design: liner 1592–1611 C, flux 9.2–9.7 W/cm², f 148.4–151.9 $M (spread = DE scatter), 0.18–0.29 nm on the cells over the life, **no replacement in any case** (1/0.1 paid 2 bare cleanings, $0.70M PV, for nothing). Runs: opt_runs/20261230_184701…rep1-0.1nm, 20261230_215338…rep5-0.5nm, 20261231_022038…rep10-1nm, 20261231_104913…rep0.25-1nm, 20261231_150248…rep0.5-1nm.
    - **Why:** over all 5,164 feasible evaluations of run 1, the life deposit ≈ ×3.2 per 50 C of liner temperature (∝ flux^9–9.6; liner T and flux correlate 0.995), plus ×1.19 per 100 C of T_max. Clean cell efficiency gains only ~0.7 pt per 100 C (each cell is designed for its liner T), while the deposit's energy loss goes 0.7% (1545 C) → 2.5% (1615 C) → 5.7% (1655 C) → 12.6% (1710 C), mostly through the below-gap absorptance (not f_dep). Life-average cell efficiency peaks ~1545 C; the optimum sits at ~1600 C because higher flux needs fewer sticks. A replacement (~$17–18M on 25 MW, `rep_cost`) costs far more than the ~$1–2M PV of energy the deposit takes, so even a 0.25 nm threshold is avoided by staying under it.
    - Low bare thresholds are counterproductive: a cleaning is ~$1.06M (85 sticks) and buys ~+0.0002 of gold emissivity per 0.1 nm.
  - Results: `deposition_model`, `d_cell_end_nm`, `d_bare_end_nm`, `cell_replace_nm`, `bare_clean_nm`, `deposit_optics` (the averaging run's numbers); `D_cell_end` / `D_bare_end` hold nm in film mode. Old saved opts (no new keys) get the defaults filled (`deposition_plan`). Sensitivity workbook v10: IDs 7–10 → rate_factor (x/3.5), cell_replace_nm (0.5/1/2), optical_factor (4/1/0.5), bare_clean_nm (0.05/0.1/0.2).

**Liner**
- Current YAML: `liner_material: graphite`, 5 mm thick.
- Grafoil is available as an option: emissivity 0.5 on both faces, k = 4 W/mK, 0.5 mm. It is set aside for now.
- Liner cost is costed as grafoil walls at $55/m² plus a CFC floor at $1000/m² × 2 × side² in either case.

**Where cost inputs live (since 2026-11-24)**
- Every cost the optimizer uses is in the `opt_inputs` cell of the optimizer notebook: `economics`, `costs`, `parasitics` and `tank_costs`.
  - `tank_costs` holds the central values of the YAML `tank.costs` rates. `optimize.apply_tank_costs` writes them into each design's config (via `design_cfg`), together with `costs.iso_graphite_per_kg` (support columns and heaters) and the tank's lost-heat economics (`elec_price`, `heater_eff = eta_in`).
  - The YAML rates are now used only by the single-design notebook.
- **Cost scenarios:** `economics.cost_scenario` = `'Pilot'`, `'FOAK'` or `'NOAK'` (any case; `None` = the cell as written).
  - Data are in `thermal/cost_scenarios.py`, taken from `docs/cost_scenarios_pilot_foak_noak.md` (the company cost-model spreadsheet).
  - Precedence: `OPT_DEFAULTS` < the inputs cell < the scenario. `O.build_opt(OPT_INPUTS)` builds the run's `opt`, and `opt['_sources']` records which keys came from the inputs cell and which from the scenario.
  - The inputs cell prints the values the scenario changes. The run folder gets a `_pilot` / `_foak` / `_noak` suffix. The report marks the values the scenario set.
  - In a scenario, charge electrics and inverters are 0 (folded into the interconnect).
  - **The cell model is part of the scenario (Nate, 2026-12-04; before: Pilot / FOAK the fit, NOAK flat 55%):** optimizer inputs `cells.case` / `cells.efficiency` / `cells.design_T_C` (`thermal/cells.py`). Pilot = the quadratic fit (`case` None: `properties.panel_efficiency`, emitter T + flux derate, x ALL absorbed cell power); FOAK = `2J_opt`, NOAK = `3J_opt`: bandgap-optimized 2- / 3-junction cells from `docs/tpv_opt_cell_cases_spec.md`. **From 2026-12-07 FOAK and NOAK both use `2J_SS`** (below; Nate: 'for now'). **From 2026-12-24 NOAK uses `2J_SS_bear` with 40 C coolant** (Nate: the NOAK baseline); FOAK stays `2J_SS` (bull). The coolant is the new optimizer input `powerstick.cooling_temp_C` (None = the YAML `powerstick.cooling_temp`; `optimize.case_cfg` applies it, so the cycle too); the NOAK scenario sets 40. `batch.inputs_key` drops it when unset so older Pilot / FOAK runs still match.
    - An `_opt` cell is designed for one emitter temperature T_design = the liner inner face at the design's target flux (self-consistent with the bin edge it implies; `cells.design_temperature`, ~1050-1800 C over flux 3-15 W/cm2; `design_T_C` overrides). The bottom bandgap sets the table's bin edge (replacing 1.24 um); active-cell absorptance 0.95 above / 0.02 below. Efficiency x the ABOVE-gap absorbed power only, eta_inband(T_emitter, T_design) with an off-design term (fitted +-300 C); below-gap absorption is all heat; no flux / cell-T derate (built in). Degraded runs keep the fresh design's cells.
    - Path: `design_cfg` -> `powerstick.cell_case` / `cell_design_T` [K] / `cell_efficiency` -> `build_tinless` (`m.cells`, `sim.cell_case`, `sim.cell_T_design`, table replaced) -> `cells.electric_power` at every radiation step (`axial.LinerTable.above_frac` gives the above-gap share). A flat `cells.efficiency` wins over the case. Wear applies in every case. No scenario = `OPT_DEFAULTS` (the fit).
    - Typical eta_total (DC / all absorbed) at 10 W/cm2: 2J ~52%, 3J ~54% (eta_inband 58-59%).
    - **`2J_SS` (2026-12-07):** the contractor's (Sylvia Spruytte) 2-junction tandem model, spec `docs/tpv_ss_tandem_cell_spec.md`, about 2-3 points below 2J_opt. Physics in `thermal/ss_tandem.py` (blackbody, VF 1, R_sub 0.98, a_above 1, f_parasitic 0.10, Voc = Eg - 0.2 V, -2 mV/K, R_th 0.5 K cm2/W, 25 C sink); parameters `data/ss_tandem_params.json`; table `data/ss_tandem_2J.npz` (+ `_design.csv`) built by `tools/generate_ss_tandem_table.py` (~20 s, self-check 300 points, `--plot-maps`). Axes T_design 1300-2200 C, dEg -0.40..0 eV, emitter - design -400..+400 C; linear interpolation, bottom gap a cubic spline in T_design. `cells.SSCase`: basis above-gap, bin edge hc/E_b, absorptance 1.0 above / 0.02 below. T_design from the same self-consistent `design_temperature`; off the table -> `CellDesignOutOfRange` -> optimizer violation `cell_design` (no extrapolation; YAML stick: flux below ~4.6 W/cm2). Off-design emitter clamped to +-400 C. Bottom-gap offset dEg: optimizer `cells.dEg`, YAML `powerstick.cell_dEg`, optional design variable `cell_dEg` (OPTIONAL_VARS, -0.40..0, off by default). Typical at the YAML stick, dEg 0: 10 W/cm2 -> T_design 1599 C, E_b 0.988 / E_t 1.140 eV, eta_inband 55.8%, eta_total 49.1%. Tests `tests/test_ss_tandem.py` (spec 8.1-8.6).
    - **`2J_SS_bull` / `2J_SS_bear` (Nate, 2026-12-11):** `2J_SS_bull` = `2J_SS` (her Dec 7 model, default table). `2J_SS_bear` = her v4 of Dec 9 (her note: docs Sylvia_v4_cell_model.md as Nate gave it): gray emitter 0.88, VF 1, 10% above-gap reflection / shading (a_above 0.90: in the plant it is reflected back to the emitter), parasitic 10% of the INCIDENT above-gap light (f_parasitic = 1/9 of the absorbed: the additive reading, it matches her figures better than 0.9 x 0.9), Voc = Eg/q - 0.3 V, -2 mV/K, fixed FF 0.85 (P = min Jph x sum Voc x FF), R_th 0.5, 25 C sink. Parameters `data/ss_tandem_params_bear.json`, table `data/ss_tandem_2J_bear.npz` (+ maps). `ss_tandem.SSParams` gained `emissivity` (emitter 'gray') and `ff` (0 = diode MPP); bull unchanged. Check vs her: 1600 C 41.6% (hers ~41%), max-eff gap 0.89 -> 1.16 eV over 1400-2000 C (hers ~0.87 -> 1.14), max-power gap 0.48 -> 0.61 (= hers). `cells.get_case` accepts all three names (`cells.is_ss`); a run picks one with `cells.case` (batch: `overrides={'cells': {'case': '2J_SS_bear'}}`, applied after the scenario). Same design (today's $25 optimum, T_max 2522 C, 10 W/cm2): net RTE 43.2% bull vs 35.1% bear, capex $84M vs $105M. Batch [opt_batch] `CELL_MODEL_COMPARE` (weekly NOAK 25 MW, 50 h charge): bull targets 0, 0.42-0.50, max; bear 0, 0.36-0.44, max.
- **Graphite emissivity (Nate, 2026-12-04):** YAML `graphite_emissivity` (`properties.graphite_emissivity`): `emitter` = the liner (shield) inner face the cells see, default `IG210_spectral` (measured IG210, Hi-TRACE / Zenodo 6033315, T-independent, 0.948 -> 0.526 over 1-20 um); `gray` = every other graphite surface (stick-cavity block wall, liner outer face, heater cavity wall, heater element when `heater.emissivity: null`, the 2-D plant models), default `IG210_gray` (its Planck mean, 0.845-0.917 over 1000-2600 C, a quadratic in 1000/T). `linear` = the old 0.679 + 6e-5 T on either key. Code defaults are the IG210 models; both YAML cells set them explicitly, and `heater.emissivity: null` (was 0.85). Old gray: 0.755-0.851, so the new walls run more emissive. Shade vanes stay 0.9.
- **Stick temperatures and deposited-carbon emissivity (Nate, 2026-12-10):** `powerstick.cooling_temp` = 298.15 K (25 C, was 323 K; 2026-12-24: the optimizer input file has 313.15 K = 40 C, and the NOAK scenario sets 40 C itself); the cells sit at it, and it is the cell side of the deposition gas-film T. `powerstick.bare_temp_rise` (default 25 K, read with .get): bare stick areas and the bottom cap run that much above the coolant; today only the default bottom-cap T uses it (`bottom_cap.temperature: null` -> cooling_temp + rise), since stick emission is neglected. A thermal resistance may replace the fixed offset later. Cell efficiency does not use cooling_temp (2J_SS has its own 25 C sink). `deposition.emis_end` = 0.7 (was 0.8): carbon emissivity at the cold stick, a constant (linear model only since 2026-12-30; the film model uses the gold fit, see §4 Deposition).
- **Floor air speed sized per design (Nate, 2026-12-10):** `tank.floor.v_air_auto` (default true): `tank.size_floor_air` bisects on log v in [v_air_min 1, v_air_max 20] m/s for the lowest speed with max(floor max, column spot) <= floor_limit on the design day (T_air_design 40 C), columns re-designed at each speed (~0.08 s per tank). The sized c (floor.v_air) becomes TankResult.cfg and floor_design['v_air'], so peak/cycle fan power, RTE/standing fan terms and fan capex use it. Was a fixed 10 m/s (73 kW on the weekly NOAK max-RTE optimum, ~2 kW sized, ~+0.2-0.3 pt RTE). v_air_auto false = fixed v_air.
- **Storage medium name (Nate, 2026-12-11):** the baseline storage medium is the **carbon block** (key `carbon_block`, `properties.BASE_STORAGE`), not 'graphite'. `properties.storage_key` maps the old key 'graphite' (and 'carbon block') to it, so old inputs, run folders and logged breakdowns still read. Capex line 'storage carbon block' (old runs: 'storage graphite'). Config keys keep their names (`storage_graphite_per_kg`, `m_graphite`). Real graphite parts (heater elements, liners, columns, lead zones, iso graphite) stay 'graphite'. In reports and labels write 'carbon block'.
- **Storage medium: petcoke bed (Nate, 2026-12-08):** optimizer `opt['storage'] = {'material': 'carbon_block' (default, the solid block) | 'petcoke_25mm' | 'petcoke_mix' | 'iso_graphite'}` (read with .get, not in OPT_DEFAULTS; YAML `storage.material`; batch setup key `storage`, run-folder tail `_pc25` / `_pcmix`). Code: `thermal/bed.py`, `properties.storage_material` (StorageMaterial: rho, cp, k, bulk), `StorageModule.mat` / `.wall`; the graphite path is numerically unchanged (MODEL_REV not bumped). Tests `tests/test_bed.py`.
  - Particle density and cp = the carbon block's; bulk density = fill x particle: 25 mm spheres fill 0.62 (899 kg/m3); 25 + 2 mm mix 0.80 (1160 kg/m3; 2 mm bed fills the 25 mm voids at 0.474).
  - Bed k: VDI Heat Atlas D6.3 (Zehner-Bauer-Schlunder unit cell, Breitbach-Barthels radiation 4 sigma T^3 d / (2/eps - 1), phi 0.0077, C_f 1.25, Smoluchowski gas gap, argon 1 atm), particle k = block graphite, eps = IG210 gray. Mix: the 25 mm skeleton with the 2 mm bed as its void "fluid". k at 300 / 1200 / 2400 C: 25 mm 1.3 / 10.8 / 26.3; mix 3.2 / 7.6 / 14.4 W/m K (radiation grows with void size and T^3).
  - Cavity walls: iso-graphite plate boxes around each stick and heater cavity, sized per design (1/4 in minimum fails: ~75-80 mm stick, ~40 mm heater at 25 MW NOAK). Janssen pressure (mu 0.3, K 0.4, R_h = bed annulus area / cavity perimeter), plate stress p a^2 / (2 t^2) + F / t = tank.sigma_allow(T_max) (column creep, ~3 MPa). Thermal model: plate resistance t / k + wall film (1.3 + 5 d / D) k_bed / d added to the wall half resistance, plate heat capacity on ring 0 (estimate with stick walls only); plant: exact perimeter, plate mass costed at the iso graphite (column) price, in footprint, load, foundation and webs.
  - Price `costs.petcoke_per_kg` (default $0.25/kg, every scenario) on the 'storage petcoke' line; 'cavity walls (iso graphite)' its own line.
  - Same design, NOAK 25 MW: graphite 40.04% / $145.2M; 25 mm 39.42% / $170.9M; mix 39.55% / $163.7M (lower bulk density -> bigger tank; plates). Batch comparison: [opt_batch] `STORAGE_COMPARE`.
  - `iso_graphite` (2026-12-09): solid block with the iso graphite properties (gr_rho 1860, gr_cp Entegris ~2050-2180 J/kg K at 1700-2500 C, gr_tcx ~34-42 W/m K) at `costs.iso_graphite_per_kg` (NOAK $2 vs $0.50 storage graphite); batch tag `_iso`. Same-design check (graphite optima of batch_20261208_171852, screening): $25/MWh design +$10.6M lifetime capex (storage +$13.4M, tank -$5.4M), RTE +0.73 pt (swing 659 -> 772 C from the higher k, mass -18%); max-RTE design +$9.7M, +0.25 pt. Break-even iso price ~$1.0-1.2/kg at NOAK.
  - Not modeled: bed support floor, wall effect on packing near the plates, settling / ratcheting over cycles, gas other than argon at 1 atm.
- **Run reuse and physics changes:** `optimize.MODEL_REV` is written to each batch run's `inputs.json`; `batch.find_reusable` reuses only runs with the same value. Bump it whenever a code change moves results for the same inputs. Runs before 2026-12-04 (IG210 / cells change) have none and are never reused. 2026-12-07: '2026-12-07 2J_SS cells for FOAK / NOAK'. 2026-12-09: '2026-12-09 RTE without hold, capex installed, discounted opex'. 2026-12-10: '2026-12-10 RTE = conversion only, standing loss apart'. 2026-12-10b: '2026-12-10b coolant 25 C, bare +25 K, emis_end 0.7'. 2026-12-10c: '2026-12-10c coolant 25 C, bare +25 K, emis_end 0.7, floor air sized'. 2026-12-10d: + 'rejection 1/30, 1/50' (heat-rejection parasitic 1/30 kWe/kWth Pilot, 1/50 FOAK / NOAK, was 1/20; Nate: flat for now, may later depend on the coolant temperature and become an optimizer variable). Price runs count as finished when the folder has a report_*.docx (they write no optimum.json).
- **Heater cost** (per heater): `costs.heater_fixed` + element graphite mass × `heater_graphite_per_kg` (None = `iso_graphite_per_kg`) + `charge_electrics_per_kW` × heater power.
  - Without a scenario, `heater_fixed` is 0.
  - Scenario `heater_fixed` (Nate's values, 2026-11-24): Pilot $7,500, FOAK $6,000, NOAK $4,500, not scaled with heater power. The spreadsheet's 1 MW_th heater without its graphite body is $7,681 / $6,031 / $4,331, for reference.
- **Design variables** and their bounds are the `DESIGN_VARS` list at the top of the inputs cell, passed as `OPT_INPUTS['design_vars']`.
  - Names are fixed, but any order works, and the log rows store `x_names`.
  - Use `O.design_vars(opt)`, `O.var_bounds(opt)` and `O.var_integrality(opt)`. Module-level `DESIGN_VARS` / `BOUNDS` are only the defaults.
  - Current stick-length bound: 3–6 m.

**Placeholder costs (no scenario)**

| Item | Cost |
|---|---|
| Heater | element graphite mass × $/kg: A_cross × (H_block + t_top) × `heater.density` (1850 kg/m³), at the tank `column_graphite_per_kg` central value ($10/kg) unless `costs.heater_graphite_per_kg` is set (since 2026-11-24; was $5000 each), + $75/kW supply |
| Charge electrics | $75/kW |
| Inverter | $100/kW (peak AC) |
| Dry cooler | $125/kW_th |
| Grid interconnect | $150/kW |
| Shade RGF | $15k/m³ |
| Shade axle | $300/m |
| Shade motor | $1500 |
| Shade linkage | $2000 per stick |
| Cells | $1/cm² of cell area |
| Stick | $100/m + $2000 each |
| Structural steel | $3 / 5 / 8 per kg (low / central / high) |

## 5. Changes made after the documentation .docx was generated (commit `ca392810`)

History list. The documentation regenerated on 2026-12-31 (`docs/tinless_model_documentation_20261231.docx`, section 1.3 "What changed in this version") includes everything below and in §4 up to the oxide post rule; nothing here is pending in it. Several of the original documentation's "Items to review" were resolved by these changes.

- **Wall surface vs cell-center temperature (fixed).**
  - Radiation is now solved at the cavity **surface** temperature, coupled to the first conduction node through a half-cell resistance (`StorageModule.wall_half_resistance`).
  - Discharge: a linearized surface solve with an effective Jacobian `D_eff = D (I + R_w D)^-1` in the implicit wall update.
  - Charge: a per-ring Newton solve.
  - The surface runs about 21 K below the node center in discharge. Stick energy changed +0.8%; the charge took 51.6 h instead of 49.8 h at the same power.
  - Discharge results carry a new `T_wall` key.
- **Floor:** f_foot hot spot at the outlet column, `floor_limit()` (the design limit if set, else Annex M), v_air 10 m/s, T_limit_design 120 °C.
- **Foundation pressure** now includes the masses listed in §4.
- **Bearing plates** are costed as structural steel by mass (N_col × 0.36 m² × 50 mm × 7850 kg/m³ × $/kg).
- **L_bot** (bottom stack height) became an optimizer variable (2–4 m).
- **H_max** raised to 14 m. The block is always at least `min_lower_zone` = 0.25 m taller than the stick: a floor under the stick, the liner bottom, the felt pad and lower-zone radiation always exist, so there is no special case when L = H.
- **Run report** (`thermal/report.py`):
  - the model-settings table shows **as-run** values with a source column (YAML / optimizer input / design variable / sizing output);
  - a new section, "Round-trip efficiency vs cell efficiency";
  - wording "before parasitic loads".
- **Cell-efficiency statistics.** Optimizer records now include `eta_cell` (DC / heat absorbed by the active cells, life average), `RTE_frac_cell`, `E_cell_abs_MWh` and `E_dc_MWh`. The cycle result has the same quantities.
  - The ratio splits exactly: RTE = delivery (absorbed / AC bought) × cell efficiency × output (net AC / DC).
  - Runs logged before 2026-11-23 lack these fields.

- **Heater leads (2026-11-24).** `thermal/heater_leads.py`; cells `opt_leads` (after `opt_inputs`) and `lead_*` at the end of the optimizer notebook.
  - Lead model: 1-D steady, zones hot -> cold (default graphite / tungsten / water-cooled copper), each >= 5 cm (`min_zone_len`); a zone left at the minimum is tried removed (`optimize_with_skips`). Joints <= the colder material's T_max. Exact Thermax k(T) profile from block T_max (bottom face). Option: joint after the graphite opened when idle (`idle_break_after`).
  - **Decision 2026-11-30 (Nate): passive copper** (graphite / tungsten / copper, terminal clamp water-cooled at the top face only, graphite joint open when idle) is the system choice: `TABLE_DEFAULTS['cooled'] = False`, `LEAD_TABLE['cooled'] = False` in the notebook. A copper zone water-cooled along its length carries machining / pumping / leak risk not otherwise modeled: `cooling_cost_per_heater` = $5,000 (split over the leads, x soft costs; the table passes it to the optimizer as `cooling_per_lead`). The 'heater leads' capex line no longer names the lead type (`report.lead_capex_line` reads old and new names).
  - **Joints (Nate, 2026-11-30):** insertion joints, contact area pi D_j x 1.5 D_j; specific contact resistance per pair in `LEAD_DEFAULTS['contacts']` (graphite/W WC bond ~0; W/Cu fixed 10, actuated louver plug-in 20 micro-ohm cm2), Joule I^2 R_c at the joint. Idle disconnect moved to the actuated W/Cu joint (`idle_break_after='tungsten'`, table default), limit `break_T_max` 150 C (closed: joint; open: socket face; the withdrawn W pin is reported, ~1390 C for the Pilot $250 design: reconnection transient not modeled, open issue). Tungsten `d_min` 25 mm (neighbor widened to hold it). Pilot $250 lead: W 43 mm x 0.67 m, ~$37k per lead.
  - Lead comparison report (`thermal/lead_compare.py`, notebook cell `lead_compare`): 8 cases (copper / stainless x passive / water-cooled x connected / disconnected) for one run's best design -> `<run>/lead_comparison.docx`. Pilot $250 optimum (2 kA, t_top 2.4 m), before the cooling cost: copper water-cooled disconnected $40.8k per lead, copper passive disconnected $42.3k; disconnect saves ~$8k per lead; copper vs stainless and passive vs cooled within ~$2k; energy is ~88 % of a lead's lifetime cost.
  - Results with Pilot inputs, 8.98 kA, t_top 1.5 m: water-cooled copper about $96k per lead over the life connected, $57k with the graphite joint open when idle (Nate chose that, "option 2"). Tungsten is always worth it: graphite straight to copper costs 2.5x. Stainless passive is close to copper; tungsten short because the graphite/W joint sits at W's 2500 C limit.
  - Lifetime $/kA is flat within 3.5% over 3-12 kA, so the lead cost and losses scale with current I = P_heater / V; voltage only enters through I.
  - **In the system optimizer (step 3):** `opt['leads']['table']` = path of a lead table (`build_lead_table`: t_top x block T_max x 2 currents, cached in `opt_runs/_lead_tables` by an input hash). `evaluate_design` interpolates it per design: capex line 'heater leads', lead Joule on the heater supply / interconnect, cooled-copper load on the heat rejection, Joule + storage drain in E_in, rejection fans; the element graphite then covers H_block only. `leads.table: None` = old behavior.
  - Shared helper `optimize.lead_energies` (+ `heater_voltage`) is used by `evaluate_design` and by `cycle.run_cycle`: the full-cycle ledger has a 'heater leads' group (Joule, net heat from the storage) and lead heat on the rejection fans, so the full-cycle check RTE includes the leads (cycle runs made before 2026-11-24 evening do not; the report flags it).
  - Step 4: `HL.lead_for_design(cfg, opt, row, LEAD_INPUTS, LEAD_TABLE, lt=)` = full lead optimization of a design row with the table's settings + table error; notebook cell `opt_lead_detail`. On the p87 pilot best design (6.1 kA, t_top 1.4 m): table within 1.3% of the full optimum per lead.
  - Report: `write_report` runs the optimum's full lead optimization itself (`report.ensure_lead_detail`, ~4 min) when `lead_detail` is missing or for another design, and adds a heater-supply-voltage subsection when the `heater_voltage` cell (`HL.voltage_case`) ran. `opt_run` with `RELOAD_RUN` points `opt` at the run's own `lead_table.json`. p87 pilot optimum: 60 / 120 / 180 V -> RTE 27.00 / 27.47 / 27.60%, objective -$438k / -$530k vs 60 V (lead losses ~1/V; the element hits its 2600 C limit above 60 V).
  - Step 5: run report section 'Heaters and current leads' (`report._heaters`: heater sizing, lead-table values, plant lead energy, RTE without leads, and with `lead_detail` the lead zones, losses, table check and the section/temperature/heat figure). Model documentation section 4.8 (`thermal/docs_secE.py`): heater search, element, lead model, lead optimizer, materials, lead table, plant integration.

## 6. Workflow rules and pitfalls

- **YAML:** edit only the `yaml_content = """..."""` string in cell `a8c3d501` of `tinless system model.ipynb`, then run that cell. It writes the file with UTF-8 encoding, and the file has non-ASCII comments. Editing the .yaml directly gets overwritten.
- **Scratch and sweep cells** must load their inputs from the YAML themselves, not from globals defined in other cells.
- **When rewriting a notebook cell,** keep parameter values Nate has changed. He sets them on purpose to match the physical system.
- **Optimizer notebook, `opt_run` cell:** `LOG_DIR` is a fresh timestamped folder every time the cell runs.
  - To work with a finished run, set `RELOAD_RUN = 'opt_runs/<folder>'`, or the results cell loads an empty folder and `best` is empty (IndexError further down).
  - The setup cell recreates `FIGS`, so re-run the plot cells before the report cell.
- **Module reloads:** the setup cell reloads `thermal.*`; `opt_cycle` reloads `thermal.cycle`; `opt_report` reloads `thermal.report`. Changes elsewhere need the setup cell or a kernel restart.
- **`report.docx` open in Word** locks the file. `write_report` then saves `report_<timestamp>.docx` instead.
- **Cell efficiency:** the old hand-edited 55% override in `properties.panel_efficiency` is gone (2026-11-25). A flat efficiency now comes only from `cells.efficiency` (set in the inputs cell or a case override); the model calls `cells.electric_power`. Runs logged before 2026-11-25 have no `cells` key: the fit. Runs before 2026-12-04 used NOAK flat 55% and the linear graphite emissivity.
- **Heater supply voltage per scenario (Nate, 2026-12-01; since 2026-12-22 only the fallback for designs without `heater_V`).**
  - The values are Pilot 60 V, FOAK 80 V and NOAK 100 V, set as `heater.voltage` in `cost_scenarios.py`. With no scenario, the YAML `heater.voltage` applies.
  - `optimize.supply_voltage` / `case_cfg` apply it in `design_cfg`, the lead context, the lead-table points and the table cache key. It reaches the element sizing, the lead current I = P/V and the arc-clearance gap (100 V gives 13.3 in, 339 mm).
  - The voltage study sets `heater.voltage_override`, which wins over the scenario value.
  - Pilot runs are unchanged, since the YAML was already 60 V. Every NOAK/FOAK run before 2026-12-01 used 60 V.
- **Square heater cavities (Nate, 2026-12-01).**
  - Heater cavities are squares aligned with the stick squares, both turned 0° or 45°, whichever has the thicker thinnest wall (every pattern; on the checkerboard 0°, faces facing). Only those two orientations are considered (Nate, 2026-12-02: other angles aren't buildable or worth it; the old fine scan picked ~1° tilts for < 1 mm).
  - Minimum heater cavity: side 2(r_h + arc gap), with the gap at the face centers. The 1-D heater cell uses the perimeter-equivalent radius 4(r_h + gap)/π.
  - `A_hcav` is the square's plan area.
  - The spacing now uses the true areas: k d² = π(r_out² − r_in²) + S² + ρ S_h². The lattice graphite therefore equals the 1-D stick cell graphite; before this, ~10% more graphite was costed than stored.
  - Reports show the heater cavity as "<side> mm square". Older runs show "mm dia (round)".
  - Any run before this change needs a rerun to reflect it.
- **2-D plan-view conduction (`thermal/plan2d.py`, 2026-12-01).**
  - Runs once on the optimum's detailed full cycle; the switch is `RUN_2D_THERMAL_DISTRIBUTION` in `opt_cycle` and the batch setting `run_2D_thermal_distribution` (default on). It adds a report section.
  - Model: one periodic lattice cell, depth-averaged, transient, linear (backward Euler, splu once per phase), driven one-way by the 1-D stick/heater heat histories. The cavity walls exchange radiation through a well-mixed cavity mean. Heat flows are scaled so the 2-D mean follows the 1-D swing (`match_1d_swing`).
  - Cost: ~6 s per orientation at 40 mm cells (NOAK 25 MW, 5k cells); 20 mm takes ~40 s and changes spreads by under 3%.
  - NOAK 25 MW $250 optimum (checkerboard) results:
    - graphite spread ~212 K at the end of charge, set by the heater cavities and the same for both orientations;
    - ~110 K (45°) vs ~118 K (0°) through discharge; 71 vs 81 K at the end of discharge;
    - the hold evens it out completely;
    - hottest graphite 2391 °C at the heater wall vs a 2218 °C block average (T_cap limits the average only);
    - the lattice holds 11% more graphite per stick than the 1-D cell.
- **Graphite outline (Nate, 2026-12-02, option 3).**
  - Graphite fills the convex outline of the cluster's lattice cells (`layout.graphite_outline`): unit squares on the checkerboard, hexagons on hex6/hex3, triangles on the honeycomb. That's an octagon for the small checkerboard clusters, so there are no Thermax notches between the perimeter heaters.
  - The tank model counts it: m_graphite = ρ H (A_outline d² − cavities). The hot-zone circle (`layout.footprint`) now encloses the outline; before, it went through the outermost centers + d/2.
  - Effect: Pilot 12 + 21 graphite +24%, footprint 7.62 d instead of ~7.3 d. Large plants change by ~5–10%.
  - It changes optimizer results (cost, tank size, side loss), so earlier runs need a rerun.
  - The whole-plant 2-D model uses the same outline. Over the hold, the graphite evens to ~28 K (2174–2202 °C) in the test.
- **Whole-plant 2-D (`thermal/plant2d.py`, 2026-12-02; small plants only, the Pilot).**
  - Switch `RUN_2D_FULL_PLANT` in `[opt_cycle]`; batch setting `run_2D_full_plant`. It adds a report section.
  - The model covers every stick and heater of the layout. The graphite is the sites' lattice cells; Thermax with k(T) fills the rest of the hot-zone circle and the side wall out to r_o; the shell has convection + radiation to ambient. Roof and floor losses come from the tank model's per-area q(T) at each cell.
  - **Sticks:** each runs on its own shades. The heat draw comes from the 1-D stick model (`sim.axial_model.solve(control=True)` at a uniform wall T, tabulated). It is calibrated so a +13 K offset gives the 1-D mean wall, and so it reproduces the 1-D setpoint heat.
  - **Emitter temperature (Nate, 2026-12-02):** the stick table is looked up at T_em = (Σ ℓF T_s⁴ / Σ ℓF)^¼ of the cavity wall *surface*. That is exact for an isothermal shade octagon, consistent with the axially uniform liner. Each face's surface temperature comes from a quasi-steady balance each step: conduction over the half cell = radiation to the body. A lagged correction was unstable (radiative h ≈ 2300 vs k/(dx/2) ≈ 400 W/m²K). The Thermax cp is 2000 J/kg·K (Nate), read from `tank.thermax.cp` (added to both YAML cells).
  - **Heaters:** each runs at the cycle's heater power (within the element limit) until its nearest graphite reaches the 1-D T_max. Charge time is an output.
  - Output: per-stick DC, cell flux and wall temperature, and per-heater power, region temperature and element temperature, over time.
  - Lagged Thermax k (refactorized every 6 h); 3 cycles reach a periodic state (drift 0.1 K).
  - Cost: ~10 s per cycle at 100 mm cells, a few minutes at 50 mm.
  - Test on the matched Pilot design (screening fidelity, 100 mm):
    - every stick holds the flux target; DC per stick within 0.2% of the 1-D cell;
    - the outer sticks end the discharge ~80 K hotter than the center ones, because the perimeter heaters' extra graphite (62 vs 44 m² in plan) feeds them;
    - the center heater needs ~44 h and 10.5 MWh, the perimeter ones ~32 h and 7.5 MWh. The 1-D heater cell (N_ps/N_h graphite) charges in 33 h, so the bulk heaters are under-sized by that averaging;
    - side loss ~69 kW.
- **Removed features (Nate, 2026-12-01).**
  - Removed: shade W foil (`shade.outer_foil`), `shade.num_conduction_layers`, the tinless block outer-wall loss (`block_heat_loss_bool`, `T_sur`, `storage.th_ins`), and the rod heater (`heater.type: rod`, `heater.side_len`).
  - `heater.type` can be omitted: it defaults to the tube. (Since 2026-12-24 'hairpin' is the other option; the rod stays removed.) `TinlessSimulation` no longer takes these arguments.
  - The loss branch in `components.update_temps` stays for the legacy tin-loop `SystemSimulation`.
  - The W-foil shade studies in the model notebook (`scratch_shield_01`, `scratch_nshield_sweep`) are marked retired.
  - Kept for now: liner W foil, porous shade, local radiation, Monte Carlo view factors, TaC/ZrC liners.
- **Optimizer YAML (2026-12-01).**
  - The optimizer notebook has its own YAML cell, `opt_yaml`, placed before `opt_setup`. It writes `tinless_optim_input.yaml`, which `opt_setup` loads (`OPT_YAML`).
  - It holds only the fixed physics the optimizer reads. The design variables, fidelity, $ rates and heater power/cavity are set elsewhere.
  - With no design in that YAML:
    - `design_from_cfg` returns None, so there is no x0 and no baseline;
    - the lead-study cells take `LEAD_DESIGN` = `best[0]`;
    - lead-table points need no design.
  - Checked identical to the full YAML on the Pilot $250 optimum: same lifetime cost and the same lead-table keys.
  - `tinless_model_input.yaml` (model notebook) is unchanged.
- **Plant rating per scenario in the batch (2026-12-01).** Set by `BATCH_SETTINGS['rated_MW']` = {'Pilot': 1, 'NOAK': 25}, with `OPT_INPUTS['P_rated']` as the fallback. NOAK batch runs before 2026-12-01 were 1 MW by mistake. Run folders are now named `..._<MW>MW`.
- **Matched case (2026-12-02, `thermal/matched.py`, cell `[opt_matched]`).** Nate's question: how much worse is a pilot built as a slice of the NOAK design than the best pilot?
  - A batch case given as a dict: `dict(scenario='Pilot', price=250, P_rated_MW=1, match=<NOAK run>, free_vars=['t_side', 't_top', 'L_bot'], compare=<Pilot run>)`.
  - The source optimum is re-evaluated with the current code first (`matched.reference`). Its design variables (except `free_vars`), T_min, block volume factor, heater power and cavity size, layout pattern, targets and geometry rules are then pinned (`opt['pinned']`; pinned variables have lower = upper bound, and `run_de` searches only the free ones).
  - `evaluate_design` uses `pinned_discharge` (no shade-open sizing) and `pinned_heater` (one charge run; the charge time is an output). `plant_counts` uses the pinned cavity. `O.cycle_setup` gives the full-cycle config for normal and pinned runs; it's used by the batch and `[opt_cycle]`.
  - The supply voltage stays the case's own (Pilot 60 V; Nate, 2026-12-02), so the element is re-sized for the pinned power inside the pinned cavity (`pinned.heater.r_cav`, `O.pinned_area_ratio`).
  - Output: `opt_runs/<time>_p<price>_pilot_<MW>MW_matched/report_Pilot_1MW_p250_matched_<date>.docx`, plus `matched.json`. Report section 1 compares this plant with the source optimum and the comparison optimum.
  - Test (2 generations, leads off): 12 sticks + 21 heaters, 33 h charge. With the NOAK insulation the floor fails, so the insulation must stay free.
- **`print_outputs_bool`** only controls printing; it doesn't affect optimizer runtime.
- **Screening vs detailed fidelity:** the optimizer ranks designs at screening fidelity. The verify and cycle cells re-run the top designs at `O.DETAILED` (1/3 m rings, 2^14 rays, full timestep), and the report tabulates the difference.
  - In a timestep study on one design, screening stick energy was within about 1% of detailed (see §9 for the known step-size errors).
- **Life-average vs clean-cycle RTE:** the report's full-cycle RTE (clean cells) is higher than the optimizer's life-average RTE, which includes wear.

## 7. Results so far

| Run | Price | Designs (feasible) | Best: lifetime cost / capex | Net RTE (life avg) | Notes |
|---|---|---|---|---|---|
| `20261119_143649_p75` | $75 | 376 (159) | $378M / $82.5M | 36.7% | early, short |
| `20261119_164422_p75` | $75 | 3328 (2855) | $314M / $78.9M | 36.8% | L pinned at the old 6 m bound and shade at 3 in; bounds widened after |
| `20261120_150244_p75` | $75 | 614 (209) | $321M / $88.0M | 37.1% | stopped early |
| `20261120_161611_p150` | $150 | 3328 (2137) | $541M / $91.3M | 37.9% | current model (wall fix, L_bot, H_max 14, 120 °C floor) |

The p150 optimum:

- 107 sticks + 107 heaters;
- stick 204 mm × 9.45 m in a 315 mm liner, block 10.86 m tall;
- flux target 8.0 W/cm²;
- block 1772–2356 °C;
- shade 3.375 in;
- insulation 2.19 m side / 1.78 m top, L_bot 3.33 m;
- tank 39.2 m diameter × 29.2 m;
- heater 585 kW each, interconnect 63.9 MW.

Full cycle at screening fidelity, clean cells:

| Quantity | Value |
|---|---|
| Net RTE | 38.9% |
| Cell efficiency (DC / absorbed) | 46.1% |
| RTE / cell efficiency | about 85% |
| Delivery (absorbed / AC bought) | about 89% |
| Output (net AC / DC) | about 95% |

Observations worth knowing:

- **Liner temperature.** During discharge the liner inner face runs at about 1605–1650 °C, mostly near 1605 °C. The TPV fit peaks at 1845 °C (48.5%), so the cells run about 2 points below their best efficiency. Liner temperature is tied to the flux target through the shade control.
- **55% what-if.** With a flat 55% cell efficiency, the same layout re-sized gives about 47.0% net RTE on the clean cycle and 45.8% life average. RTE / cell efficiency stays at about 85% because delivery and output don't depend on the cells.
- **Floor study** (previous optimum):
  - at 6 m/s the column hot spot was about 191 °C;
  - at 10 m/s it was 148 °C (+$1.2M objective);
  - L_bot 3 m brings it to about 112 °C.

  That is why L_bot became a variable.

## 8. Known simplifications and things not modeled

- All cells run in step: synchronous operation, no edge-cell effects in the grid.
- No heat loss through the hold-phase door or the roof penetrations (sticks, heaters, shade axles), and no gas-tightness cost for the penetrations.
- The round floor is treated as a rectangle with single-pass air flow.
- Charging and discharging cells are annular analysis cells with an adiabatic outer radius; the real layout is a checkerboard.
- Argon cost is ignored. Several costs are placeholders (§4).
- The deposition convection factor is a fixed ×3.5 (shape-dependent; see §4).

## 9. Optimizer speed (2026-11-25) and deferred work

Done 2026-11-25 (Nate): screening fidelity dz 1.0 m / 2048 vane rays / Newton tol 1e-7 (sensitivity study on 8 p87
designs: capex + energy within 0.6% mean / 1.4% max of DETAILED, RTE 0.1 pts, 0.44x the time); vane view factors
traced once per design (in-memory cache, `axial._VANE_ENC_CACHE`); two-anchor vane solve per step
(`VaneHybridRadiation.ALL_ANCHORS = False`; docs and one test set it True); `layout.pattern = 'all'` (or a list)
evaluates every pattern in one design (sizing / worn-cell run shared; record = best pattern, `by_layout` = all;
`O.layout_bests(rows)`); sizing warm start from the nearest sized design (`sizing.warm_start`, `warm_dist` 0.25;
`warm_*.jsonl` in the run folder); DE population seeding from earlier runs (`SEED_RUNS` in `opt_run`,
`run_de(seed_rows=)`, 30% of the first population); `TankResult.cell_sink` built lazily; one heater-search sink per
search. One evaluation of the pilot optimum, one core: 54 s -> 19 s (one pattern), 21-29 s (all four).
Small plants: a ~1.5% change in stick power can cross a stick-count boundary and jump the plant a whole feasible
layout step (honeycomb 7 -> 10); always verify the top designs at DETAILED.

Still deferred:

1. Interpolate the discharge step that crosses the T_min cutoff. Today that step is dropped from the stick's energy but counted in the discharge time.
2. Fix the shade-opening lag. `sizing.shade_open_point` pairs the shade fraction with the end-of-step temperature, so the opening is detected about one step late.
3. Then re-test larger / uniform timesteps (x3 / x4 were rejected on 2026-11-25: < 20% faster, stick count changed on 3 of 8 designs).
4. Asynchronous DE (no generation barrier; the p87 run kept 89% of its workers busy): ~10%.

Other open items: the optimal flow-path layout for the round floor; heater power / charge time as an
optimizer variable; the door and penetration losses.

## 10. Glossary

| Term | Meaning |
|---|---|
| stick / powerstick | Square TPV cell assembly inserted into the cavity during discharge |
| liner | Graphite (or grafoil) square tube around the stick; its inner face is the emitter the cells see |
| shade / vanes | 8 rotating graphite-felt vanes around the liner that throttle radiation to hold the flux target |
| f_shade | Shade open fraction |
| flux target / avg_flux | Heat absorbed by the active cells per cm², held constant by the shades |
| shade-open sizing | Block sizing in which the shades reach fully open exactly at the end of the 50 h discharge |
| swing | T_max − T_min of the block |
| D, D_cell, D_bare | Degradation = deposit / 10 nm |
| delivery | Heat absorbed by the active cells / AC bought |
| L_bot | Bottom stack height under the hot zone (support columns + Thermax) |
| f_3D, f_foot | Column heat-spreading factors: total heat and foot hot spot |
| screening / DETAILED | Optimizer fidelity levels (§3, §6) |
| RGF | Rigid graphite felt |
| CFC | Carbon-fiber-reinforced carbon |
| Thermax | Tank insulation material (side, top and bottom stack; k(T) in `properties.thermax_tcx`) |

## 11. RTE-target mode: minimum capex at an RTE target (2026-12-03)

Nate's approach from 2026-12-03 on: give a target net RTE and minimize lifetime capex, then plot capex vs RTE
for different setups (cell cost / efficiency, cycle time, rating / discharge duration). Customers care about
capex vs RTE, and the electricity price is not known, so **nothing in this mode depends on `elec_price`**. The
old objective is still the default; the git tag `pre-rte-target` (commit 44e3350b) is the optimizer before
this mode.

- **Inputs.**
  - `objective: {mode: 'min_capex', rte_target: 0.30, rte_tol: 0.001}`.
  - Objective = `capex_total` (capex + O&M opex, present value since 2026-12-09; with soft costs).
  - Net RTE < `rte_target` is a constraint violation ('rte').
  - `rte_tol` 0.001 = 0.1 percentage point (Nate: "don't want it off by >0.1%").
- **Heater leads without a price.**
  - Each lead-table point used to hold the lead minimizing capex + `elec_price` × lifetime losses.
  - In this mode the table gets a fourth axis, the loss weight w (`heater_leads.LEAD_W_GRID` = 0, 25, 50, 100, 200, 400 $/MWh). Each w gives one lead, from the cheapest lossy one to low-loss ones.
  - The optional design variable `lead_w` (`optimize.LEAD_W_VAR`, added by `build_opt`) picks each design's lead along that range, so the leads are the cheapest that meet the target together with the rest of the plant.
  - The table build is about 6× the time (cached per setup).
  - Above w = 400 the leads barely improve: one point lost 332 → 325 kWh per cycle from 400 to 1600.
  - The lead-detail step re-optimizes the optimum's real lead at its own w.
  - Without a lead table `lead_w` is pinned at 0.
- **RTE trim** (`thermal/rte_target.py`, batch step 5b).
  - The optimizer searches at screening settings, which differ from detailed by about 0.1 point of RTE, and it stops on a capex stall. So the best design is re-run at detailed settings.
  - If cheaper designs in the log missed only the RTE target (the target limits the design), a parallel line search (2 rounds × `trim_n_line` points) toward the nearest such design, or toward a design ≥ 2 × tol above the target when the best falls below it at detailed settings, brings RTE into [target, target + tol].
  - Statuses:
    - 'in band';
    - 'not limiting' (the cheapest design already beats the target);
    - 'cheaper above band';
    - 'not reached';
    - 'failed'.
  - The chosen design becomes `best[0]` for the cycle, leads and report, and is saved as `optimum.json` in the run folder.
- **Batch cases** (`thermal/batch.py`).
  - Example: `dict(scenario='NOAK', P_rated_MW=25, rte_target=0.44)`; price not needed.
  - Setup keys for any case: `cycle_hr` (sets cycles_per_year and the full-cycle check), `charge_hr`, `duration_hr`, `overrides` (dict merged after the cost scenario, so it wins over it), and `tag`.
  - **Operating modes (2026-12-04, Nate's request):** `charge_ratio` = charge time / discharge time (charge_hr = ratio x duration_hr; not together with charge_hr). `batch.cycle_hours` / `cycle_text` give a case's cycle = charge + hold + discharge; `check_cases` stops a batch at launch when charge + discharge > cycle. The `[opt_batch]` cell builds the cases from `OP_MODES` (name -> cycle_hr, duration_hr, charge_ratio; the name is the tag) x `RTE_TARGETS[name]`. First set: daily 24 h = 12 + 0 + 12, weekly 168 h = 50 + 68 + 50, monthly 720 h = 50 + 620 + 50. Planned later: charge 25 / 50 / 75 h at a 1-week cycle and 50 h discharge (charge_ratio 0.5 / 1 / 1.5), and discharge 25 / 50 / 75 h at 1:1 in a 1-week cycle.
  - **Charge window (2026-12-04):** the discharge runs ~0.5-1 h past the rated duration to its cutoff (12.5 h for a 12 h duration). `optimize.charge_window` = min(charge_hr, cycle - that discharge); the heater search (and `cycle.run_cycle`) sizes the heaters for it, so a zero-hold cycle closes (daily: 11.5 h). Weekly and monthly are unchanged (plenty of hold). Before this, a daily design failed the cycle_time constraint by ~0.4 h.
  - Spot checks: the weekly 44% NOAK optimum gives 34.5% RTE on the monthly cycle. A rough daily design (flux 15) gave ~43% with lifetime capex $556M on $83M initial: 365 cycles/yr -> 29 cell replacements and 264 cleanings, so wear dominates daily cycling.
  - **Reusing runs (2026-12-04, Nate's request):** `reuse_runs=True` (default; or a list of folders / patterns; False = always run). Before an RTE-target or maximum-RTE case runs, `batch.find_reusable` looks for a finished earlier run (optimum.json, or an RTE-target run whose optimizer finished with no feasible design) with the same `inputs_key`: the effective optimizer inputs (scenario and overrides applied, numbers to 10 digits; ignored: lead-table path, lead_w bounds, value sources, the unused electricity price). Runs from 2026-12-04 on also record `cfg_hash` (YAML) and `lead_hash` (lead inputs) in inputs.json, and those must match too; older runs are matched on the optimizer inputs only (the log says so). Code changes are not detected. The reused run stands in for the case: log lines `reused:` + `run folder`, its optimum or no-feasible result (so skips and the maximum-RTE case follow), seeding, and the curves / batch report under the new batch's case name (`rte_curve.names_from_log`, `collect(..., names=)`). Checked: a weekly-mode case built from the 44% run's inputs finds the 2026-12-03 40/42/44% optima and the 46/48% no-feasible runs; a changed limit or bound finds none.
  - **Batch queue (2026-12-11, Nate's request):** `batch.launch_queue([(name, cases), ...] or [dict(name, cases, settings)], base_cfg, opt_inputs, lead_inputs, lead_table, settings)` runs several batches one after the other in ONE detached process (`python -m thermal.batch --queue opt_runs/queue_<time>.json`); each batch is a normal `run_cases` with its own log `opt_runs/batch_<time>_q<k>_<name>.log` (+ .pid written when it starts, so `status` / `watch` / `latest_log` work per batch), run folders and summary report. A batch that raises is logged ('batch FAILED' + 'batch done in ... (FAILED)') and the queue goes on. `queue_status` / `watch_queue` / `latest_queue`; `stop(queue path)` stops the whole queue. Notebook `[opt_batch]`: every case list is also kept by name in `CASE_SETS` ('op_modes', 'flux', 'storage', 'deposition', 'cell_cost', 'charge'); `QUEUE = (names...)` (non-empty) launches those as a queue instead of the single `BATCH_CASES`; `STANDING_MAX` is applied to every set. Code pulled while a queue runs reaches each new case's worker processes (spawned per case) but not the queue process: don't pull mid-queue. Tests `tests/test_queue.py` (run_cases stubbed).
  - **Case labels in reports (Nate, 2026-12-11; keep for every new batch / report):** state what every case shares ONCE at the top and name each case only by what varies. Never repeat the full 'NOAK 25 MW 168 h cycle 50 h discharge ...' case name on every row / column / legend entry. Baseline storage medium = 'carbon block' (not 'graphite block'); baseline deposition = 'full deposition' (others 'clean cells', 'no deposition'). `batch_report`: each case gets facets (`_facets`: plant, tag, storage, deposition, cells (cell-cost override), fix, cycle, charge, discharge, ratio, objective incl. the standing cap); Overview bullets 'Common to every case: ...' (`_common_text`) and 'The cases differ only in ...'; case table, column headings (`_side_by_side`: what varies within the table), legend / sweep lines (what varies between lines), group headings (`_group_head`: what varies over the batch but not within the group). Tables / figures split by operating mode (`MODE_FACETS`) only when the batch has RTE-target curves; price + max-RTE batches and sweeps share one table. Run reports: a 'Case:' line under the title (`report.case_text`: plant, objective, cycle = charge + hold + discharge, storage medium, deposition, fixed flux, cell cost, tag) and the storage medium's own name in 'What was optimized'.
  - **Finishing / re-reporting runs (2026-12-11):** `batch.finish_runs(batch inputs.json, [run folders], log)` (or `python -m thermal.batch --finish <inputs.json> <log> <run> ...`) redoes everything after the optimizer (detailed check, trim / max-RTE pick, cycle, 2-D, leads, report) from the run's logged designs (`run_case` with settings `resume_dir`: the run's inputs.json opt, optimizer skipped). For a report that failed or must be rewritten; same results only with the same `MODEL_REV`.
  - **Long holds are cheap:** the optimizer and the 1-D full cycle take the hold loss in one step (loss at T_max x hold time). Only the 2-D plan-view steps through the hold (300 s steps, matrix factored once per phase): ~4x the weekly time for the monthly cycle, tens of seconds.
  - Overrides work through `opt['overrides']`, which `apply_scenario` applies last.
  - Cases with the same setup seed each other (`setup_key`); run the targets in increasing order. Target 0 = the cheapest design.
  - **Fixed design variables and the cell-flux sweep (2026-12-07, Nate's request):** case key `fix={'avg_flux': 10.0}` pins those design variables (lower = upper bound, `batch.fix_vars`), every other one searched. The value replaces the inputs cell's search range (Nate's `[opt_inputs]` had avg_flux 18–20 that day) but must lie in the model's range (wider of `O.DESIGN_VARS` and the inputs bounds). Case name gets ' flux 10 W/cm2', run folder '_flux10'. Each fixed value is its own setup (`setup_key`: RTE-target skips, one max-RTE case each) but cases that differ only in `fix` seed each other (`seed_key`; seeds are clipped onto the pinned value). The lead table key ignores design_vars, so one table per objective. `[opt_batch]`: `FLUX_SWEEP` / `FLUX_VALUES` / `FLUX_PRICE` / `FLUX_MODE` build NOAK 25 MW cases at each flux for $250/MWh lifetime cost and for max RTE. Batch summary (`batch_report._sweep_section`, Nate 2026-12-07): a 2x2 figure of net RTE, lifetime capex, standing loss (%/day = insulation loss per day over the cycle / heat stored over the full swing, optimum.json `loss_pct_day`) and footprint (tank plan area pi D^2/4) vs the fixed value, one line per objective; a comparison table of every case; then for the lowest, middle and highest value of each objective (`sweep_picks`) one whole-plant plan / elevation figure per objective (`_plant_figure`, shared scale) and each run's own `figures/cycle_timeseries.png` with a plant caption; single fixed points are left out of the capex vs RTE figure. Recent optimum fluxes for reference: RTE-target NOAK 6.5–7.3 W/cm2, $250 NOAK 6.3 (2026-12-01 run) and 12.7 (2026-12-07 run, best logged design).
  - Run folders: `<time>_rte440_noak_25MW[_layout][_cyc72h][_tag]`. Reports: `report_NOAK_25MW_rte440_<date>.docx`.
- **Curves:** notebook cell `[opt_rte_curve]` and `thermal/rte_curve.py`.
  - The cell collects run folders (a batch log, a list, or every `opt_runs/*_rte*`) and groups them by setup.
  - It plots lifetime capex (or initial capex, $/kW, $/kWh) vs RTE, one line per setup. Filled markers: the target limits the design. Hollow: not limiting.
  - It writes a CSV.
- **Checks (2026-12-03).**
  - The default mode reproduces the tagged code exactly: the same objective for a logged NOAK design, to all digits.
  - Smoke test of one NOAK design: lead_w 0 → 200 $/MWh triples the lead capex ($2.5k → $7.0k per lead), cuts lead losses 60 → 38 MWh per cycle, +0.38 point RTE, +$0.7M plant capex.
- **Bounds (notebook `[opt_inputs]`, 2026-12-03).**
  - liner_side 0.15–0.40 m;
  - L 4–6 m;
  - avg_flux 3–15 W/cm²;
  - L_bot 2–5 m;
  - shade thickness pinned at 3 in (`shade_8th` 24..24): the cost was flat across 1–6 in in every run.
  - Earlier NOAK optima sat on the old lower bounds of liner (0.2 m) and flux (5 W/cm²).
  - Pinned variables are left out of the search, the population size and the warm-start distance. A seeded run with a pinned variable used to crash in `seed_population`; fixed.
- **First curve (batch_20261203_144440: NOAK 25 MW, 55% cells, 50 h charge and discharge, 168 h cycle).**
  - RTE 40%: $88.2M lifetime capex (in band).
  - RTE 42%: $91.9M (in band).
  - RTE 44%: $103.0M at 44.21% ('cheaper above band': the run stalled at 20 generations, not fully converged).
  - 46, 48 and 50%: no feasible design. The highest RTE of about 9,800 designs was 45.4%.
  - The highest-RTE designs sit near the bounds: L ≈ 6 (max 6), t_side ≈ 2.9 (max 3), L_bot ≈ 4.5–4.9 (max 5), avg_flux ≈ 3.8 (min 3). The ceiling may be partly set by the bounds.
  - The unreachable targets cost about 1 h each.
- **Out-of-reach targets and the maximum-RTE end point (2026-12-04, Nate's request).**
  - Third objective mode `max_rte`: maximize net RTE; every other constraint is kept and there is no RTE floor.
  - Lifetime capex only breaks near-ties: `optimize.MAX_RTE_CAPEX_W` = 1e-9 per $, so $10M = 0.01 point.
  - Ranking goes through `O.obj_rank` (= `obj_cost` in the other modes). `obj_cost` stays the lifetime capex, so every $ display stays honest.
  - The lead table and `lead_w` are handled as in `min_capex` (`O.capex_modes`).
  - Batch: an RTE-target case stops after `nofeas_gens` (6) generations with no feasible design (`StallStop.nofeas_gens`). The setup's later cases with a target at or above it are skipped. With `run_max_rte` (default True), a maximum-RTE case of the setup (`rte_target='max'`, folder `_rtemax`, report `..._rtemax_<date>`) runs right after the failed case, once per setup, seeded from the setup's runs.
  - Its optimum is the checked top design (verify step) with the highest RTE at detailed settings, saved as `optimum.json` with trim_status 'max RTE'.
  - `[opt_rte_curve]` plots it as a diamond at the right end of the setup's line.
  - **Purpose and pick (2026-12-04, Nate):** the max-RTE case shows where a setup's curve ends: the maximum feasible RTE. The capex weight is deliberately very weak (`MAX_RTE_CAPEX_W` = 1e-9 per $, $1000M per point); it only keeps the end point off a design that is hugely more expensive than one a hair below it, which would mislead readers. It is NOT an elbow finder (Nate: don't look for the curve's elbow here). After the search, `batch.near_max_pick` re-runs at detailed settings the `max_rte_n_cand` (6) cheapest logged designs within `max_rte_window` (0.002 = 0.2 point) of the highest screening RTE, plus the verify step's top designs, and keeps the best by that same objective. The highest RTE among them and its capex are kept (`max_rte_found`, `max_rte_capex`) and shown in the reports.
  - **Minimum-capex edge on the plot:** `rte_curve.fronts(runs)` = Pareto front of every logged design (feasible apart from the RTE target, screening) per setup, drawn as a thin step line (`plot(..., fronts=)`); in `[opt_rte_curve]` (`RTE_CURVE_FRONT`) and the batch summary.
  - **Corner seed:** `batch.rte_corner` puts the highest-RTE seed design with flux at its minimum and L, L_bot, t_side, t_top and lead_w at their maxima into the first population (`RTE_CORNER`, from a linear fit over the top-RTE designs of the 2026-12-01 NOAK runs). It is one member; the search does the rest. RTE is not monotonic in every variable (T_max, liner, stick fraction, block height), so there is no corner-only shortcut.
  - **Shade thickness stays pinned at 3 in:** in the 2026-12-01 NOAK 25 MW run with it free (4,214 designs), the top 2% by RTE used 2.4–4.4 in (median 3.25), and over its whole range the linear-fit effect was about +0.2 point.
- **Batch summary report (2026-12-04, Nate's request):** `thermal/batch_report.py`, written by every batch at its end (`batch_report=True`) as `opt_runs/batch_<time>_summary.docx`, or by cell `[opt_batch_report]` for any log.
  - It reads the log (the cases in order, run folders, skipped and unreachable cases) and each run's optimum (`rte_curve.load_optimum`).
  - Contents: an overview (capex range, $M per point of RTE between points, the highest RTE), the capex vs RTE plot (a dashed line at the highest RTE seen when a setup has no maximum-RTE case), a case-outcome table, the optimal designs side by side (results, plant, heater leads), the lifetime capex breakdown side by side, and the setup and bounds.
  - **2026-12-07 edits (Nate, from the tower PC; spec `batch_report_edits_20261207.md`):**
    - `_side_by_side` matches rows by label (every row any case has, '-' where missing). Before, a maximum-RTE case's extra 'Highest RTE found' row shifted its column.
    - One sub-section and table per operating mode (`_mode` = setup without the fixed values) in 'Optimal designs' and 'Lifetime capex breakdown'.
    - Removed from the designs table: initial capex, the Operation group, the Search group (at-a-bound row and its footnote). `_at_bounds` stays (test_rte_target uses it).
    - New row 'Liner inner T at the target flux [C]' (`cells.liner_T_at_flux(cfg)`: the liner inner-face T at which clean cells absorb `storage.avg_flux` with the model's stick table; = T_design for free _opt / 2J_SS cells). The report rebuilds the design cfg with `optimize.design_cfg` from the run's `report_inputs.json` `base_yaml` (else the YAML `inputs.json` names): `_liner_T_C`.
    - Rows 'Breakeven electricity price vs the next lower-RTE design' and '... vs the cheapest design' [$/MWh] (Nate, 2026-12-08; moved to the 2026-12-09 terms on 2026-12-10), RTE-curve modes only (not fixed-variable sweeps): `_breakeven(cs)` = (cost_B - cost_A) / (E_A - E_B), cost = `capex_total` (capex + O&M opex, the curve's own cost), E = energy lost per year (AC in - net AC out, every loss of the design cycle incl. standing: `E_lost_life_MWh`; 'no energy saved' when a higher conversion RTE is offset by a larger standing loss) x the annuity factor at `economics.discount_rate` over `lifetime_yr`, i.e. the discounted MWh the electricity opex prices (undiscounted lifetime MWh at rate 0 or for older runs). Taken along the mode's front: designs deduplicated by (RTE, cost), any design another beats on both shown as 'dominated'. Above the price, the higher-RTE design has the lower capex + opex.
    - Section 'Elbow designs by operating mode' (Nate, 2026-12-09), after the capex and opex breakdown: `_elbow_table`, one column per capex vs RTE mode (headed by its batch tag, `_mode_short`) holding the mode's elbow design (`_section_picks` middle pick; modes with fewer than 3 distinct designs left out): net RTE (conversion only), standing loss %/day, all-in RTE (`RTE_hold`), both breakeven prices, capex installed (`capex0`) total / per kWh stored / per kW rated, O&M opex, capex + O&M opex, and the installed capex breakdown as $M (share of capex), items under $0.05M in every column dropped.
    - Per mode, a to-scale plan (top) / elevation (bottom) figure of the lowest-RTE, elbow and highest-RTE designs, one shared scale (`_section_picks`: RTE-target and max-RTE cases when any, same optimum counted once, elbow = intermediate point farthest below the corner-to-corner line with both axes scaled; `_plant_geometry` from the saved N_ps, pitch, r_in, heater_cavity_side, D_hot, D_tank, H_tank, layout and design via `layout.plan`; `_plant_figure`). A missing number leaves that design out. Sweep modes (every case fixed) skip it; the sweep section draws the same figure for its lowest / middle / highest values instead of embedding `cycle_layout.png`, which only shows a window about the center for large plants.
  - Last night's batch: every optimum has L at 5.95–5.96 m (max 6), so the bound is flagged.

## 12. Sensitivity runner (2026-12-25)

`thermal/sensitivity.py` runs the one-at-a-time sensitivity study straight from the assumptions workbook (`docs/Tinless_model_assumptions v6.xlsx`, sheets 'Sensitivity targets' and 'Runner settings'). Spec: `sensitivity study/SENSITIVITY_RUNNER_SPEC.md`. Tests: `tests/test_sensitivity.py`.

- **Workbook = the study.** Medium values set the baseline, Bear / Bull the tests; Method, Include, budget and the runner settings come from the sheets. Columns are found by header text. The input workbook is never written: results go to `<out_dir>/<workbook name> results.xlsx` (columns P–S filled on the first row of each ID with a comment on how each number was made, gray when inside the noise band; new sheets 'Results' and 'Tornado').
- **Model key column** (T): `opt:<path>` (case overrides), `yaml:<path>` (input-file setting; list indices and `*`, e.g. `emissivity_tables.0.value.*.2`), `prop:<name>`, `lead:<path>` (lead inputs: a rebuilt lead table), `table:ss_R_sub` (regenerated 2J_SS table in `data/ss_tandem_2J[_bear]_Rsub<R>.npz`, cached), `scale:<key>;<key>` (multiplier on each key's effective baseline value), `design:<name>`. Column U = unit expression in x (safe evaluator: numbers, x, + - * / **). Column V = lead table `baseline` (the baseline run's table reused) or `rebuild`.
- **Rows under "Not in this study"** are never tested, but a keyed one's Medium sets the baseline (cells.case, heater.type, standing_max).
- **Medium vs code** is printed first and saved as `medium_vs_code.txt` (relative tolerance 1e-4). With the Dec 23 inputs the runner changes: arcing 1000 → 100 V/in, T_cap 2600 → 2500 C, standing_max 1.5 → 1 %/day, and cell cost 1.872 → 1.87 $/cm2 (the sheet's rounding). Nate decides these before the tower run.
- **Items, in priority order:** baseline (unseeded, full batch steps; or `baseline_run`) → quick pass (no optimizer: every included test at bear and bull on the baseline optimum + `quick_designs` best distinct logged designs, each on its own layout, in one process pool; design slices; binding check; local lead tables for `rebuild` rows) → null case (Medium re-optimized seeded) → re-optimized tests (largest quick change first) and pinned design tests → binding slots → all-bear / all-bull → interaction corners → confirm runs → second seed → fill. Each optimizer item is one `batch.run_cases` case with the light steps (no cycle, lead detail, 2-D, batch report; n_verify 1; seeded from the baseline; `reuse_runs`). Budget: an item that would end past `budget_h x (1 - margin)` is skipped; the seeded-run estimate becomes the running mean of measured runs.
- **Binding rule:** a tighter limit matters only if the baseline optimum breaks it; a looser one only if the limit is active (within `binding_tol`). Otherwise Δ = 0, "not binding".
- **Δs:** re-optimized = against the null case (else the baseline); quick = the best candidate against the baseline optimum re-evaluated at the Medium inputs. Noise band = the larger of the null's and the second seed's difference from the baseline.
- **State:** `plan.json`, `results.json` (atomic, after every item), `sensitivity.log`, `batch.log`, `summary.md`. `--resume <out_dir>` skips finished items. A failed item is logged and the study goes on.
- **Run it:** `python -m thermal.sensitivity "docs/Tinless_model_assumptions v6.xlsx" --dry-run` (plan, hours, Medium vs code), `--yes` (run), `--resume`, `--inputs <file or run folder>`, `--tiny` (tests 2 and 7, maxiter 3, popsize 3, one quick design, hex6 only: end-to-end check), `--lead-table <lead_table.json>` (the baseline, and tests that keep the baseline's table, reuse this table instead of building one). The tiny run on Dec 25 (Dec 23 inputs, Dec 22 NOAK lead table) took 0.6 h: `opt_runs/sensitivity_tiny_20261225`. Its numbers are only a plumbing check, not results. From a notebook: `S.launch(workbook)` (separate process, keeps the PC awake), `S.status(out_dir)`, `S.stop(out_dir)`.
- **Inputs:** `opt_runs/sensitivity_inputs.json` (base_cfg, opt_inputs, lead_inputs, lead_table), written by the optimizer notebook's `[opt_batch]` cell every time it runs; a `batch_*_inputs.json` or a run folder (its `report_inputs.json`) also works.
- **New model settings it uses (unchanged behavior when absent):**
  - `opt['yaml_overrides']`: nested input-file settings merged on in `optimize.case_cfg` (dicts merge, lists replace), so every evaluation, worker, full cycle and lead table sees them; also applied in `heater_leads._table_point`, `build_lead_table`, `table_key`, `lead_for_design`, `voltage_case`. Part of the lead-table key and the batch inputs key when given.
  - `opt['properties']`: `storage_rho`, `storage_cp`, `storage_k`, `thermax_k_mult` → `properties.apply_overrides`, called at the top of `case_cfg` in every process (reset to the code values when absent). `thermax_tcx`, its integral and plant2d's Thermax profile scale with the multiplier; the petcoke bed's k table is cached per particle k.
  - Emitter options `gray_const:<eps>` and `IG210_scaled:<edge_um>:<factor>` for `graphite_emissivity.emitter`.
  - Batch settings `lead_table_file` (a given lead table copied into the run folder and used as it is; its content is part of the lead hash; the report says "lead table reused from …") and `seed_frac`. Report ctx `lead_detail_auto` False (the batch's `run_lead_detail` False) skips `ensure_lead_detail`.
