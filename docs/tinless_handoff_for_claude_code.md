# Tinless system model and optimizer: handoff for Claude Code (tower PC)

**Who this is for:** a Claude Code session in VS Code on Nate's tower PC. That session has none of the
conversation history or the per-user memory from the development laptop. This file replaces both.

**Main job on the tower:** heavier runs, starting with **sensitivity studies** on the inputs the
optimizer does not vary, and **material batches** (candidate storage-block and insulation
materials). Section 12 has what's needed for that.

**Status:** written 2026-12-02 on the laptop. Last pushed commit: `0da5ea36` (branch `tank-system-model`).

**Read with:**
- `docs/model_guide_for_claude.md`: the older hand-written guide. Most of it still holds; this file is newer where they disagree.
- `docs/tinless_model_documentation.docx`: generated physics documentation.
- the code itself.

Treat everything marked as Nate's decision as settled unless he reopens it.

**Update 2026-12-03: new main approach, minimum capex at an RTE target.**
- **The approach:** instead of minimizing capex + priced energy losses, give a net RTE target and minimize lifetime capex, one run per target, then plot capex vs RTE per setup (cell cost / efficiency, cycle time, rating / duration). The full description is in `docs/model_guide_for_claude.md` §11.
- **How to run it:** batch cases like `dict(scenario='NOAK', P_rated_MW=25, rte_target=0.44)`, with optional `cycle_hr`, `charge_hr`, `duration_hr`, `overrides` and `tag`. Plot the results with the `[opt_rte_curve]` cell.
- **No electricity price:** none is used anywhere in the design. The heater leads come from a lead table with a loss-weight axis and the design variable `lead_w`.
- **The trim:** the optimum is trimmed to RTE within +0.1 point of the target at detailed settings (`thermal/rte_target.py`).
- **The old approach:** it is still the default mode; git tag `pre-rte-target` is the code before this change.
- **Sensitivity work:** the sensitivity study (section 12) is paused, at Nate's request.
- **Bounds:** the design-variable bounds changed in `[opt_inputs]`:
  - liner 0.15–0.40 m;
  - L 4–6 m;
  - flux 3–15 W/cm²;
  - L_bot 2–5 m;
  - shade thickness pinned at 3 in.

---

## 0. First things on the tower (read before running anything)

1. **Uncommitted work.** On 2026-12-02 the laptop had uncommitted changes:
   - square heater cavities;
   - the 2-D plan-view model `thermal/plan2d.py` and `tests/test_plan2d.py` (both untracked);
   - the report filename change;
   - notebook cell labels;
   - the model guide;
   - plus `batch.py`, `cycle.py`, `layout.py`, `optimize.py`, `report.py`, `tank.py`, `docs_secD/E.py`, `tests/test_layout.py` and `tests/test_tank.py`.

   If `thermal/plan2d.py` is missing after `git pull`, those changes weren't pushed yet. Ask Nate to commit and push from the laptop. Don't recreate them.
2. **`opt_runs/` is not in git.** The tower has no:
   - earlier run folders, so no `SEED_RUNS` seeding, `RELOAD_RUN` or results to compare against;
   - lead-table cache (`opt_runs/_lead_tables/`). The first case rebuilds it, about 12 min.

   Copy specific run folders by hand if Nate wants them.
3. **Environment:**
   - Python 3.12 (developed on 3.12.7, Anaconda 2024.10). Install with `python -m pip install -r requirements.txt`.
   - The file has minimal pins: numpy 1.26.4, scipy 1.13.1, matplotlib 3.9.2, pillow 10.4.0, PyYAML 6.0.1, python-docx 1.2.0, pymupdf 1.28.2, CoolProp 6.6.0, thermo 0.4.1, ipykernel 6.28.0, ipython 8.27.0, pytest 7.4.4.
   - It is saved as UTF-16 with a BOM. pip reads that fine; re-save as UTF-8 only if some tool complains.
   - `imageio-ffmpeg` (in requirements.txt) supplies ffmpeg: the 2-D animations are saved as MP4 (Nate's choice); without it they fall back to GIF with a warning.
4. **Check the install:** `python -m pytest -q tests`. 96 tests passed on the laptop. `test_viewfactors::test_cache_roundtrip` is a timing test and can fail at random; ignore it.
5. **Workers:** the notebook and batch use `workers=20`, sized for the laptop. On the tower, set `WORKERS` (`[opt_run]`) and `BATCH_SETTINGS['workers']` (`[opt_batch]`) to about the number of physical cores. Each worker is one design evaluation on one core.

---

## 1. Working with Nate (his standing preferences)

These were stored as memory on the laptop. Follow them here.

- **Name notebook cells the way he sees them.** VS Code doesn't show cell ids. Every named code cell in `tinless system optimizer.ipynb` starts with `# [id] Title`.
  - Say "the `[opt_cycle]` cell, 'Full cycle of the top design at detailed settings' (cell 13)", never a bare "opt_cycle".
  - New cells must start with `# [id] Title`.
  - `tinless system model.ipynb` cells aren't labeled; use their header text plus cell number.
- **Never edit the `.yaml` files directly.** They are written by notebook cells:
  - optimizer physics: the `yaml_content` string in `[opt_yaml]` (cell 2 of `tinless system optimizer.ipynb`), which writes `tinless_optim_input.yaml`;
  - single-design model: cell `a8c3d501` (cell 3 of `tinless system model.ipynb`, the one starting `yaml_content = """`), which writes `tinless_model_input.yaml`;
  - a change meant for both models goes in both cells;
  - code must tolerate keys missing from the slim optimizer YAML (use `.get` defaults).
- **Don't run analyses he can run himself.** Write the cell or script, check it with the smallest run that exercises the new code (one case, tiny settings), then tell him which cells to run. Run things yourself only to test your own edits: the test suite, a short check run, or rendering a report to check its layout. He objected when a full 8-case study was run twice right after the cell was written.
- **Preserve his parameter values.** Before rewriting a cell, read it and keep every value he changed. "If I make a change like that accept that I did it intentionally."
- **Scratch and sweep cells load their inputs from the YAML themselves.** No globals pulled from other cells; the only exception is the notebook's import cell.
- **Don't pause for confirmation mid-task;** he wants work to proceed. Use subagents only for genuinely multi-step exploration, never for a simple edit.
- **Git:**
  - commit and push only when he asks;
  - stage named files only;
  - never commit `opt_runs/`, generated `.docx` / `.pptx` files, or `docs/petcoke_*` unless asked.
- **Writing:**
  - he wants plain, direct summaries with numbers;
  - use element symbols (W, Cu, C), never "tu" / "co";
  - temperatures in the tank / optimizer layer are in °C; the transient model works in K.
- **Keep the docs current.** When a decision, bound, constraint or result changes, update `docs/model_guide_for_claude.md` (and this file, if useful).

---

## 2. What the system is

The product is a **thermophotovoltaic (TPV) thermal battery, the "Tinless" design**, from Fourth Power.

- **Storage:** a large carbon block in an insulated steel tank, under argon.
- **Charging:** resistive tubular graphite heaters sit in **square** cavities (since 2026-12-01). They heat the block to about 2200–2500 °C.
- **Discharging:** TPV "powersticks" are lowered into square cavities.
  - Each stick sits inside a 5 mm graphite **liner**, whose inner face is the emitter the cells see.
  - Around the liner are 8 rotating rigid-graphite-felt (RGF) **shade vanes**. They throttle the radiation so the cells see a constant target flux.
  - The stick is inserted only during discharge. During charge and hold it is retracted and a door closes the hole, so there is no deposition then.
- **Layout:** sticks and heaters share one continuous graphite matrix, in one of four lattice patterns (§9.6).
- **Weekly cycle (168 h):** 50 h charge, ~68 h hold, 50 h discharge.
- **Plant ratings:** Pilot 1 MWe, NOAK 25 MWe (FOAK not set yet). The energy target is P_rated × 50 h.
- **Analysis cells:** the model analyses one stick cell and one heater cell as 1-D radial × axial annular cells with an adiabatic outer radius. The tank model scales them to the plant, and `plan2d.py` checks the real 2-D lattice afterwards.

---

## 3. Repository map

| Path | Role |
|---|---|
| `tinless system optimizer.ipynb` | The system optimizer driver; the tower's main notebook (§4). |
| `tinless system model.ipynb` | Single-design work: one discharge, shade-open resize, full cycle, heater cell, tank, scratch studies. |
| `tinless_optim_input.yaml` | Slim physics inputs for the optimizer, generated by `[opt_yaml]`. Tracked in git. |
| `tinless_model_input.yaml` | Full template for the model notebook, generated by cell `a8c3d501`. UTF-8 with non-ASCII comments. |
| `thermal/build.py` | `load_config`, `build_tinless(cfg, overrides)` → model namespace `m` (stick cell); `build_heater(m, area_ratio)` (heater cell). |
| `thermal/tinless.py` | `TinlessSimulation`: `run_simulation` (discharge) and `run_heating_simulation` (charge). |
| `thermal/components.py` | `StorageModule` / `GraphiteBlock`: radial–axial conduction. Block temperature is `storage.block.temp_dist[i_ax, i_rad]`, where `[:, 0]` is the inner-wall node. Use `storage.block`, not `Block`, and `temp_dist`, not `temp_distribution`. |
| `thermal/axial.py` | Ring-resolved cavity radiation (block rings, liner, vanes, liner bottom). Supplies dQ/dT_wall for the implicit wall coupling. Vane view factors are cached in memory per design. |
| `thermal/viewfactors.py` | Sobol Monte Carlo view factors, vane ray trace, `axial_mesh`. |
| `thermal/properties.py` | Material properties (§12.1), TPV `panel_efficiency` / `cell_efficiency`, heater resistivity, `LINER_GRAY`. |
| `thermal/deposition.py` | Carbon / W vapour deposition on cells and bare areas. The ×3.5 convection factor is Nate's CFD correction; leave it alone. |
| `thermal/sizing.py` | `run_discharge`, `shade_open_point`, `shade_open_resize` (block sizing), warm start. |
| `thermal/tank.py` | Plant around the per-stick results: hot-zone layout, tank, Thermax insulation, columns, floor cooling, foundation, losses, capex. Closed-form, milliseconds, **°C**. |
| `thermal/layout.py` | Lattice patterns, feasible stick counts (`layout_tier_a.json`), `spacing`, `webs` (thinnest wall, rotation search), `square_side`. |
| `thermal/heater.py` | Tube heater element sizing from power and voltage. The tube is the only type now. |
| `thermal/heater_leads.py` | Heater current-lead model and optimizer, lead table for the system optimizer, voltage study (`voltage_case`). |
| `thermal/lead_compare.py` | 8-case lead comparison report. |
| `thermal/cycle.py` | `run_cycle`: one full charge–hold–discharge cycle with a closed energy ledger; `plot_layout`, `plot_timeseries`, `plot_losses`. |
| `thermal/plan2d.py` | 2-D plan-view transient conduction check of the optimum, plus animation (§9.8). New on 2026-12-01. |
| `thermal/optimize.py` | `OPT_DEFAULTS`, `DESIGN_VARS`, `build_opt`, `apply_scenario`, `design_cfg`, `evaluate_design`, `run_de`, `DETAILED`, `summary`, `pareto`, `load_log`, `layout_bests`. |
| `thermal/cost_scenarios.py` | Pilot / FOAK / NOAK override layer (`SCENARIOS`, `NOTES`). |
| `thermal/batch.py` | Detached batch runner for the whole pipeline (§10). |
| `thermal/report.py` | Word run report (`write_report`, `report_filename`, `FigureStore`). |
| `thermal/docs*.py` | Generator for `docs/tinless_model_documentation.docx` (cell `[opt_docs]`). |
| `tests/` | pytest suite (96 tests). `test_regression.py` compares against `baseline_local_radiation.npz`; regenerate with `tests/make_baseline.py` only when physics changes on purpose. |
| `docs/cost_scenarios_pilot_foak_noak.md` | Source of the scenario costs (company cost-model spreadsheet v6). |
| `docs/petcoke_k_fit_table.md`, `docs/petcoke_k_table.csv` | Petcoke effective conductivity, digitized from a model plot (1 mm coke, virgin and aged curves). Probably an input for the storage-material study. Not committed. |
| `opt_runs/<YYYYMMDD_HHMMSS>_p<price>_<scenario>_<MW>MW[_layout]/` | One folder per optimizer run (§10.3). Not in git. |
| `patch_*.py`, `insert_*.py`, older notebooks, `studies/` | Historical one-off scripts and earlier studies; not part of the current model. |

---

## 4. The optimizer notebook, cell by cell

Run cells in order from the top. The `[id]` label is the first line of each cell.

| # | Label | What it does |
|---|---|---|
| 2 | `[opt_yaml]` | Writes `tinless_optim_input.yaml` from `yaml_content`; sets `OPT_YAML`. **The place to change optimizer physics.** |
| 3 | `[opt_setup]` | Imports, reloads `thermal.*`, loads `base_cfg = load_config(OPT_YAML)`, creates `FIGS`. |
| 4 | `[opt_inputs]` | `DESIGN_VARS` (bounds) and `OPT_INPUTS` (economics, costs, tank_costs, geometry limits, sizing, layout, fidelity); `opt = O.build_opt(OPT_INPUTS)`. Prints the values the scenario changes. |
| 5 | `[opt_leads]` | Lead inputs (`LEAD_INPUTS`, `LEAD_TABLE`, `USE_LEAD_TABLE`, `REBUILD_LEAD_TABLE`); builds or loads the lead table. |
| 6 | `[opt_batch]` | Batch runner: `RUN_BATCH`, `DETACH`, `BATCH_CASES`, `BATCH_SETTINGS` (§10). |
| 7 | `[opt_matched]` | Matched case (added 2026-12-02): a Pilot-scale plant built from the NOAK optimum, with Pilot costs and performance; only the insulation is optimized. Its report compares it with the best Pilot plant. Runs as a batch case. See `thermal/matched.py` and `docs/model_guide_for_claude.md` §6. |
| 8 | `[opt_run]` | Single differential-evolution run, or `RELOAD_RUN = 'opt_runs/<folder>'` to load a finished run. With RELOAD_RUN set, RUN_DE is turned off and the run's own `inputs.json` and `lead_table.json` are used. |
| 9 | `[opt_results]` | Best designs (`best`), capex–efficiency front. |
| 10 | `[opt_scatter]` | Each variable vs objective. |
| 11 | `[opt_flux]` | Cell-flux band of a design. |
| 12 | `[opt_verify]` | Top designs at `O.DETAILED` fidelity. |
| 13 | `[opt_cycle]` | Full cycle of `best[CYCLE_RANK]` at DETAILED, 10–20 min. Then, if switched on, the 2-D plan view and its animation. Switches: `RUN_2D_THERMAL_DISTRIBUTION`, `MAKE_2D_ANIMATION`, `PLAN2D_RELATIVE`. |
| 14 | `[opt_lead_detail]` | Full lead optimization of the optimum plus a check against the table. |
| 16 | `[opt_report]` | Word report `report_<SCENARIO>_<MW>MW_p<price>_<YYYYMMDD>.docx` in the run folder. |
| 18 | `[opt_docs]` | Regenerates the model documentation .docx. |
| 21+ | `[lead_inputs]`, `[lead_run]`, `[lead_plots]`, `[lead_compare]`, `[lead_table]`, `[heater_voltage]` | Standalone heater-lead optimizer and studies. `[heater_voltage]` re-evaluates the optimum at other voltages; it's the model for a one-at-a-time sensitivity study. |

Notes:
- The numbers in the table count from 1, with the title markdown cell as 1. Unlabeled empty cells sit between some of them.
- `[opt_setup]` reloads the core modules; `[opt_cycle]` and `[opt_report]` reload their own. Changes to other modules need `[opt_setup]` rerun or a kernel restart.
- `[opt_setup]` recreates `FIGS`, so rerun the plot cells before `[opt_report]`.
- A report `.docx` open in Word is locked; the report then saves with `_HHMMSS` appended.

---

## 5. Inputs: where every number comes from

### 5.1 Precedence
`OPT_DEFAULTS` (optimize.py) < `OPT_INPUTS` (`[opt_inputs]`) < the cost scenario (`cost_scenarios.py`).
- `opt['_sources']` records the origin of each key.
- Physics comes from the YAML.
- `design_cfg(base_cfg, d, opt)` builds each design's config: it copies the YAML, applies the scenario's heater voltage and tank cost rates (`case_cfg`, `apply_tank_costs`), the design variables and the fidelity.

### 5.2 The slim optimizer YAML (`[opt_yaml]` → `tinless_optim_input.yaml`)
It holds only the fixed physics the optimizer reads:
- timesteps (`dt_short` 600 s, `dt_medium` 900 s, `dt_long` 1800 s, `dt_short_duration` 3600 s, `sub_steps` 5), each multiplied by the fidelity's `dt_scale`;
- switches: liner on, graphite; vane shade; axial radiation;
- cell emissivity table: active 0.90 below the 1.24 µm bandgap and 0.015 above; bare and inactive 0.02;
- powerstick: coolant 323 K, `f_bare` 0.05, `f_active` 0.9, liner 5 mm;
- shade: RGF emissivity 0.9, corner gap 3.175 mm, vane clearance 5 mm;
- liner bottom: 50 mm RGF pad;
- heater:
  - wall/OD 0.1, 1 leg, density 1850 kg/m³, emissivity 0.85;
  - max surface 2873 K (2600 °C), cap 53.9 kW per m of block height;
  - `voltage` 60 V, used only without a scenario;
  - `area_ratio` 2.81, a fallback only;
- `tank`: ambient, foundation, Thermax ρ 640, columns, floor, shell, cost quantities. Every $ rate comes from `tank_costs`.

It holds **no design**. So `design_from_cfg` returns None: no x0, no baseline, and the lead studies use `LEAD_DESIGN = best[0]`. It was checked identical to the full YAML on the Pilot $250 optimum.

### 5.3 What the optimizer and scenarios override (don't vary these in the YAML)

| YAML input | Set by |
|---|---|
| `storage.L`, `block_height`, `avg_flux`, `T_min` / `block_temp_range` | design variables plus shade-open sizing |
| `powerstick.liner_side_len`, `side_len` | design variables |
| `shade.thickness` | design variable |
| `tank.t_side`, `t_top`, `L_bot`, layout | design variables / `layout.pattern` |
| `storage.duration_hr`, `tank.P_rated` | `OPT_INPUTS`, batch `rated_MW` |
| cell efficiency | `cells.efficiency` (scenario: NOAK flat 0.55, Pilot/FOAK None = fit) |
| `heater.voltage` | scenario (60 / 80 / 100 V); `heater.voltage_override` wins (voltage study) |
| `heater.max_power`, cavity | heater search, per design |
| `tank.costs` rates, `tank.economics` | `tank_costs`, scenario, `elec_price`, `eta_in` |
| mesh / timestep (`num_ax_segments`, `num_rad_segments`, dt scale, vane rays, Newton tolerance) | `fidelity` |

### 5.4 `OPT_INPUTS` as last set by Nate (NOAK 25 MW at $250)
- **Rating and timing:** `P_rated` 25e6 W, `duration_hr` 50, `charge_hr` 50.
- **Economics:**
  - η_in = η_out = 0.98;
  - 8760/168 cycles/yr, 30 yr life;
  - soft costs 0.30;
  - **`elec_price` 250 $/MWh**;
  - **`cost_scenario` 'NOAK'**.
- **`costs`:** `cell_per_cm2` 2.0, `stick_per_m` 100, `stick_fixed` 5000, `iso_graphite_per_kg` 10, `heater_fixed` 0, `charge_electrics_per_kW` 75, `inverter_per_kW` 100, `heat_rejection_per_kWth` 250, `bare_clean_per_stick` 10000, `interconnect_per_kW` 150, liner $55/m² walls + $1000/m² CFC floor × 2, shade RGF $15k/m³, axle $300/m, linkage drive. The scenario replaces many of these.
- **`tank_costs`:**
  - storage graphite $1/kg;
  - steel $7500/t, deck $6000/t, structural $5/kg;
  - Thermax $2.5/kg, oxide $2/kg;
  - gas-tight $300k fixed, $1500 per penetration, tie grid $1500 per column;
  - floor $935/m², slab $470/m², cellular glass $165/m², mat $1300/m³;
  - fans $10k per m³/s.
- **`parasitics`:** heat rejection 0.03 kWe per kWth.
- **`deposition`:** d_dead 10 nm, emis_end 0.8, cell replacement at D 0.1, bare cleaning at D 0.01.
- **`geometry`:**
  - gaps: `ps_liner_gap` 0.02 m; `heater_min_gap` None (= max(`heater_gap_mech` 25 mm, V / `heater_arc_V_per_in`); arc 1000 V/in since 2026-12-22, was 7.5: 100 V → 339 mm);
  - heights: `H_max` 14 m, `min_lower_zone` 0.25 m;
  - temperatures: `T_cap_C` 2500, `T_min_floor_C` 1400;
  - `min_wall` 0.30 m; swing 200–1000 °C.
- **`sizing`:** tol_T 3 K, tol_t 0.01, max_iter 6, swing_guess 500.
- **`limits`:** D_tank ≤ 80 m, H_tank ≤ 30 m.
- **`layout.pattern`:** 'all'.
- **`fidelity`** (screening): dz 1.0 m, nrad 5, dt_scale 2, vane_rays 2^11, heater_ar_tol 0.03, newton_tol 1e-7.
- **`O.DETAILED`:** dz 1/3 m, nrad 5, dt_scale 1, 2^14 rays, heater_ar_tol 0.01, newton_tol 1e-9.

### 5.5 Cost scenarios (`thermal/cost_scenarios.py`)
- **Source:** the company cost model spreadsheet v6. Pilot = its 2027 column, FOAK = 2028 Phase 1, NOAK = 2034 Phase 3. Only unit costs and efficiencies are taken from it.
- **What each scenario sets:**
  - `economics` η_in / η_out and soft costs: Pilot 0.95 / 0.95 / 0.55, FOAK 0.98 / 0.98 / 0.375, NOAK 0.98 / 0.98 / 0.25;
  - `costs`: cells, stick, interconnect, heat rejection, iso graphite, heater_fixed (Pilot $7,500, FOAK $6,000, NOAK $4,500); charge electrics and inverter are 0, folded into the interconnect;
  - `parasitics`;
  - `cells.efficiency`;
  - `heater.voltage`;
  - some `tank_costs` (storage graphite Pilot $1.50/kg, FOAK $0.75/kg, NOAK $0.50/kg — FOAK/NOAK price the block as baked carbon; steel).
- **Known inconsistency (open, Nate's call):** FOAK/NOAK price the block as baked carbon, but the model still uses graphite-like block properties. This ties directly into the material study (§12).

---

## 6. How one design is evaluated (`optimize.evaluate_design`)

Each evaluation takes about 19–29 s on one core at screening fidelity, with all four layout patterns.

1. **Design to config:** `design_cfg`.
2. **Shade-open sizing** (`sizing.shade_open_resize`):
   - T_max is a design variable;
   - T_min is the volume-weighted block average at which the shades reach fully open;
   - the block volume is scaled so that happens exactly at the end of the 50 h discharge;
   - it iterates, about 3–4 discharges;
   - an infeasible flux raises `FluxUnreachable`;
   - it warm-starts from the nearest sized design (`warm_*.jsonl` in the run folder).
3. **Plant counts first** (`plant_counts`): N_ps = the smallest feasible layout count ≥ ceil(P_rated / P_stick_AC), with P_stick the discharge-average AC power. N_h follows from the pattern, since every stick is fully surrounded by heaters. The heater cell holds N_ps / N_h of a stick cell's graphite.
4. **Heater search** (`heater_search`): finds the smallest heater power that charges in `charge_hr`, with the cavity at its minimum size.
   - The element is a graphite tube sized for each power so that R = V² / P. The diameter follows from ρ_e (the highest Mersen resistivity over the temperature range; extrapolated above 2002 °C), the wall ratio and H.
   - The minimum cavity is a **square of side 2 × (r_element + arc gap)**. The 1-D heater cell uses the perimeter-equivalent radius r = 2S/π, so the minimum area ratio is ar_min = 4(r_h + gap)/(π r_h).
   - The cavity grows only if the power cap (53.9 kW/m × H) isn't enough.
   - Heater power is kept as low as possible because the peak charging AC sets the grid interconnect.
5. **Wall check:** the thinnest graphite wall between neighboring square cavities must be ≥ 0.30 m (`tank.cavity_webs` → `layout.webs`, at the best rotation).
6. **Tank and plant** (`tank.tank_system`), from the stick and heater results: tank, insulation, columns, floor cooling, foundation, losses and capex. Roof and floor insulation losses are applied as a sink on the top and bottom block rings inside the transient runs (`tank.block_axial_losses: true`); side losses are accounted after the run.
7. **Lifetime-average wear:** a second discharge at twice the lifetime-mean degradation. Performance is the mean of the clean and worn runs, which is exact for performance linear in wear.
8. **Heater leads:** interpolated from the lead table: capex, Joule heat, storage drain and fans.
9. **Objective:**
   - **lifetime cost = lifetime capex (with replacements and soft costs) + elec_price × (AC in − net AC out) × cycles × life**;
   - net RTE = (AC out − floor fans − heat-rejection fans/pumps) / AC in, including hold losses and leads;
   - capex is also reported separately.

Records are one JSON line per design in `evals_<pid>.jsonl`. Each record includes `design`, `feasible`, `lifetime_cost`, `capex_total`, `RTE`, `N_ps`, `N_h`, `layout`, `T_min_C`, `by_layout` and `eta_cell`.

---

## 7. Design variables and constraints

| Variable | Range | Meaning |
|---|---|---|
| `liner_side` | 0.20–0.60 m | liner side |
| `ps_frac` | 0–1 | stick side = 0.10 + frac × (room in liner − 0.10) |
| `L` | 3–6 m | stick length (Nate set the 6 m max on 2026-11-24) |
| `H_frac` | 0–1 | block height H = L + 0.25 + frac × (H_max − L − 0.25) |
| `avg_flux` | 5–20 W/cm² | cell flux target, continuous |
| `shade_8th` | 2–48 (integer) | shade thickness in 1/8 in |
| `t_side`, `t_top` | 0.5–3 m | Thermax side and top |
| `L_bot` | 2–4 m | bottom stack: columns + Thermax |
| `T_max_C` | 1800–2500 °C | block T_max (capped at T_cap) |

**Constraints:**
- T_min ≥ 1400 °C; swing 200–1000 °C;
- tank D ≤ 80 m, H ≤ 30 m;
- floor maximum and column-foot hot spot ≤ 120 °C (`T_limit_design`);
- foundation pressure ≤ 225 kPa;
- energy target met within the 1% sizing tolerance;
- the cycle fits in 168 h;
- graphite wall ≥ 0.30 m.

**Differential evolution:**
- scipy with Sobol initialization and deferred updating;
- popsize 10, i.e. 100 designs per generation;
- `maxiter` 40, with a stall stop: after 20 generations, stop once the best has improved less than 0.25 % over 12 generations;
- 30 % of the first population can be seeded from earlier runs (`SEED_RUNS`, or `seed_previous` in the batch).

---

## 8. Settled decisions (with dates)

**Objective and economics**
- Lifetime cost as in §6. One electricity price prices the energy lost, the same for charge and discharge. Don't reintroduce buy/sell prices or revenue. Runs have used $75, $87, $150 and $250/MWh, and the folder suffix records which.
- P_stick is the discharge-**average** power, not the setpoint.
- Wear:
  - D = deposit / 10 nm, linear;
  - cells are replaced at D 0.1; bare areas cleaned at 0.01;
  - inactive and bare emissivity rise linearly to 0.8 at D = 1;
  - no deposition while the stick is retracted.
- Performance is averaged over every cycle of the life (clean + 2 × mean-wear runs).
- Life 30 yr, 52.1 cycles/yr, inverters 98 % each way (without a scenario), soft costs on all capex including replacements.

**Sizing**
- T_max is the variable; T_min and the swing are sizing outputs.
- The discharge cutoff and T_avg are volume-weighted.
- Each charge buys back the heat released plus losses; the block is not reset.
- 50 h charge (may be optimized later).

**Mesh and accuracy**
- `num_ax_segments` = total block rings over the block height.
- The accuracy target is **2 %**: speed first.
- Energy-conservation checks (0.5 %) are bug checks and stay tight.
- Mesh studies must include `num_rad_segments`.

**Shade**
- Rotating vanes. Only flux feasibility matters, not the vane angle.
- The closed and open limits are ray-traced once per geometry; the setpoint is held between them.
- With shades on, the stick cavity is the minimum that fits the vanes; YAML `powerstick.area_ratio` is ignored.
- Straight-through (porous-sheet) transmission.

**Cells**
- NOAK uses a flat 55 % (`cells.efficiency`). Pilot and FOAK use the quadratic fit in emitter temperature with a flux derate (`properties.panel_efficiency`, bandgap 1.24 µm).
- Wear applies in both cases.
- NOAK and Pilot results therefore differ in the cell model, not only in costs.

**Liner**
- Graphite, 5 mm.
- Grafoil is set aside but available (ε 0.5, k 4 W/mK).
- The liner is costed as grafoil walls + a CFC floor either way.

**Heater (2026-11-24 / 12-01)**
- Tube element only; the rod heater was removed.
- Voltage: design variable `heater_V` 60-1000 V since 2026-12-22 (before: per scenario, Pilot 60, FOAK 80, NOAK 100 V, now only the fallback).
- Minimum gap = max(25 mm mechanical, V / 1000 V/in) since 2026-12-22 (was V / 7.5 V/in); optional design variable `heater_gap` widens it.
- Element wall = min(0.1 × OD, 5 mm): 5 mm wall above 50 mm OD (2026-12-22).
- Heater cost = `heater_fixed` + element graphite mass × iso $/kg.
- **Square heater cavities aligned with the stick cavities** (2026-12-01, "whole model", knowingly shifting optimizer results):
  - both turn 0° or 45° (only those two are considered), whichever has the thicker thinnest wall: 0° on the checkerboard;
  - the spacing counts the true areas, k d² = π(r_out² − r_in²) + S_stick² + ρ S_heater²;
  - lattice graphite now equals the 1-D stored graphite (before, about 10–11 % extra was costed but never stored).

**Heater leads (2026-11-30)**
- Graphite / W / **passive Cu**; only the terminal clamp at the top face is water-cooled.
- The graphite–W joint is a WC bond, contact resistance ≈ 0.
- The W–Cu joint is an actuated louver plug-in: 20 µΩ·cm² over π D × 1.5 D, ≤ 150 °C. It is opened when the heater is idle (`idle_break_after='tungsten'`).
- W diameter ≥ 25 mm.
- Water-cooled Cu is costed at $5k per heater, as a comparison case only.
- Open issue: the withdrawn W pin reaches about 1390 °C and plugs back into the 150 °C louver; the transient isn't modeled.

**Tank and plant**
- Column creep basis: σ_ref 2.81 MPa at 2400 °C (1 % in 30 yr), n 3.8, Q 50 kcal/mol. Area per column = min(half a storage brick, `columns.block_length` × `block_width` / 2; the w_max 0.513 m creep capacity area) (2026-12-23). Sections are load-sized, rectangular 230 mm thick where at least 230 mm wide, round below; the neck is sized by Euler buckling over L_bot (`buckling_sf` 3, E 10 GPa, placeholders) instead of the old 0.135 m minimum width.
- f_3D = 0.85 for the total column heat (confirmed). The floor hot spot = f_foot 1.21 × the 1-D column heat over a 0.36 m² bearing plate, under the column at the **air-outlet end**.
- Rectangular floor with single-pass air at 10 m/s.
- Floor limit 120 °C (below Annex M's 200 °C, to leave fan-failure headroom).
- Foundation pressure includes the graphite, hung equipment (1500 kg per pair), mat, HT slab, cellular glass, floor plate and fins.
- Storage graphite $1/kg pass-through (overridden by the scenario); argon cost ignored.

**Removed features (2026-12-01):**
- shade W foil;
- `shade.num_conduction_layers`;
- the tinless block outer-wall loss (`block_heat_loss`, `T_sur`, `th_ins`);
- the rod heater.

Kept for now: liner W foil, porous shade, local radiation, Monte Carlo view factors, TaC/ZrC liners.

**Deposition:** the ×3.5 convection factor stays.

---

## 9. Physics, briefly (enough to work on the code)

### 9.1 Stick cell (discharge)
- **Block:** an annulus from r_in, the perimeter-equivalent radius of the square stick cavity (S = π r / 2), to r_out (adiabatic), over the block height H.
- **Conduction:** radial × axial conduction in `GraphiteBlock`.
- **Cavity radiation** (`axial.py`): ring-to-ring enclosure of the block rings, liner outer and inner faces, vanes, liner-bottom plate and RGF pad, plus spectral cell absorption. Two-anchor vane solve.
- **Wall coupling:** radiation is solved at the wall **surface** temperature, joined to the first node by a half-cell resistance. The discharge uses a linearized implicit update; the charge uses a per-ring Newton solve.
- **Shades:** throttle to hold `avg_flux` on the active cells until fully open. Shade-open sizing makes that happen at 50 h.

### 9.2 Heater cell (charge)
- Same graphite volume share, height and mesh as the stick cell, around the heater cavity's perimeter-equivalent radius, adiabatic outside.
- The element radiates to the cavity, ε 0.85, up to `max_temperature`.

### 9.3 Full cycle (`cycle.run_cycle`)
- Charge → hold → discharge, 168 h.
- Sized as the optimizer does (`resize_block=True`, `size_heater_cavity=True`).
- Closed energy ledger, including the leads.
- Used by `[opt_cycle]` and the batch at DETAILED fidelity.

### 9.4 Tank (`tank.py`)
Closed-form plant built from the per-stick results:
- hot-zone diameter from the lattice;
- Thermax side/top/bottom with the exact k(T) integral;
- columns (creep-sized pitch, graphite → oxide joint at 1200 °C);
- finned floor with air cooling;
- shell losses;
- foundation;
- every capex line.

### 9.5 Leads (`heater_leads.py`)
- 1-D steady lead through the top Thermax, up to 3 zones, against the exact Thermax k(T) profile.
- Lifetime cost per lead uses the optimizer's cost weights.
- The optimizer reads a lead table: t_top × block T_max × 2 currents, cached by an input hash in `opt_runs/_lead_tables`.
- Lifetime $/kA is flat within 3.5 % over 3–12 kA, so lead cost scales with I = P_heater / V.

### 9.6 Layouts (`layout.py`)

| Pattern | Heaters around each stick | Bulk heaters per stick |
|---|---|---|
| checkerboard | 4 | 1 |
| hex6 | 6 | 2 |
| honeycomb | 3 (3 sticks around each heater) | 1 |
| hex3 | 3 (6 sticks around each heater) | 1/2 |

- Every stick is fully surrounded by heaters, so N_h ≠ N_ps.
- Below 20 sticks, only "Tier A" symmetric counts are allowed, e.g. checkerboard 1, 4, 5, 9, 12, 13, 16; from 20 up, any count in a round cluster.
- `layout.pattern='all'` scores each design with every pattern and keeps the best; `O.layout_bests(rows)` gives the best design per pattern.
- On small plants, about a 1.5 % change in stick power can jump a whole layout step, so always check the top designs at DETAILED.

### 9.7 Orientation (2026-12-01)
- A colleague asked whether 45° would be better.
- With square heater cavities on the checkerboard, 0° (aligned, faces facing) beats 45° on every count. Thinnest wall: 710 vs 306 mm. Spread at end of charge: 130 vs 149 K. Spread through discharge: 88 vs 92 K. Peak graphite: 2329 vs 2345 °C.
- The old "45°" choice came from round heaters and denser spacing; it no longer holds.

### 9.8 2-D plan-view model (`plan2d.py`, new on 2026-12-01)
**What it models**
- One periodic lattice cell, depth-averaged, transient.
- Backward Euler with splu, factorized once per phase.
- Driven one way by the 1-D stick and heater heat histories.
- Cavity radiation per cavity is a rank-1 well-mixed exchange.
- Each wall face gets an exact 2-D view factor to the shade octagon or to the heater element, F = (sin φ₂ − sin φ₁)/2. The wall-average view is about 0.49 to the octagon and 0.09 to the element.
- The draw is view × (T_body⁴ − T_wall⁴). T_body is the **implied** body temperature that carries exactly the 1-D heat to the current 2-D walls.
- `match_1d_swing` scales the flows so the 2-D mean follows the 1-D swing.

**How it runs**
- 3 cycles: discharge, then (charge → hold → discharge) × 3.
- The layout orientation and 45° are run side by side.

**Cost**
- About 6–12 s per orientation at 40 mm cells; frames add a bit.
- 20 mm cells take about 40 s and change the spreads by < 3 %.

**API**
- `run_plan2d(cy, frame_dt_h=0.1)`, `summary`, `plot_maps`, `plot_series`.
- `animate(out, path, relative=False)`:
  - writes an MP4 (ffmpeg from imageio-ffmpeg; GIF with a warning if it is missing); frames hourly during the hold;
  - fixed color scale, one frame per 0.1 h of the final cycle, about 1688 frames, about 2.5 min to render;
  - the `relative=True` variant shows T minus the cell mean.

**Switches**
- notebook: `RUN_2D_THERMAL_DISTRIBUTION`, `MAKE_2D_ANIMATION`, `PLAN2D_RELATIVE` in `[opt_cycle]`;
- batch: `run_2D_thermal_distribution` (default True) and `plan2d_animation` (default False).

**Finding:** the local graphite at the heater wall runs above the block average. `T_cap` limits only the average, which is an open point for Nate.

---

## 10. Batch runner (`thermal/batch.py`, cell `[opt_batch]`)

### 10.1 What one case does
For each (scenario, price) case, on top of `OPT_INPUTS`:
1. builds the inputs (`O.build_opt`);
2. builds or loads the lead table;
3. runs DE (seeded from the batch's earlier cases of the same scenario plus `seed_runs`);
4. makes the results figures;
5. checks the top `n_verify` designs at DETAILED;
6. runs the full cycle of the optimum at DETAILED, then the 2-D model (+ animation if on);
7. designs the optimum's leads in full;
8. writes the report.

Every step after the DE is guarded: a failure is logged, and the case still writes a report with what it has.

### 10.2 Running it
- `DETACH = True` starts `python -m thermal.batch opt_runs/batch_<time>_inputs.json` as a separate process. It survives closing the notebook or VS Code and keeps the PC awake.
  - Progress goes to `opt_runs/batch_<time>.log` (+ `_console.txt`).
  - The cell shows a live status block every 30 s, ending with "BATCH DONE" and a summary table.
  - After a kernel restart, re-attach with `BATCH.watch(BATCH.latest_log())`.
  - Stop it with `BATCH.stop(BATCH_LOG)` or the printed `taskkill` command. Interrupting the kernel does **not** stop it.
- `BATCH_CASES` is a list of `(scenario, price)` tuples, e.g. `[(sc, p) for sc in ('NOAK',) for p in (250.0,)]`. Mind the trailing commas in one-element tuples.
- `BATCH_SETTINGS` (defaults in `SETTINGS_DEFAULTS`):
  - DE: `workers`, `popsize`, `maxiter`, `seed`, `stall_gens`, `stall_tol`, `min_gen`;
  - seeding: `seed_runs`, `seed_previous`;
  - `rated_MW={'Pilot': 1, 'NOAK': 25}` (unlisted scenario → `OPT_INPUTS['P_rated']`);
  - leads: `use_lead_table`, `rebuild_lead_table`;
  - checks: `n_verify` 3, `cycle_hr` 168, `detailed_fidelity`, `run_cycle`, `run_lead_detail`, `run_verify`;
  - 2-D: `run_2D_thermal_distribution`, `plan2d_animation`;
  - `yaml_path='tinless_optim_input.yaml'`.
- **Timing with 20 workers:**
  - lead table about 12 min (unless cached);
  - DE about 1.8 min per generation for one pattern, about 2.5 min for 'all';
  - 20–40 generations;
  - verify + cycle + leads + report about 40 min.
- **RTE-target cases (2026-12-03):**
  - Cases can be dicts with `rte_target` (minimum lifetime capex at that net RTE; no price).
  - Setup keys: `cycle_hr`, `charge_hr`, `duration_hr`, `overrides` (applied after the cost scenario) and `tag`.
  - After the verify step, step 5b trims the optimum into [target, target + 0.1 point] at detailed settings (`run_rte_trim`, `trim_n_line`) and saves it as `optimum.json`.
  - Cases of the same setup seed each other.
  - See `docs/model_guide_for_claude.md` §11.
- **Limitation for the material study:** a case can vary scenario × price (or RTE target) × rating, plus optimizer inputs through `overrides`. The physics (`base_cfg`) is the same for every case. See §12.3.

### 10.3 Run folder contents
`opt_runs/<YYYYMMDD_HHMMSS>_p<price>_<scenario>_<MW>MW[_all|_hex6...]/` holds:
- `evals_<pid>.jsonl` and `warm_*.jsonl`;
- `inputs.json` (the run's `opt` + YAML path + DE result);
- `lead_table.json`;
- `report_<SCENARIO>_<MW>MW_p<price>_<YYYYMMDD>.docx` (`report_filename`), `figures/`, `report_inputs.json`;
- if animated, `plan2d_<...>.gif|mp4` and `_relative`.

---

## 11. Results so far

**Caveats on every result below:**
- Every optimizer run so far used **round heater cavities and the old spacing**. The square-cavity change (2026-12-01) needs reruns.
- NOAK runs before 2026-12-01 ran at **1 MW by mistake**.
- NOAK and FOAK runs before 2026-12-01 used 60 V heaters.

### 11.1 NOAK 25 MW, $250/MWh: `20261201_120921_p250_noak_25MW_all` (5248 designs, 4214 feasible)

**Screening optimum:**

| Quantity | Value |
|---|---|
| Lifetime cost | **$675.2M** |
| Capex | **$111.2M** |
| Net RTE, life average | **44.6 %** |
| Plant | checkerboard, 177 sticks + 208 heaters |
| Stick length L | 5.92 m (the 6 m bound is close to active) |
| Block height H | 8.54 m |
| Flux target | 6.3 W/cm² |
| Block T_max / T_min | 2218 / 1672 °C |
| Tank diameter | 44.6 m |

**Re-run at DETAILED with square heater cavities, clean cells (laptop script):**

| Quantity | Value |
|---|---|
| RTE | 45.22 % (45.1 % with round cavities) |
| Plant | 178 sticks + 209 heaters |
| Heater cavity | 771 mm square |
| Element radius at 100 V | 47 mm |
| Stick–heater pitch | 1.687 m (was 1.724) |
| Thinnest wall | 0.71 m |
| Implied heater element maximum (2-D) | 2365 °C (1-D 2334 °C) |

**2-D results (square cavities):** see §9.7.

**Animations** are in that run folder (laptop only): `plan2d_NOAK_25MW_p250_20261201.gif` (10 MB) and `_relative.gif` (7 MB).

An earlier short run, `20261201_113908_p250_noak_25MW_all` (297 designs), was stopped.

### 11.2 Pilot 1 MW, all patterns, 2026-11-30 batch (round heaters)

| Run | Lifetime cost | Capex | RTE | Plant |
|---|---|---|---|---|
| `20261130_180040_p87_pilot_all` | $44.4M | $28.5M | 26.2 % | honeycomb 7 sticks + 12 heaters, L 5.11, T 1762–2431 °C |
| `20261130_204434_p150_pilot_all` | $55.5M | $28.7M | 27.2 % | honeycomb 7 + 12 |
| `20261130_221318_p250_pilot_all` | $72.8M | $29.1M | 27.2 % | honeycomb 7 + 12, L 5.71, T 1789–2489 °C |

Pilot RTE is low because of the cell-efficiency fit plus the small-plant losses.

The NOAK runs `*_p87_noak_all`, `*_p150_noak_all` and `*_p250_noak_all` (2026-11-30 / 12-01) are **1 MW** runs: 12 sticks, about 38 % RTE. They don't represent NOAK.

### 11.3 Other studies, for context
- **Voltage study** (p87 Pilot optimum): 60 / 120 / 180 V gave RTE 27.00 / 27.47 / 27.60 %. Lead losses scale about as 1/V; the element hits its 2600 °C limit above 60 V.
- **Lead comparison:** copper vs stainless and passive vs cooled are within about $2k per lead. Opening the joint when idle saves about $8k per lead. Energy is about 88 % of a lead's lifetime cost.
- **Screening vs DETAILED** (8 designs): capex + energy within 0.6 % mean / 1.4 % max; RTE within 0.1 points.
- **Earlier what-if:** a flat 55 % cell efficiency on the old p150 optimum gave 47.0 % clean / 45.8 % life-average RTE. RTE / cell efficiency stays at about 85 %.

---

## 12. Sensitivity studies and material batches (the tower's main job)

### 12.1 Material properties in use

| Component | Property | Value | Where |
|---|---|---|---|
| **Storage block** | density | **1450 kg/m³, constant** | `properties.storage_rho` (code) |
| | c_p | **2000 J/kg·K, constant** | `properties.storage_cp` (code). A T-dependent table, 1270 J/kg·K at 300 °C up to 2130 at 1995 °C, is in the function but unused, with the note "until better enthalpy handling implemented". |
| | k | **20 W/m·K, constant** | `properties.storage_tcx` (code). A table, 31.5 down to 23.1 W/m·K, is in the function but unused. |
| | emissivity | `gr_emis(T)` ≈ 0.679 + 6e-5·T, about 0.80 at 2000 K | `properties.gr_emis`, used by `axial.py` for the block and liner faces |
| **Liner** (graphite, 5 mm) | k | Mersen table: 115 W/m·K at 20 °C, 54 at 1000 °C, 39 at 2000 °C, 34 at 2400 °C | `gr_tcx` |
| | ε | `gr_emis`; grafoil option ε 0.5, k 4 | `LINER_GRAY` |
| **Tank insulation** (Thermax: side, roof, bottom stack) | k | 0.04916·exp(0.0011·T[°C]): 0.05 at 0 °C, 0.15 at 1000 °C, 0.44 at 2000 °C, 0.77 at 2500 °C | `thermax_tcx`, exact integral `thermax_tcx_integral` |
| | ρ | 640 kg/m³ | YAML `tank.thermax.rho` |
| | cost | $2.5/kg | `tank_costs.thermax_per_kg` |
| **RGF** (vanes, liner-bottom pad) | k in argon | 0.09 W/m·K to 400 °C, 0.176 at 800 °C, 0.35 at 1000 °C, 0.94 at 2000 °C, ~1.24 at 2500 °C | `ins_tcx` |
| | ε | 0.9 | YAML |
| **Columns** | graphite k | a separate copy of the Mersen table | `tank.k_graphite` |
| | oxide k | dense alumina 5.5 + 34.5 exp(-0.0033 (T[C] - 20)) (Munro 1997; `columns.oxide`, since 2026-12-22); high_al 2.8 + 1000/T[K] | `tank.k_oxide` |
| **Heater element** | resistivity | Mersen 2020 data, extrapolated above 2002 °C | `heater_graphite_resistivity` |

### 12.2 What has to change before material studies make sense
1. **Storage block properties are not inputs.** ρ, c_p and k are hard-coded constants.
   - ρ·c_p sets the block volume, so it is probably the most influential input not yet varied.
   - Where they are used:
     - `components.py` conduction (vectorized via `_vprop`) and the legacy loops;
     - `build.py:189` (energy density);
     - `optimize.py:531`;
     - `cycle.py:133`;
     - `tank.py:225-232` (storage energy) and **`tank.py:854`, which hard-codes 1450 in a fill fraction**;
     - `plan2d.py:355`, which evaluates them once at T_ref (constant in 2-D).
   - Any T-dependent replacement must be array-safe.
   - A T-dependent c_p needs care: the energy bookkeeping and `E_blk = ρ c_p V ΔT` assume a constant c_p. That is the "enthalpy handling" note. Change `E_blk` to ρ V ∫c_p dT and check the 0.5 % energy-conservation checks.
2. **Suggested structure** (proposed to Nate on 2026-12-01; he hasn't confirmed it, so ask before building):
   - one materials table, like `MATERIALS` in `heater_leads.py`;
   - each storage and insulation entry carries ρ, c_p(T), k(T), emissivity, maximum service temperature and $/kg;
   - the YAML or `OPT_INPUTS` selects `storage.material` and `tank.insulation_material`;
   - the default entries must reproduce today's numbers exactly; check with the regression test and a fixed design's `evaluate`.
3. **Candidate data:** `docs/petcoke_k_fit_table.md` / `petcoke_k_table.csv` give the petcoke effective conductivity (virgin and aged curves). Nate said he'll add more candidate insulation and storage materials; ask him for the properties.
4. **Scenario consistency:** FOAK/NOAK price the block as baked carbon. With a materials table, the scenario or case should choose the material that matches its price.

### 12.3 Two kinds of study
- **One-at-a-time sensitivity on a fixed optimum** (cheap; recommended first).
  - Re-evaluate the optimum design at DETAILED (or screening) with one input moved ± its uncertainty: `O.evaluate(design, cfg_mod, opt, fidelity=...)`, or `run_cycle` for the full ledger.
  - Show it as a tornado plot of lifetime cost, capex and RTE.
  - Note that `evaluate` re-sizes the block, heater and plant for the changed input (shade-open sizing, heater search, plant counts). The result is "same design variables, re-sized", which is what the optimizer would see.
  - Pattern to copy: `heater_leads.voltage_case` and the `[heater_voltage]` cell.
  - Candidate inputs: everything in §5.2 / §12.1, e.g.:
    - cell emissivities, `f_active`, `f_bare`;
    - RGF emissivity and k, the liner;
    - heater ε and max temperature;
    - f_3D, f_foot, column creep σ_ref;
    - floor v_air, T_limit;
    - Thermax k scale and ρ;
    - storage ρ, c_p, k;
    - deposition rate factor;
    - the cost rates.
  - Per Nate's rule, write the cell with its YAML loading self-contained, test it on one input with tiny settings, then hand it over.
- **Re-optimization per material combination** (a batch).
  - A full DE run per case (hours each).
  - Needs `batch.py` extended so a case can carry physics overrides. For example, a case becomes a dict: `{'scenario': 'NOAK', 'price': 250, 'yaml_overrides': {...}, 'opt_overrides': {...}, 'tag': 'petcoke_aged'}`.
    - `run_case` would apply the overrides to `base_cfg` / `opt_inputs`.
    - The run-folder name and report name would gain the tag.
    - Lead-table keys and seeding (prefix match on the case name) must include it too.
  - Keep the `(scenario, price)` tuple form working.

---

## 13. Known simplifications, open items, deferred work

**Simplifications:**
- All cells run in step: synchronous operation, no edge-cell effects.
- 1-D annular analysis cells; the 2-D check is one-way and depth-averaged.
- No losses through the hold-phase door or the roof penetrations; no penetration gas-tightness cost beyond `per_penetration`.
- Round floor treated as a rectangle with single-pass air.
- Several costs are placeholders: shade parts, hung mass, foundation layers, interconnect.
- Argon is ignored.
- The deposition factor is a fixed ×3.5.

**Deferred optimizer work (agreed, not done):**
1. Interpolate the discharge step that crosses T_min. Today it is dropped from the stick energy but counted in the time.
2. Fix the shade-opening lag: `shade_open_point` pairs f_shade[i] with the end-of-step T, about one step late.
3. Then re-test larger or uniform timesteps (×3 / ×4 were rejected on 2026-11-25).
4. Asynchronous DE (about 10 %).
5. Local polish of the best design: a pattern search with N held fixed, about 40–60 evaluations.

**Open for Nate:**
- Local peak graphite temperature at the heater wall vs `T_cap` (which caps the average only).
- The withdrawn-W-pin reconnection transient.
- The FOAK rating.
- Pilot flux bound above 20.
- An O&M model.
- Charge time or heater power as a variable.
- Floor flow-path layout.
- Door and penetration losses.
- The material change for baked-carbon storage (§12).

**Pre-existing documentation bug:** `thermal/docs_secC.py:599` has a broken reference, `dQ_dTw=self._pw(`. It was left alone.

---

## 14. Pitfalls

- With `RELOAD_RUN` empty, `[opt_run]` makes a fresh empty `LOG_DIR`. `best` is then empty, and an IndexError follows further down.
- With `RELOAD_RUN` set, the run's own `inputs.json` replaces this session's `opt`. The cell prints the differences.
- `[opt_cycle]` can't be rerun in a kernel where modules were edited without rerunning `[opt_setup]`; restart the kernel if in doubt.
- The lead table must match the inputs. `[opt_run]` rebuilds it if `HL.table_key(...)` differs.
- `print_outputs_bool` only controls printing; it doesn't affect speed.
- The report's full-cycle RTE (clean cells, DETAILED) is higher than the optimizer's life-average RTE (with wear). Don't compare them directly.
- Runs logged before these dates lack later fields or used older physics:
  - 2026-11-23: `eta_cell` fields;
  - 2026-11-24: leads in the cycle;
  - 2026-11-25: layouts and arc-gap heater spacing;
  - 2026-12-01: rating, voltage, square heaters.
- The model notebook still uses the full YAML (`tinless_model_input.yaml`). Removed keys (foil, conduction layers, block heat loss, rod heater) are gone from both YAMLs and the code.
- Windows: the batch uses `OpenProcess` / `GetExitCodeProcess` for its liveness check and keeps the PC awake while running.

---

## 15. History (commits on `tank-system-model`)

| Commit | Content |
|---|---|
| `e3c3a03a` | Initial upload |
| `6d167a05` | Axial tinless model, system-scale steel tank, heater cell model |
| `98564445` | System optimizer, shade-open block sizing, full-cycle loss ledger |
| `ccf0a6b3` | Heater spec as max power per meter; optimizer sizes heater power |
| `aa514849` | Weekly cycle, interconnect cost, cavity wall constraint |
| `cfb1f23c` | New variable bounds, H_max, module reloads |
| `ca392810` | Run report, model documentation, liner/shade costs, life-average wear |
| `37e0bc9e` | Wall surface coupling, floor/foundation fixes, L_bot variable, cell-efficiency report section |
| `1c4a0289` | Heater leads model and optimizer, cost scenarios, tube heater element |
| `d734970b` | Fix: load the lead table before the energy ledger uses it |
| `8a7e78bc` | Leads in the cycle, report and docs; voltage study; scenario cell efficiency; arc-clearance gap |
| `2593f787` | Hot-zone layouts, optimizer speed-ups, batch runs, voltage study |
| `852ca8ee` | Lead joint model, passive Cu, lead comparison report, stagnation stop |
| `5952745e` | Scenario plant rating and heater voltage, batch status, slim optimizer YAML, retired features |
| `0da5ea36` | `requirements.txt` |
| *(uncommitted on 2026-12-02)* | Report filename `report_<SCENARIO>_<MW>MW_p<price>_<date>`, 2-D plan-view model and animation, square heater cavities through the whole model, notebook cell labels, guide updates |

---

## 16. Glossary

| Term | Meaning |
|---|---|
| stick / powerstick | Square TPV cell assembly lowered into its cavity for discharge |
| liner | 5 mm graphite square tube around the stick; its inner face is the emitter |
| shade / vanes | 8 rotating RGF vanes that throttle radiation to hold the flux target; octagonal when closed |
| f_shade | Shade open fraction |
| avg_flux | Heat absorbed by the active cells per cm², held by the shades |
| shade-open sizing | Block sized so the shades reach fully open exactly at the end of the 50 h discharge |
| swing | T_max − T_min |
| D | Degradation = deposit / 10 nm |
| delivery / output | Absorbed / AC bought; net AC / DC. RTE = delivery × η_cell × output |
| L_bot | Bottom stack height (columns + Thermax) |
| f_3D, f_foot | Column heat factors: total heat; foot hot spot |
| screening / DETAILED | Optimizer fidelity levels (§5.4) |
| Tier A | Symmetric small-plant stick counts allowed below 20 sticks |
| RGF / CFC | Rigid graphite felt / carbon-fiber-reinforced carbon |
| Thermax | Tank insulation (side, top, bottom stack) |
| Pilot / FOAK / NOAK | Cost scenarios: 2027 pilot, 2028 first-of-a-kind, 2034 nth-of-a-kind |
