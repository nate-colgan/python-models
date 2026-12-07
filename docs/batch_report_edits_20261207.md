# Batch summary report edits (2026-12-07)

Edits made after the batch `opt_runs/batch_20261204_231939` (daily, weekly and monthly NOAK 25 MW cases) finished. They change how its summary report is built; the optimizer and the model are unchanged, so the runs themselves stand.

- **Code base:** `tank-system-model` at `11548ef6` (pulled from the other PC), plus the uncommitted edits below.
- **Files changed:** `thermal/batch_report.py`, `thermal/cells.py`, `tests/test_cells.py`, `docs/model_guide_for_claude.md`.
- **Report rewritten:** `opt_runs/batch_20261204_231939_summary.docx`.

## 1. Columns no longer shift in the side-by-side tables

**Problem:** in the optimal designs table, the maximum-RTE columns were shifted down one row from "Lifetime capex" onward.

**Cause:** `_side_by_side` placed each case's values by row position, using the first case's row labels. The maximum-RTE case has one extra row ("Highest RTE found"), so everything below it moved down a cell.

**Fix:** rows are now matched by label. The table holds every row any case has, in order, and shows "-" where a case lacks that row. The same function builds the capex breakdown table, so the fix covers it too.

This was first fixed on 2026-12-04, but the fix was stashed before the pull and never re-applied. It is now applied on top of `11548ef6`. `stash@{0}` still holds the unrelated `.vscode/settings.json` edit.

## 2. One table per operating mode

- "Optimal designs" and "Lifetime capex breakdown" now have one sub-section and table per setup (daily, weekly, monthly) instead of a single combined table.
- Rows removed from the designs table:
  - Initial capex
  - The Operation group (cycle, set charge / hold / discharge, charge / hold / discharge to cutoff)
  - The Search group (design variables at a bound, settings of these numbers), along with the footnote explaining the "at a bound" row
- `_at_bounds` is kept; `tests/test_rte_target.py` still uses it.

## 3. Plant section figures (Figures 2–4)

Each mode gets one figure, placed under its designs table, with three columns: the lowest-RTE design, the elbow design and the highest-RTE design.

- **Top row (plan):** tank shell, side insulation, hot-zone circle, graphite outline, stick cavities (blue) and heater cavities (red). A dashed line marks where the elevation is cut.
- **Bottom row (elevation):** through the row of cavities nearest the center. It shows the bottom stack, the block with the cavities that row cuts, the powersticks (length L) hanging from the block top, the top insulation and the headspace up to the tank height.
- **Scale:** all panels in a figure share one scale, so tank sizes compare directly.
- **Labels:** each panel lists the tank size, side and top insulation, block height, powerstick length and bottom stack.

**How the elbow is picked** (`_section_picks`):
1. Cases with the same optimum (same RTE and capex) count once.
2. Both axes of the mode's capex vs RTE curve are scaled so the line from the lowest-RTE point to the highest-RTE point runs corner to corner.
3. The elbow is the intermediate design that sits farthest below that line.

Only RTE-target and maximum-RTE cases are used when the mode has any.

**Geometry source** (`_plant_geometry`): drawn only from numbers saved in each optimum (pattern, N_ps, pitch, r_in, heater cavity side, D_hot, D_tank, H_tank and the design variables). `layout.plan` rebuilds the cluster. For all 17 run folders of this batch, the rebuilt stick and heater counts and hot-zone diameters match the stored values exactly. An optimum missing any of these numbers is left out of the figure instead of breaking the report.

**Designs drawn for this batch:**

| Mode | Lowest RTE | Elbow | Highest RTE |
|---|---|---|---|
| Daily | RTE 0–44% cases, one design (45.60%) | RTE 46% (46.28%) | RTE max (47.18%) |
| Weekly | RTE 40% (40.30%) | RTE 44% (44.03%) | RTE max (45.73%) |
| Monthly | RTE 0% (24.00%) | RTE 35% (35.02%) | RTE max (39.03%) |

In the weekly mode, the RTE 0% case only has a screening-settings result (40.87%), which is above the RTE 40% case's 40.30%. So RTE 40% is drawn as the lowest.

## 4. New row: liner inner temperature at the target flux

- **The row:** "Liner inner T at the target flux [C]", in the Plant group below "Cell flux target".
- **New function:** `cells.liner_T_at_flux(cfg)` finds the liner inner-face temperature at which the design's clean cells absorb the target flux (`storage.avg_flux`). It uses the stick emissivity table the model uses:
  - **3J_opt / 2J_opt cells:** the case's own table. When the design temperature is left free (`cell_design_T` null), the result equals the design emitter temperature.
  - **Pinned 3J_opt / 2J_opt cells:** the table for the pinned design temperature.
  - **Fit or flat-efficiency cells (Pilot):** the YAML table.
- **Report helper** (`batch_report._liner_T_C`): rebuilds the design's config with `optimize.design_cfg` from the run's own config copy in `report_inputs.json` (`base_yaml`). If that file is missing, it falls back to the YAML that `inputs.json` names. Later edits to `tinless_optim_input.yaml` therefore don't change these values. A case where it can't be worked out shows "-".
- **Speed:** about 1 s for the 17 cases.

**Values (°C):**

| Mode | Values by case |
|---|---|
| Daily | 1532 (RTE 0–44%), 1537 (46%), 1539 (max) |
| Weekly | 1572 (0%), 1567 (40%), 1561 (42%), 1562 (44%), 1548 (max) |
| Monthly | 1606 (0%), 1580 (30%), 1577 (32%), 1582 (35%), 1485 (38%), 1440 (max) |

**Check:** the weekly and monthly RTE max values (1548 °C and 1440 °C) match the "Design emitter temperature" row in those runs' own reports.

## 5. Tests and docs

- **New test:** `tests/test_cells.py::test_liner_T_at_flux` checks that the result:
  - equals the design temperature for free 3J_opt cells
  - rises with the flux
  - differs from the pinned temperature for pinned cells
  - works for fit cells

  It passes.
- **Report test:** `tests/test_rte_target.py::test_batch_report_from_log` passes.
- **Model guide:** `docs/model_guide_for_claude.md` now describes the report's new contents.

## Open items

- **Not committed:** none of these edits is committed yet. Summaries report the code as `tank-system-model @ 11548ef6 (thermal/ has uncommitted changes)` until they are.
- **Pre-existing test failure:** `tests/test_rte_target.py::test_reuse_runs` fails at line 406, where the setup label comes out as "NOAK 25 MW" without the cycle and mode part. It fails the same way on the unmodified `11548ef6`, so it was there before these edits.
- **Older summaries:** reports written before these edits (for example `batch_20261204_130555_summary.docx`) keep the old layout until they are rewritten with `write_batch_report(<log>)`.
