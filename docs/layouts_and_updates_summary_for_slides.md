# Stick / heater layouts and model updates since 2026-11-25: summary for a slide deck

**Purpose of this file.** Source material for Claude (desktop app) to build slides on (1) the new
stick / heater layout work and (2) everything else changed in the tinless system model and optimizer
since the last summary, `docs/model_documentation_summary_for_slides.md` (2026-11-25). Read that file
for the base model; this one only covers what is new.

**Sources and dates.**
- Code: branch `tank-system-model`, commits 8a7e78bc and 2593f787 (2026-11-25), plus small fixes on
  2026-11-30 (batch runner, report wording). Layout code: `thermal/layout.py`; enumerated clusters:
  `thermal/layout_tier_a.json`.
- Results: batch runs of 2026-11-25 to 2026-11-30 in `opt_runs/` (Pilot cases complete; NOAK cases
  still running when this was written); fixed-design layout comparison and voltage study from
  2026-11-25 on the pilot $87/MWh optimum (run `opt_runs/20261125_001641_p87_pilot`).
- Decisions and context: `docs/model_guide_for_claude.md`.

**Notes for the deck builder.**
- Audience: engineers and technical leads who know the concept (graphite block, heaters,
  thermophotovoltaic powersticks behind rotating RGF shades) but not the model internals.
- Suggested length 10-14 slides; an outline is at the end (section 9).
- The layout pictures are best redrawn from the tables in section 2.3, or taken from
  `layout.plot_patterns()` (see section 2.6).
- Section 7.1 is a caveat that changes how the latest batch results should be read. Put it on the
  results slide, not in a footnote.

---

## 1. Key takeaways (for the summary slide)

1. **Layout is now a design choice, not a fixed checkerboard.** Four stick / heater patterns are
   modelled: checkerboard, hex6, honeycomb and hex3. They differ in how many heaters surround each
   stick (3, 4 or 6) and the bulk heaters-per-stick ratio (0.5, 1 or 2).
2. **Perimeter heaters are required.** Every powerstick must have its full ring of heater neighbours,
   so the plant has more heaters than the bulk ratio suggests: the outer ring is all heaters. The
   heater count N_h is now separate from the stick count N_ps.
3. **Small plants (under 20 sticks) can only use "feasible" stick counts.** These are the counts that
   form a compact, symmetric cluster (at least three mirror axes) with every stick fully surrounded.
   Example: a checkerboard can have 9 or 12 sticks, but not 10 or 11.
4. **For large plants (20+ sticks) any count works.** What matters there is the pattern's heater ratio
   and its perimeter overhead, which shrinks roughly as 1/sqrt(N).
5. **The layout changes the optimum.** On the pilot $87/MWh design, honeycomb (7 sticks + 12 heaters)
   came out about 23 % cheaper than checkerboard (9 + 16) for the same stick design. The checkerboard
   had to round up to 9 sticks because 7 isn't a feasible checkerboard count.
6. **The optimizer can test all four patterns on every design** (`layout: 'all'`) at little extra cost:
   about 21-29 s per evaluation instead of 19 s for one pattern.
7. **An evaluation is now about 3x faster** (54 s down to 19 s on one core). The gain comes from
   coarser screening settings, validated to within 0.6 % mean / 1.4 % max of the detailed settings,
   plus caching, warm starts and seeding.
8. **Heater supply voltage now sets the heater-to-wall gap** through an arcing limit of 7.5 V/in.
   In the pilot study, 120 V beat both 60 V and 180 V. Above that, the larger gap costs more than
   the cheaper leads save.
9. **The cell efficiency depends on the cost scenario.** NOAK assumes a flat 55 %; Pilot and FOAK use
   the measured quadratic fit.
10. **A batch runner** now takes several cases (cost scenario x electricity price) through every step
    from optimizer to report, unattended.
11. **Caveat on the latest batch:** it ran with the checkerboard pattern only (see 7.1). It needs a
    re-run with `'all'` before the layout question is settled.

---

## 2. Stick / heater layouts

### 2.1 Why this was needed

The earlier model assumed sticks and heaters alternate on an infinite checkerboard, one heater per
stick. That's fine for a large plant. For a pilot-sized plant (7-15 sticks) it gave odd arrangements:
some sticks on the edge had no heater on one side, and some stick counts made lopsided clusters. Two
rules fix this:

- **Perimeter heaters required:** the outermost cavities are always heaters, so every stick sees its
  full ring of heaters and charges evenly.
- **Symmetric, compact clusters only** for small plants, so that every stick sees the same
  surroundings and the hot zone is round.

### 2.2 The four patterns

All four sit in one continuous graphite matrix, with square stick cavities (liner + shade vanes) and
round heater cavities. Spacing d is the stick-to-nearest-heater centre distance.

| Pattern | Sticks on | Heaters on | Heaters around each stick | Sticks around each heater | Bulk heaters per stick (rho) | Lattice area per stick, k (x d^2) |
|---|---|---|---|---|---|---|
| checkerboard | square grid, one colour | square grid, other colour | 4 | 4 | 1 | 2 |
| hex6 | triangular lattice | triangle centres | 6 | 3 | 2 | 1.5 x sqrt(3) = 2.60 |
| honeycomb | one honeycomb sublattice | the other sublattice | 3 | 3 | 1 | 1.5 x sqrt(3) = 2.60 |
| hex3 | triangle centres | triangular lattice | 3 | 6 | 0.5 | 0.75 x sqrt(3) = 1.30 |

How to read it:
- **hex6:** many small heaters, each shared by 3 sticks. The most heaters and leads, but the shortest
  heat path into each stick cell.
- **hex3:** few large heaters, each feeding 6 sticks. The fewest heaters and leads, but each heater
  must deliver twice a stick cell's charge energy.
- **checkerboard and honeycomb:** both 1:1 in bulk. Honeycomb has 3 heaters around each stick instead
  of 4, so its perimeter overhead is smaller and its feasible counts are finer-grained (section 2.3).

### 2.3 Feasible stick counts for small plants (under 20 sticks)

A stick count is **feasible ("Tier A")** if a cluster of that many sticks exists that meets all of:
1. every stick has its full ring of heater neighbours (perimeter heaters);
2. no empty slot is enclosed by the heaters;
3. every lattice slot inside the cluster's convex hull is filled (compact, no notches);
4. at least three mirror axes about a high-symmetry centre (D3, D4 or D6 symmetry: round-looking).

For each feasible count, the cluster with the fewest heaters is kept. The clusters were enumerated
once, up to 40 sticks, and are stored in `thermal/layout_tier_a.json`.

**Feasible counts below 20 sticks, as sticks (heaters):**

| Pattern | Feasible counts |
|---|---|
| checkerboard | 1 (4), 4 (9), 5 (12), 9 (16), 12 (21), 13 (24), 16 (25) |
| hex6 | 1 (6), 3 (13), 4 (18), 6 (22), 7 (24), 10 (33), 12 (37), 13 (42), 15 (46), 16 (48), 18 (52), 19 (54) |
| honeycomb | 1 (3), 3 (6), 6 (10), 7 (12), 10 (15), 12 (18), 13 (21), 15 (21), 18 (25), 19 (27) |
| hex3 | 1 (3), 4 (6), 6 (7), 9 (10), 12 (13), 13 (12), 16 (15), 18 (16) |

Observations for the slide:
- The checkerboard has the coarsest steps (9 → 12 → 13 → 16). The hexagonal patterns offer more
  choices in the pilot range.
- In small clusters the heater ratio is well above the bulk value. For example, checkerboard 12 sticks
  need 21 heaters (1.75 per stick, against 1.0 in bulk), and honeycomb 7 sticks need 12 heaters (1.71).
- The optimizer needs at least N_req sticks for the rated power. It uses the **smallest feasible count
  at or above N_req**, so a requirement of 10 sticks on a checkerboard becomes 12 sticks + 21 heaters.

### 2.4 Large plants (20 sticks and up)

Any count is allowed. The cluster is the N stick sites nearest a high-symmetry centre (the centre
giving the fewest heaters), plus every heater site next to a stick. The perimeter overhead shrinks as
the plant grows:

| Sticks N | checkerboard N_h (per stick) | hex6 | honeycomb | hex3 |
|---|---|---|---|---|
| 20 | 31 (1.55) | 57 (2.85) | 28 (1.40) | 18 (0.90) |
| 50 | 67 (1.34) | 126 (2.52) | 63 (1.26) | 37 (0.74) |
| 100 | 123 (1.23) | 237 (2.37) | 118 (1.18) | 65 (0.65) |
| 400 | 445 (1.11) | 873 (2.18) | 436 (1.09) | 228 (0.57) |
| bulk limit | 1 | 2 | 1 | 0.5 |

At large scale, the choice is mainly about the **heaters-per-stick ratio**: heater and lead capex,
lead heat leak per heater, and heater power and cavity size per heater, traded against the heat-path
length in the graphite. The optimizer settles this per design (section 3).

### 2.5 Geometry and cost in the model

- **Spacing.** Each stick's plan area is its annular cell (pi r_out^2, set by the cell model) plus its
  bulk share of heater cavities: k d^2 = pi r_out^2 + rho x A_hcav. A layout with more heaters per stick
  therefore spaces sticks further apart.
- **Hot-zone diameter.** A circle about the cluster centroid through the outermost cavity centres,
  plus d/2.
- **Graphite.** The lattice cell of every cavity (k d^2 / (1 + rho) each) minus the cavities:
  graphite = (N_ps + N_h) x k d^2 / (1 + rho) - N_ps x S^2 - N_h x A_hcav, with S the stick cavity side.
  Only the cluster's own lattice cells count, not the whole circle; counting the whole circle had
  inflated the graphite cost.
- **Graphite walls between cavities (webs).** The minimum stick-heater, stick-stick and heater-heater
  wall thicknesses are computed for the actual pattern. Checkerboard stick squares sit at 45°; on the
  hexagonal patterns the squares turn to the angle that gives the thickest thinnest wall.
- **Charge model.** Each heater heats the graphite of N_ps / N_h stick cells
  (`heater.cell_graphite_ratio`), so the heater power, element and cavity are sized for the layout's
  actual ratio.
- **Plant counts.** Hung equipment mass scales with (N_ps + N_h) / 2. Heater leads, roof penetrations
  and heater capex scale with N_h.
- **Plots.** The layout figure in the reports draws the full cluster for small plants (a window for
  large ones), plus a vertical section through a stick and its nearest heater.

### 2.6 Where to look in the code and notebook

- `thermal/layout.py`: `PATTERNS`, `plan(pattern, N_req)`, `feasible_counts()`, `table()` (the text
  table above), `plot_patterns()` (a figure of every feasible cluster).
- In the optimizer notebook (`opt_inputs` cell): `'layout': {'pattern': 'all'}` (or one name, or a
  list such as `['honeycomb', 'hex6']`). Run `print(L.table())` and `L.plot_patterns()` after
  `from thermal import layout as L`.

---

## 3. How the layout affects the optimization

### 3.1 What changes per design

For each candidate design, the stick cell sizing, the block (shade-open) sizing, deposition and the
worn-cell discharge do not depend on the layout, so they run once. Then, **for each pattern**, the
model runs:
1. provisional plant counts (N_ps, N_h), iterated a few times on the heaters-per-stick ratio;
2. the heater search (power, element and cavity, for a full charge in 30 h);
3. the plant (hot zone, tank, insulation, columns, floor, foundation), the energy ledger including the
   heater leads, and the capex;
4. the objective: capex plus the value of the electricity lost over the plant life.

With `'all'`, the design is scored by its best pattern. The log keeps every pattern's result
(`by_layout`), so the results cell and batch log can list the best design found for each pattern.

### 3.2 Integer jumps make the objective step-shaped

The stick count is an integer, and for small plants it jumps between feasible counts. A small change
in stick design can flip the plant to the next count. In one test, a 1.5 % change in stick power moved
a honeycomb plant from 7 to 10 sticks (+44 % sticks). The differential-evolution optimizer copes with
steps, but:
- the optimum tends to sit just inside a count boundary;
- cell-replacement counts over the plant life jump in the same way;
- **check the winning design's margin to the next count** before trusting small differences between
  cases.

### 3.3 Fixed-design comparison (pilot, $87/MWh)

The pilot optimum from run `20261125_001641_p87_pilot`, re-evaluated in each pattern with the stick
design unchanged:

| Pattern | Sticks + heaters | Objective (capex + energy lost) |
|---|---|---|
| honeycomb | 7 + 12 | $44.3M |
| hex6 | 7 + 24 | $45.0M |
| checkerboard | 9 + 16 | $57.9M |
| hex3 | 9 + 10 | $62.3M |

The old layout of 7 sticks + 7 heaters, which had no perimeter ring, is no longer allowed.
Honeycomb and hex6 can hold exactly 7 sticks. Checkerboard and hex3 must round up to 9, and paying
for 2 extra sticks dominates the difference. This is a single design, not each pattern's own optimum;
section 7 has the optimized results.

### 3.4 Caveat on `'all'`

The search concentrates on the region where the winning pattern does well. The best designs listed for
the other patterns are good but not fully optimized for them. If two patterns finish within a few
percent, a short separate run with just the runner-up (seeded from the first run) shows whether it
can catch up.

---

## 4. Optimizer speed-ups

The runs took about 5 h, and testing four patterns separately would have taken four times as long.
Changes made (all in `thermal/optimize.py` and `thermal/axial.py`):

| Change | What it does |
|---|---|
| Screening fidelity "A" | 1.0 m axial cells (was 1/3 m), 2048 rays for the vane view factors (was 16384), Newton tolerance 1e-7 (was 1e-9), time step x2, heater area tolerance 0.03. Top designs are still re-checked at the detailed settings. |
| Vane view-factor cache | Reused in memory across the solves of one design |
| Two-anchor vane solve | Solves the middle shade angle first, then only the one bracketing anchor it needs (was all three) |
| All layouts in one evaluation | `'all'` shares the sizing and worn-cell runs across patterns |
| Sizing warm start | Starts each block sizing from the nearest design already sized |
| Population seeding | Seeds up to 30 % of the first generation from earlier runs' best designs |
| Lazy objects | The cell heat sink and heater-search sink are built only when needed, and once |

**Validation (sensitivity study on 8 pilot designs):** capex + energy within 0.6 % mean and 1.4 % max of
the detailed settings, at 0.44x the run time. Larger time steps (x3, x4) were rejected: under 20 %
faster, and the stick count changed on 3 of 8 designs.

**Timing:** one evaluation on one core went from 54 s to 19 s for one pattern, and 21-29 s for all four.

**Still deferred:**
1. interpolate the discharge step that crosses T_min (it is currently dropped);
2. remove a one-step lag in detecting when the shades open;
3. re-test larger time steps after fixes 1 and 2;
4. asynchronous differential evolution (about 10 % from removing the wait at each generation).

Pre-existing evaluation failures (about 1.4 %, on extreme designs) are unchanged.

---

## 5. Heater voltage, arcing gap and leads

### 5.1 Heater gap set by voltage

The minimum radial gap between the heater element and its cavity wall is now the arcing clearance of
the supply voltage, at 7.5 V/in:

| Supply voltage | Minimum gap |
|---|---|
| 60 V | 8 in (0.20 m) |
| 120 V | 16 in (0.41 m) |
| 180 V | 24 in (0.61 m) |

- The voltage is set by `heater.voltage` in the model YAML. The breakdown value is
  `geometry.heater_arc_V_per_in` (7.5) in the optimizer inputs.
- A fixed gap can still be forced with `geometry.heater_min_gap`.

### 5.2 Voltage study (pilot $87/MWh optimum)

The new notebook cell `heater_voltage` re-runs the optimum at 60, 120 and 180 V. Each run includes the
arcing gap, the element re-sized, the leads re-optimized and the plant re-costed. It reports RTE,
capex, and the heater and lead sizes.

| Voltage | Change in objective vs 60 V | RTE |
|---|---|---|
| 60 V | - | 27.04 % |
| 120 V | -$174k (best) | 27.32 % |
| 180 V | +$66k | (see the cell output) |

The trade-off: a higher voltage means a lower current, which gives cheaper leads with less heat loss.
But the larger arcing gap enlarges every heater cavity, which adds graphite, a larger hot zone and a
larger tank. 120 V is the sweet spot for the pilot.

### 5.3 Heater lead design in the report

The optimization report now has a heater-lead section for the optimum: lead geometry and materials
by zone, current, resistance and voltage drop, heat leak, and lead capex and energy cost. If a voltage
study was run in the notebook, its table is included too.

---

## 6. Other model and report changes

- **Cell efficiency by cost scenario.** NOAK uses a flat 55 % (`cells.efficiency` in the scenario).
  Pilot and FOAK use the measured quadratic fit against bandgap, temperature and flux. The report's
  cell-efficiency section states which one applies. The old global 55 % override was removed.
- **RGF shades.** The report now describes the shades as RGF (rigid graphite felt) vanes, matching the
  cost model.
- **Reloading a run** in the notebook now uses that run's own saved inputs and lead table. Before,
  the current inputs cell leaked in; for example, a $150 price was applied to a $87 run.
- **Fixed:** the notebook's lead-detail cell raised an error (`thermal.heater_leads` wasn't imported),
  and the voltage-study figures didn't display.
- **Model documentation generator** (`thermal/docs*.py`): section 5.1 rewritten for the layouts,
  heater-gap text added, and new inputs listed (cell efficiency, arc clearance, Newton tolerance).

---

## 7. Batch runs and latest results

### 7.1 Batch runner

`thermal/batch.py`, started from the notebook cell `opt_batch`, runs each case (cost scenario x
electricity price) through:
1. heater lead table (reused if one was saved for the same inputs);
2. optimizer;
3. results figures;
4. detailed check of the top 3 designs;
5. one-week cycle of the optimum;
6. lead design of the optimum;
7. `report.docx` in the case's run folder.

Each step is guarded, so a failure is logged and the batch continues. Each case is seeded from the
earlier cases of the same cost scenario. The batch runs as a separate background process with a log
file, so the notebook can be closed. As of 2026-11-30 its worker processes run hidden and it keeps
Windows from sleeping on idle.

Lessons from the first batch:
- The PC going to sleep paused the run for days.
- Closing worker console windows killed workers and hung the run.
- Both are fixed.

### 7.2 Pilot results (1 MW x 50 h, 2026-11-25 batch, checkerboard only)

| Electricity price | Objective | Capex | RTE (screening) | Plant | T_max | Stick L / block H |
|---|---|---|---|---|---|---|
| $87/MWh | $46.23M | $28.63M | 25.9 % | 12 sticks + 21 heaters | 2277 °C | 4.6 m / 6.7 m |
| $150/MWh | $57.27M | $29.53M | 27.0 % | 12 + 21 | 2338 °C | 4.9 m / 6.5 m |
| $250/MWh | $74.93M | $31.23M | 27.5 % | 12 + 21 | 2256 °C | 5.8 m / 6.8 m |

- A higher electricity price buys more efficiency, through thicker insulation (side 1.6 → 2.5 m, top
  1.2 → 2.4 m) and longer sticks, for about $2.6M more capex.
- All three land on the checkerboard's 12-stick count.
- Each case took 1.0-1.8 h. Reports are in `opt_runs/20261125_190902_p87_pilot`,
  `20261125_211011_p150_pilot` and `20261125_221607_p250_pilot`.

**Important caveat:** this batch was launched with `layout: 'checkerboard'`, not `'all'`. The NOAK
cases still running use the same setting. In the fixed-design comparison (3.3), honeycomb at
$44.3M already beats the optimized checkerboard ($46.23M) at the same price, so the true optimum is
probably a hexagonal-family layout. The batch should be re-run with `'all'` before the layout
results are presented as final.

### 7.3 NOAK results

The NOAK runs at $87, $150 and $250/MWh were still running when this was written. Interim NOAK
$87/MWh best: about $18.0M objective at 36.9 % RTE (checkerboard). NOAK's flat 55 % cell efficiency
is the main reason its RTE is higher than the pilot's.

---

## 8. Open items

- Re-run the six cases with `layout: 'all'`, then check the runner-up pattern if it comes within a few
  percent.
- Check each optimum's margin to the next feasible stick count (section 3.2).
- Deferred speed and accuracy items (section 4).
- Confirm the arcing limit of 7.5 V/in for argon at the heater temperature; it drives the voltage
  result.

---

## 9. Suggested slide outline

1. Title and key takeaways (section 1).
2. Why layouts: perimeter heaters and small-plant symmetry (2.1).
3. The four patterns: pictures plus the table in 2.2.
4. Feasible stick counts under 20 (2.3), with the cluster pictures.
5. Large plants: heater ratio and perimeter overhead (2.4).
6. How the layout enters the model: geometry, graphite, charge (2.5).
7. Effect on the optimization: per-pattern evaluation, integer jumps, fixed-design comparison (3).
8. Optimizer speed-ups and validation (4).
9. Heater voltage, arcing gap and the voltage study (5).
10. Other changes: cell efficiency by scenario, report additions (5.3, 6).
11. Batch runner and pilot results, with the checkerboard caveat (7).
12. Open items and next steps (8).

---

## 10. Glossary

- **N_ps / N_h:** number of powersticks / heaters.
- **rho:** bulk heaters per stick of a pattern (0.5, 1 or 2).
- **Tier A:** a feasible small cluster: perimeter heaters, compact, at least three mirror axes.
- **d:** centre spacing between a stick and its nearest heater.
- **Web:** the graphite wall between two neighbouring cavities.
- **Screening / detailed fidelity:** coarse settings used during the search; fine settings used to
  re-check the top designs.
- **Objective:** capex plus the value of the electricity lost over the plant life.
- **RGF:** rigid graphite felt (shade vane material).
