# Gas director / gas curtain: implementation spec for tank-system-model

**For:** Claude Code, working in the tank-system-model repo.
**From:** Nate (Fourth Power), Dec 15 2026.
**Status:** first version. Blower power is a constant per stick and is not yet linked to curtain performance (see section 9 for where this is going).

Line numbers below come from the Dec 10 documentation build. They may have moved, so find the real code by searching for the identifiers (`f_bare`, `f_active`, `emis_end`, `bare_clean_D`, `d_dead`, `heat_rejection_kWe_per_kWth`, `deposition.surfaces`). Don't trust the line numbers.

---

## 1. What to add

Add a switch: **gas director on or off**. The switch is per case, so batch runs can compare the two.

**Gas director OFF.** Behavior is exactly as now. Results must match the current code bit-for-bit (see section 8, test 1).

**Gas director ON:**

1. **Stick area fractions change:**
   - bare: 0.15
   - curtain gap: 0.01
   - cell-covered: 0.84
2. **The curtain gap is a new stick area type.** Its emissivity is 1 in every band. It never darkens with deposit, and it absorbs heat but makes no electricity. It covers all the curtain openings (supply and return) that the liner can see.
3. **A blower** pushes argon through the supply slots at 5 m/s against 5 kPa with 70 % efficiency. It runs during discharge and is counted as an electric parasitic. Each stick face has one supply slot and one return slot of equal width, so the supply flow area is half the curtain gap area.
4. **Carbon deposit on the cell-covered area** is multiplied by `cell_deposition_factor`. The bare area deposit is unchanged. The increase in deposition on the gas directors shown in the CFD is left out for now.

**Left out on purpose for now:**
- Heat picked up by the curtain argon from the liner and cavity.
- The blower's own heat input to the argon.
- The extra deposition on the gas directors.
- Any curtain hardware cost.

---

## 2. Config

Add a top-level section to the input YAML. Also accept a batch case key `gas_director` that sets `gas_curtain.enabled`.

```yaml
gas_curtain:
  enabled: false              # the gas director switch (batch case key: gas_director)
  f_bare: 0.15                # bare stick fraction with gas directors (replaces powerstick.f_bare when enabled)
  f_gap: 0.01                 # curtain gap fraction of the stick face: supply + return slots on all four faces
  gap_emissivity: 1.0         # all bands; constant (no darkening)
  supply_fraction: 0.5        # share of the gap area that is supply slot (one supply + one return slot per face)
  velocity: 5.0               # m/s, argon velocity at the supply slot exit
  dp: 5000.0                  # Pa, total blower pressure rise (slots + ducts + cooler + filter); assumption
  eta_blower: 0.7             # blower efficiency
  cell_deposition_factor: 0.22  # cell-covered deposit / no-curtain deposit (CFD, 1 mm slots at 5 m/s; see section 10)
```

- When `enabled` is false, the code must behave as if this section were absent: f_gap = 0, no blower, deposition factor 1.
- Keep `powerstick.f_active` (0.9) as the active share of the cell-covered area in both cases.
- The cell-covered fraction is always derived: `f_cov = 1 - f_bare - f_gap`. Assert `0 < f_cov <= 1`. If a separate value is ever added, assert that the three fractions sum to 1 within 1e-12.

### Resulting area fractions

| part | gas director OFF | gas director ON | emissivity |
|---|---|---|---|
| bare | 0.05 | 0.15 | table (eps_bare), darkens with D_b |
| curtain gap | 0 | 0.01 | 1.0, all bands, constant |
| active cells | 0.95 × 0.9 = 0.855 | 0.84 × 0.9 = 0.756 | table (eps_active), unchanged by deposit |
| inactive cells | 0.95 × 0.1 = 0.095 | 0.84 × 0.1 = 0.084 | table (eps_inactive), darkens with D_c |

Bare stays at 0.15 with the gas director on, so the cell-covered area is 1 − 0.15 − 0.01 = 0.84. A 1 % gap on a 276 mm stick is 11 mm of opening around the perimeter: four supply and four return slots of about 1.4 mm each. Exactly 1 mm slots (8 mm in all) would be a gap fraction of 0.0072 on that stick. Because f_gap is a fraction, the implied slot width changes with stick size; report it (section 7).

---

## 3. Radiation: the curtain gap as a fourth stick area type

Today the stick has three parts (bare, active, inactive). They are lumped at each node into one area-weighted emissivity per band, and the active share of the absorbed power is split off (cells.py ~212-255; docs section 4.4 / 4.5).

Generalize this to four parts. In every band b:

```
f_cov  = 1 - f_bare - f_gap
eps_bar_b = f_bare*eps_bare_b + f_gap*eps_gap + f_cov*( f_active*eps_act_b + (1-f_active)*eps_inact_b )
phi_act_b = f_cov*f_active*eps_act_b / eps_bar_b      # active-cell share of the stick's absorbed power
psi_gap_b = f_gap*eps_gap / eps_bar_b                  # curtain-gap share
# bare + inactive share = 1 - phi_act_b - psi_gap_b
```

Search the whole repo for every use of `f_bare` and `(1 - f_bare)`. Each one that means "cell-covered area" must become `f_cov`. Known places:

- **Stick emissivity table / active share** (cells.py ~225). Add the gap column. The FOAK/NOAK 2J_SS option replaces the cell columns of the table; it must keep the gap column and the new fractions.
- **Lumped stick emissivity in the liner exchange** (axial.LinerTable, VaneHybridRadiation if it uses the stick emissivity).
- **Sizing target:** `A_cells = n_act*A_step*f_cov*f_active` (sizing.py). This replaces `(1 - f_bare)*f_active`.
- **Cell capex:** `cell_per_cm2 * 4*s*L*f_cov` (cost model, docs 9.5). This replaces `(1 - f_bare)`.
- **Degradation of the emissivity table** (build.py ~298). Bare follows D_b and inactive follows D_c, as now. The gap column is never modified.
- **Any report or `docs_params.py` output** that prints the area fractions.

Stick emission stays neglected, since the stick and gas directors are water-cooled. The gap heat goes to the stick cooling water, the same as bare and inactive heat. It therefore lands in the waste heat (Q_rad − P_elec) that sizes the dry coolers and their fan energy. Check that this happens without any special case.

The vanes and sizing loop should open further on their own to hold the cell flux target. Nothing extra is needed for that.

---

## 4. Blower power

Constant per stick while the curtain runs (discharge only, since the sticks are pulled out during hold):

```
L       = stick length facing the liner (the same L used for A_step / cell area)
A_stick = 4 * s_ps * L
A_gap   = f_gap * A_stick                                # m^2, all curtain openings
A_flow  = supply_fraction * A_gap                        # m^2, supply slot exit area (half the gap)
V_dot   = A_flow * velocity                              # m^3/s
P_blower_stick = V_dot * dp / eta_blower                 # W
P_blower_plant = N_sticks * P_blower_stick
E_blower_cycle = P_blower_plant * t_discharge            # Wh per cycle (convert as the ledger needs)
```

Implied slot width, for the report: `w_slot = A_flow / (4 * L)` (four supply slots, one per face).

Put this in a small new module, `thermal/gas_curtain.py`, with one pure function. Include a docstring that states the assumptions above. Call it wherever the parasitic loads are assembled.

Check values for the report example design (s_ps = 0.276 m, L = 8.48 m, 69 sticks, 50.5 h discharge):

| quantity | value |
|---|---|
| A_gap | 0.0936 m² per stick |
| A_flow | 0.0468 m² per stick |
| implied slot width | 1.38 mm |
| V_dot | 0.234 m³/s per stick (≈ 500 CFM) |
| P_blower_stick | 1.672 kW |
| P_blower_plant | 115 kW at 69 sticks |
| E_blower_cycle | 5.83 MWh |

The stick count will change once the gas director is on, so these are only for checking the function.

---

## 5. Deposition

The rate model (deposition.py) is unchanged. It still computes one deposit thickness per cycle, d, spread evenly over the stick.

Apply the curtain where the per-cycle deposit becomes degradation states and replacement or cleaning counts. That is in the optimizer's lifetime averaging (docs 9.4; search for `d_dead`, `bare_clean_D` and the cell replacement threshold):

```
d_cells = cell_deposition_factor * d      # sets D_c: cell efficiency loss, inactive-area darkening, cell replacements
d_bare  = d                               # sets D_b: bare darkening, bare cleanings (no curtain effect for now)
```

- `deposition.surfaces` keeps its meaning:
  - `'bare'` already means d_cells = 0.
  - `'none'` means both are 0.
  - Apply the factor only on the `'all'` path.
- The gap area takes no deposit and never darkens.
- Bare cleanings still also happen at every cell replacement, as now. Fewer replacements therefore means the bare-cleaning count is set by D_b alone more often. Keep the existing saw-tooth logic; just feed it the two deposits.
- Report both d and d_cells.

---

## 6. Energy ledger, RTE and costs

**Ledger (cycle.py):**
- Under **stick**, add a new row: "absorbed in curtain gap". Keep it separate from "absorbed on bare + inactive area".
- Under **parasitics**, add a new row: "gas-curtain blowers (discharge)".
- The ledger must still close to 1 ppm, so the existing check covers it.

**Net RTE:**
- The gap heat counts against net RTE, the same as bare and inactive heat.
- The blower energy counts against net RTE as a discharge parasitic, the same as the floor fans during discharge.
- Neither goes into the standing loss.

**Electricity opex:** follows automatically from AC bought − net AC.

**Plant sizing:** find how the stick count N meets P_rated net of parasitics, and treat the blower the same way the heat-rejection fans are treated there.

**Heat rejection:**
- The gap heat enters through the stick waste heat (section 3).
- Do **not** add the blower heat for now. Like the argon heat pickup, it is left out.

**Capex:**
- Only the cell area change is needed (section 3).
- No blower, cooler or gas director cost yet.

---

## 7. Reporting

Add to the run report and the batch report columns:
- the gas_director flag;
- the four area fractions;
- gap absorbed power (per stick, kW; and as % of the cell-absorbed heat);
- implied slot width;
- P_blower per stick and per plant;
- E_blower per cycle;
- cell_deposition_factor, d and d_cells;
- cell replacements and bare cleanings over the life.

---

## 8. Tests (pytest)

1. **Regression.** With `gas_curtain.enabled: false` (and with the section missing), the example-design report numbers are unchanged: capex, net RTE, stick count, discharge time, ledger rows. Compare against a saved baseline.
2. **Fractions.**
   - Enabled: bare 0.15, gap 0.01, active 0.756, inactive 0.084, summing to 1.
   - Disabled: 0.05 / 0 / 0.855 / 0.095.
3. **Emissivity table.**
   - The gap column is 1.0 in every band, clean and at D_c = D_b = 0.1.
   - phi_act + psi_gap + (bare + inactive share) = 1 in every band.
4. **Blower function.** It reproduces the check values in section 4 to 0.1 %. Power scales linearly with velocity, dp, f_gap, supply_fraction, stick side and L, and inversely with eta.
5. **Gap heat sanity.** Liner irradiation on the stick is close to σT_liner⁴, so the gap absorbs roughly
   `Q_gap / Q_cells ≈ f_gap / (f_cov*f_active*a_cell) ≈ 0.01 / (0.756 × 0.14) ≈ 0.09`,
   where a_cell ≈ 0.14 is the cells' band-averaged absorptance at example conditions. That is about 65 kW per stick against about 690 kW absorbed by the cells.
   - Assert 0.05 < Q_gap/Q_cells < 0.15 for the example design with the gas director on.
   - A much smaller ratio means the gap isn't in the radiosity solve.
   - For reference, Nate's 1 mm CFD case had ~7.2 kW on the curtain openings of a 5 ft stick.
6. **Deposition.**
   - With factor 0.22 the cell replacement interval grows by 1/0.22.
   - The bare cleaning count is unchanged except where cleanings were tied to cell replacements.
   - With `deposition.surfaces: 'bare'` the factor has no effect.
7. **Ledger.** It closes with the gas director on, and the two new rows are positive.

---

## 9. Where this is going (design the code so these drop in)

Nate's goal is a realistic trade between blower power and curtain effectiveness, measured as reduced cell deposition. Keep the blower and the deposition factor behind one function interface, for example:

```python
curtain_state(cfg, stick_geom) -> {P_blower_W, cell_deposition_factor, bare_deposition_factor, q_argon_W}
```

Today it returns constants. Later it will:

- **Use velocity and slot width as design variables.** At fixed hardware, the loop pressure drop scales as v², so `dp = dp_ref*(v/v_ref)**2`, and blower power scales as `A_flow * v**3`.
- **Set slot width directly instead of f_gap.** Today f_gap is a fixed fraction, so the slot width grows with stick size. Later, take the slot widths as the input and derive f_gap = 2 × 4 × w_slot / (4 s_ps), possibly times a view factor for how much of each opening the liner sees.
- **Make the cell deposition factor a table in v and slot width** from the CFD; see section 10.
- **Add a bare (gas director) deposition factor** above 1. The CFD shows 1.2–1.4× at 5 m/s, and dirty gas directors absorb heavily.
- **Add the argon heat pickup.** The CFD return temperatures fit
  `(T_return - T_supply) / (T_liner - T_supply) ≈ 0.065` (1 mm, 5 m/s, 373 K supply),
  which gives `q_argon = eps * m_dot * cp_Ar * (T_liner - T_supply)`. This heat leaves the block and adds to heat rejection.
- **Add costs** for the blower, the argon cooler and the gas directors.

---

## 10. CFD reference data (Nate's Fluent runs, 5 ft demo stick)

**Cell deposition vs curtain velocity**
Graphite emitter at 1900 °C; 1 mm corner slots; 373 K argon supply; cells at 323 K.

| velocity (m/s) | cells (nm/yr) | ratio to no curtain | gas directors (nm/yr) |
|---|---|---|---|
| 0 | 18.4 | 1.00 | 54 |
| 1 | 9.64 | 0.52 | – |
| 5 | 2.1 or 3.96 * | 0.11 or 0.22 | 66.7 |
| 10 | 2.65 | 0.14 | – |

\* The two decks disagree for this case (494 K / 2.1 nm/yr vs 462 K / 3.96 nm/yr). The default factor 0.22 takes the higher value.

**Other geometries (TaC, 2000 °C emitter):**

| geometry | cells (nm/yr) |
|---|---|
| swirling directors | 0.15 |
| mid-face return | 0.30 |
| 5 mm curtain at 1 m/s | 0.01 |

A thick, slow curtain beats a thin, fast one at the same flow.

**Heat absorbed by the curtain openings (emissivity 1):**
- 1 mm openings: ~7.2 kW.
- 5 mm openings: 40 kW against 149 kW on the cells (TaC, 2000 °C tin inlet, 1881 °C average emitter).
- Dirty gas directors, 2400 °C: 37 kW on openings, 270 kW on gas directors, 239 kW on cells.

**Return-gas effectiveness** (T_ret − 373)/(T_emitter − 373):

| case | effectiveness |
|---|---|
| 1 mm at 1 m/s | 0.046 |
| 1 mm at 5 m/s (five runs, 1800–2400 °C, graphite and TaC) | 0.064–0.067 |
| 1 mm at 10 m/s | 0.072 |
| 5 mm | 0.085 |
| swirl | 0.043 |
| mid-face return | 0.082 |

**Deposition multiplier.** The 3.5× deposition multiplier in deposition.py comes from the no-curtain buoyant recirculation in the same CFD. It hasn't been checked against measurements. It may also be lower for the full 8.5 m stick, because the gap is taller and narrower.
