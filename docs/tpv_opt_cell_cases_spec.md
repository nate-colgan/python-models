# Spec (v2): optimized-bandgap TPV cell cases (`2J_opt`, `3J_opt`) + IG210 graphite spectral emissivity

**Audience:** Claude Code, working in the Tinless Python model (the `thermal` package, system optimizer, notebooks).
**Author of numbers:** offline detailed-balance cell model (Dec 2026). Every coefficient below is final. Do **not** refit anything; implement the formulas exactly as written.

**Changes from v1** (if v1 is already implemented, apply only these):
- **Back-reflector reflectance `R_sub` is now an input** to the `_opt` cases (valid 0.97–0.995, default 0.98; 0.985 is the current best-case assumption). It sets the below-gap bin absorptance (= 1 − `R_sub`), the bandgap and bin edge, and the in-band efficiency.
- New coefficient sets in Sections 3.2 and 3.4 replace the v1 sets. At `R_sub` = 0.98 they agree with v1 within 0.07 %-pt and 0.002 eV.
- The off-design correction gained terms for reflectance and for a kink at the design point. It is now accurate to 0.5 %-pt across the whole reflectance range; the v1 version drifted to ~1.8 %-pt at 0.995.
- Test tables in Section 5 are regenerated, with cases at both 0.98 and 0.985.

---

## 0. What to build (summary)

1. **New emitter emissivity option `graphite_IG210`.** This is a measured, wavelength-dependent emissivity for the shield inner wall (the emitter the cells see). It sits alongside the existing gray model `eps = 0.679 + 6e-5*T[K]`, which stays the default.
2. **Two new cell cases, `2J_opt` and `3J_opt`.** These are bandgap-optimized multijunction cells:
   - The bottom bandgap (and therefore the above/below-gap bin edge) is a function of the case's **design emitter temperature** and **back-reflector reflectance `R_sub`**.
   - Bin absorptances: 0.95 above the gap, 1 − `R_sub` below it.
   - The efficiency is defined **per unit energy absorbed above the bandgap**. Total-basis efficiency follows from the model's own binned optics.
3. **Refactor the efficiency model** so a run can use any old case (unchanged behavior, efficiency applied to total absorbed energy) or a new `_opt` case.

**Non-goals:**
- Do not change the radiation solver, the population/binning method, other surfaces' emissivities, or any old case's numbers.
- Do not add an area-ratio input to the new cases; geometry is handled by the existing optics.

---

## 1. Discovery first (before editing)

Find and briefly summarize, in your first response, each of the following:

- Where emitter (shield inner wall) emissivity is defined and used:
  - in generating the wavelength population (emission weighting);
  - anywhere the emitter absorbs or reflects radiation returning from the cells.
- Whether the gray graphite model `0.679 + 6e-5*T` is shared with other surfaces (block, insulation, liner exterior, ...).
- The cell-side binning: where the bandgap wavelength (bin edge) is set, and where the above-gap / below-gap cell emissivities (absorptances) are set.
- The efficiency model:
  - how cases are defined (coefficient sets per bandgap);
  - what variable(s) the correlation takes (emitter T? cell T?);
  - where efficiency is multiplied by absorbed energy;
  - how a case is selected (config, function argument, optimizer variable).
- Whether any separate cell-temperature correction is applied to efficiency.
- Existing tests, and how the optimizer passes the shield temperature.

Then proceed with this spec. Stop and ask only if the code contradicts an assumption here in a way that changes the design. Example: efficiency is not applied to total absorbed energy, or the bin edge cannot vary by case.

---

## 2. Emitter emissivity model: `graphite_IG210`

**Source:** Anhalt, Urban, Manara, Arduini, Stark, *Spectral emissivity of isotropic graphite from 1290 K to 2300 K*, Zenodo record 6033315 (EMPIR 17IND11 Hi-TRACE), CC BY 4.0. Also: Urban et al., High Temp.–High Press. 53, 255 (2024), doi:10.32908/hthp.v53.1619. Put this attribution in the code comment.
**Material:** Toyo Tanso IG210 isotropic graphite, sandblasted and annealed. These are ZAE integrating-sphere/FTIR values, averaged over 1473, 1673 and 2073 K. The three temperatures agree within about 0.01, so the model is **temperature-independent**.

### 2.1 Table (λ in µm → ε)

```python
GRAPHITE_IG210_LAM_UM = [
    1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0,
    5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5,
    14.0, 14.5, 15.0, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0, 19.5, 20.0]
GRAPHITE_IG210_EPS = [
    0.948, 0.940, 0.931, 0.922, 0.916, 0.905, 0.895, 0.884, 0.876, 0.868, 0.861, 0.850, 0.840,
    0.834, 0.822, 0.813, 0.806, 0.790, 0.774, 0.759, 0.741, 0.725, 0.710, 0.695, 0.682, 0.671,
    0.661, 0.652, 0.641, 0.631, 0.622, 0.615, 0.607, 0.600, 0.593, 0.586, 0.579, 0.573, 0.566,
    0.561, 0.555, 0.551, 0.546, 0.541, 0.535, 0.531, 0.526]
```

### 2.2 Function

```python
def eps_graphite_IG210(lam_um, T_K=None):
    """Spectral hemispherical emissivity of bare isotropic graphite (IG210), T-independent.
    Linear interpolation in wavelength; held flat outside 1-20 um (0.948 below, 0.526 above)."""
    return np.interp(lam_um, GRAPHITE_IG210_LAM_UM, GRAPHITE_IG210_EPS)
```

- Must be vectorized and must accept the same wavelength units the code uses. Convert at the call site if the code uses m or nm.
- **Below 1 µm:** the value is held at 0.948. PTB's 0.5–1.1 µm data scatter 0.90–0.98 between runs, which is consistent within its uncertainty.
- **Hemispherical treatment:** the data are near-normal directional, and the rough sandblasted surface is treated as near-diffuse, so the table is used as hemispherical.

### 2.3 Integration

- Add a selector, e.g. `emitter_emissivity_model in {"gray_linear" (existing default), "graphite_IG210"}`. Use whatever config pattern the code already has.
- Use the selected ε(λ, T) **everywhere the emitter's spectral emissivity enters**: emission weighting, and emitter absorption/reflection of radiation returning from the cells (Kirchhoff, same ε). Mixing gray and spectral between those two places is a bug.
- Apply it **only to the emitter surface the cells see**, unless the code already uses one shared graphite emissivity everywhere. In that case, make the selection per-surface and leave other surfaces on gray. Report which surfaces you changed.
- Keep the gray model the default so existing results don't move.

### 2.4 Checks

- Point values: `eps(0.5)=0.948`, `eps(1.1)=0.9448`, `eps(2.6)=0.8906`, `eps(7.25)=0.733`, `eps(25)=0.526`.
- Planck-weighted total emissivity, ∫ε·E_bλ dλ / σT⁴ (integrate 0.1–200 µm), within ±0.003:

| T_e (°C) | 1000 | 1500 | 2000 | 2400 | 2600 |
|---|---|---|---|---|---|
| total ε | 0.845 | 0.881 | 0.902 | 0.913 | 0.917 |

For comparison, the gray model gives 0.755–0.851 over the same range. The difference is expected: the gray model is lower, and sandblasted IG210 is on the high side for bare graphite.

---

## 3. New cell cases `2J_opt` and `3J_opt`

### 3.1 Concept

Each `_opt` case is a monolithic series-connected multijunction cell whose bandgaps were chosen to maximize efficiency at a **design emitter temperature `T_design`**.
- **`T_design` value:** the shield inner wall setpoint for the run, i.e. the optimizer's shield-temperature variable.
- **Fixed per run:** a real cell's bandgap is fixed, so the bottom bandgap and bin edge depend only on `T_design` and never on the instantaneous emitter temperature.
- **Steady operation:** the shield is held at constant temperature in operation, so normally T_emitter = T_design and the off-design term (3.4) is exactly zero.
- **`R_sub` (sub-bandgap reflectance):** the fraction of below-bandgap light the cell's back reflector returns to the emitter. It is a case parameter (default 0.98, valid 0.97–0.995) and is fixed per run, like the bandgap. Every formula below takes the same `R_sub` through
  ```
  a = ln((1 - R_sub) / 0.02)        # a = 0 at R_sub = 0.98; a = -0.2877 at 0.985
  ```

### 3.2 Bottom bandgap and bin edge (from the 1.5:1 area-ratio design; used for all area ratios)

```
t_d       = (T_design_C + 273.15) / 1000
Eg_bottom = g0 + g1*t_d + g2*t_d**2 + a*(g3 + g4*t_d) + a**2*(g5 + g6*t_d)     [eV]
lam_g     = 1.239841984 / Eg_bottom                                           [um]   (bin edge)
```

| case | g0 | g1 | g2 | g3 | g4 | g5 | g6 |
|---|---|---|---|---|---|---|---|
| `2J_opt` | 0.08191 | 0.3962 | 0.03909 | −0.04146 | −0.0435 | 0.00017 | 0.00251 |
| `3J_opt` | 0.12305 | 0.34362 | 0.03839 | −0.04308 | −0.0486 | −0.0004 | 0.00253 |

- **Fit accuracy:** ±0.003 eV.
- **Reflectance:** higher reflectance pushes the optimal bandgap up. For 2J at 1600 °C it goes from 0.960 eV at 0.98 to 0.997 eV at 0.985.
- **Area ratio:** the bandgap varies by under 0.005 eV across area ratios from 1:1 to a large cavity, so one fit is used for all area ratios.

### 3.3 Cell bin absorptances (replace the old case's values when an `_opt` case is active)

| band | absorptance | meaning |
|---|---|---|
| λ < λ_g (above gap) | **0.95** | the remaining 0.05 is reflected back to the emitter |
| λ ≥ λ_g (below gap) | **1 − `R_sub`** | 0.02 at 0.98; 0.015 at 0.985 |

### 3.4 Efficiency (basis: energy absorbed ABOVE the bandgap)

```
u    = 1000 / (T_emitter_C + 273.15)          # instantaneous emitter temperature
eta_inband_opt[%] = c0 + c1*u + c2*u**2 + c3*u**3 + a*(c4 + c5*u + c6*u**2) + a**2*(c7 + c8*u)

# off-design correction (zero when T_emitter == T_design)
x    = (T_emitter_C - T_design_C) / 100
u_d  = 1000 / (T_design_C + 273.15)
d_eta[%] = d1*x + d2*x**2 + d3*x**3 + d4*x**4 + u_d*(d5*x + d6*x**2)
           + abs(x)*(d7 + d8*u_d + d9*a) + a*(d10*x + d11*x**2)

eta_inband[%] = eta_inband_opt + d_eta

P_el        = (eta_inband/100) * Q_above       # Q_above: cell-absorbed energy, lam < lam_g
Q_cell_heat = Q_above + Q_below - P_el         # all below-gap absorption is heat
eta_total   = P_el / (Q_above + Q_below)       # report this; comparable to old cases
```

| case | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 |
|---|---|---|---|---|---|---|---|---|---|
| `2J_opt` | 74.8063 | −14.9344 | −39.1515 | 19.624 | −6.0262 | 6.8679 | −4.3212 | −0.8026 | 0.6356 |
| `3J_opt` | 79.7539 | −24.9972 | −29.7998 | 15.9219 | −4.8797 | 4.8738 | −3.3667 | −0.692 | 0.5283 |

| case | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 | d9 | d10 | d11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `2J_opt` | −1.45147 | −0.50723 | 0.01621 | 0.02276 | −0.39842 | −0.44461 | 0.00681 | −1.13583 | 0.1536 | −0.34965 | −0.02903 |
| `3J_opt` | −0.90911 | −0.67802 | 0.02824 | 0.03256 | −0.18318 | −0.54075 | −0.0779 | −1.61849 | 0.19063 | −0.26592 | −0.02681 |

The `abs(x)` terms capture a kink at the design point. When the emitter crosses the design temperature, the junction that limits the series current switches, so the loss is V-shaped near x = 0.

**Validity and warnings:**
- **`T_design_C` range:** 1000–2600 °C. Warn outside it.
- **`R_sub` range:** 0.97–0.995. Warn outside it.
- **Off-design range:** |T_emitter − T_design| ≤ 300 °C. Warn outside it.
- **Accuracy:** the in-band fit is within 0.06 points. The off-design fit is within 0.46 points (2J) and 0.48 points (3J), and within 0.35 points for |ΔT| ≤ 100 °C.
- **Why the off-design term is needed:** running hotter than design loses efficiency fast, about −1 point at +50 °C and −3 points at +100 °C for 2J. Without the correction, using `eta_inband_opt(T_emitter)` alone would overpredict by up to about 11 points at +300 °C.

**Already included (do not apply again):**
- **Cell temperature:** cells are at a 25 °C sink plus 0.5 K·cm²/W × cell heat flux, which comes to about 26–37 °C. If the code applies a separate cell-temperature correction to old cases, **do not** apply it to `_opt` cases.
- **Emitter emissivity:** at fixed bandgaps the in-band efficiency differs by ≤0.4 points between black, gray and IG210 emitters. The `_opt` cases may therefore run with either emissivity model. The optics supplies the emitter-dependent split between Q_above and Q_below.

---

## 4. Efficiency model refactor

Adapt to the existing structure; a case registry is the suggested shape:

```python
@dataclass(frozen=True)
class CellCase:
    name: str
    basis: Literal["total", "above_gap"]                 # old cases: "total"; _opt: "above_gap"
    bin_edge_um: Callable[[float, float], float]         # f(T_design_C, R_sub); old cases: constant
    abs_above: float                                     # old cases: existing values; _opt: 0.95
    abs_below: Callable[[float], float] | float          # _opt: 1 - R_sub; old cases: existing value
    R_sub: float | None                                  # _opt cases: default 0.98; old cases: None
    efficiency_pct: Callable[..., float]                 # old: existing coefficient form
```

Requirements:

1. **Old cases are untouched.** Wrap the existing coefficient sets as `basis="total"`, `P_el = eta * (Q_above + Q_below)`, with their existing bin edge and absorptances. Outputs must be identical to before the change.
2. **New cases** `2J_opt`, `3J_opt` use `basis="above_gap"` with Sections 3.2–3.4. Expose `R_sub` as a user-settable parameter, e.g. a config field or a case argument such as `get_case("2J_opt", R_sub=0.985)`. The same value must drive the bin edge, the below-gap absorptance and the efficiency. Never let these three use different reflectances.
3. **Interface:**
   - The efficiency evaluation must receive `Q_above` and `Q_below` separately, which the binning step already produces, plus `T_emitter_C` and `T_design_C`.
   - If call sites currently pass only total absorbed energy, change them to pass both components. Old cases just sum them.
4. **Bin edge per case:**
   - The binning must use the active case's `bin_edge_um(T_design_C)` and absorptances.
   - Recompute them whenever the case, `T_design_C` or `R_sub` changes, e.g. each optimizer evaluation.
   - Make sure no cached bin edge or population from another case or temperature leaks through.
5. **`T_design_C` source:**
   - Default it to the run's shield-temperature setpoint or optimizer variable. Expose it as an optional override.
   - Never update it from the instantaneous emitter temperature during a transient.
6. **Outputs:**
   - For every case, return `P_el`, `Q_cell_heat`, `eta_total` (and `eta_inband` for `_opt` cases).
   - Make sure downstream consumers (cell area, heat rejection, cost) use `P_el` / `Q_cell_heat`, not a re-multiplied efficiency.
7. **Defaults:** case and emissivity defaults stay as they are today. Existing notebooks and configs must run unchanged.

---

## 5. Tests

### 5.1 Regression (old behavior)

Before editing, capture outputs of the existing efficiency model and one representative system/optimizer evaluation for each old case. After the change, assert they are identical (exact or ≤1e-12 relative).

### 5.2 Correlation unit tests (pure formula evaluations; tolerance 1e-3 eV / 1e-3 µm / 0.01 %-pt)

| case | R_sub | T_design = T_emitter (°C) | Eg_bottom (eV) | λ_g (µm) | eta_inband (%) |
|---|---|---|---|---|---|
| 2J_opt | 0.980 | 1000 | 0.6497 | 1.9083 | 48.43 |
| 2J_opt | 0.980 | 1400 | 0.8542 | 1.4514 | 56.08 |
| 2J_opt | 0.980 | 1800 | 1.0713 | 1.1573 | 60.70 |
| 2J_opt | 0.980 | 2200 | 1.3009 | 0.9531 | 63.66 |
| 2J_opt | 0.980 | 2600 | 1.5429 | 0.8036 | 65.69 |
| 3J_opt | 0.980 | 1000 | 0.6228 | 1.9909 | 49.45 |
| 3J_opt | 0.980 | 1400 | 0.8054 | 1.5393 | 57.57 |
| 3J_opt | 0.980 | 1800 | 1.0004 | 1.2393 | 62.55 |
| 3J_opt | 0.980 | 2200 | 1.2077 | 1.0266 | 65.83 |
| 3J_opt | 0.980 | 2600 | 1.4272 | 0.8687 | 68.12 |
| 2J_opt | 0.985 | 1000 | 0.6778 | 1.8291 | 49.35 |
| 2J_opt | 0.985 | 1400 | 0.8875 | 1.3971 | 57.05 |
| 2J_opt | 0.985 | 1800 | 1.1096 | 1.1174 | 61.72 |
| 2J_opt | 0.985 | 2200 | 1.3443 | 0.9223 | 64.76 |
| 2J_opt | 0.985 | 2600 | 1.5914 | 0.7791 | 66.84 |
| 3J_opt | 0.985 | 1000 | 0.6532 | 1.8982 | 50.33 |
| 3J_opt | 0.985 | 1400 | 0.8416 | 1.4733 | 58.45 |
| 3J_opt | 0.985 | 1800 | 1.0422 | 1.1896 | 63.47 |
| 3J_opt | 0.985 | 2200 | 1.2551 | 0.9878 | 66.78 |
| 3J_opt | 0.985 | 2600 | 1.4804 | 0.8375 | 69.11 |

Off-design (eta_inband = eta_inband_opt(T_emitter) + d_eta), tolerance 0.01 %-pt:

| case | R_sub | T_design (°C) | T_emitter (°C) | eta_inband (%) |
|---|---|---|---|---|
| 2J_opt | 0.980 | 1400 | 1500 | 54.36 |
| 2J_opt | 0.980 | 1800 | 1700 | 60.12 |
| 2J_opt | 0.980 | 2200 | 2400 | 58.38 |
| 3J_opt | 0.980 | 1400 | 1500 | 56.03 |
| 3J_opt | 0.980 | 1800 | 1700 | 60.71 |
| 3J_opt | 0.980 | 2200 | 2400 | 60.80 |
| 2J_opt | 0.985 | 1400 | 1500 | 55.40 |
| 2J_opt | 0.985 | 1800 | 1700 | 61.00 |
| 2J_opt | 0.985 | 2200 | 2400 | 59.65 |
| 3J_opt | 0.985 | 1400 | 1500 | 56.95 |
| 3J_opt | 0.985 | 1800 | 1700 | 61.49 |
| 3J_opt | 0.985 | 2200 | 2400 | 61.84 |

Also assert `d_eta == 0` when T_emitter == T_design, and that a warning is raised for `R_sub` outside 0.97–0.995.

### 5.3 Optics integration check (two-surface reference)

Reference configuration:
- cell fully surrounded by the emitter (F_cell→emitter = 1) in a two-surface gray-band enclosure;
- A_emitter/A_cell = 1.5;
- `graphite_IG210` emitter;
- bin edge λ_g(T_design, R_sub) and absorptances 0.95 / (1 − R_sub).

Fluxes are per cm² of cell.

| case | R_sub | T (°C) | Q_above (W/cm²) | Q_below (W/cm²) | Q_below/Q_total | eta_total (%) |
|---|---|---|---|---|---|---|
| 2J_opt | 0.980 | 1000 | 1.977 | 0.2536 | 0.1137 | 42.93 |
| 2J_opt | 0.980 | 1400 | 5.937 | 0.7571 | 0.1131 | 49.74 |
| 2J_opt | 0.980 | 1800 | 13.463 | 1.7982 | 0.1178 | 53.54 |
| 2J_opt | 0.980 | 2200 | 25.596 | 3.6796 | 0.1257 | 55.66 |
| 2J_opt | 0.980 | 2600 | 43.213 | 6.7778 | 0.1356 | 56.79 |
| 3J_opt | 0.980 | 1000 | 2.277 | 0.2469 | 0.0978 | 44.61 |
| 3J_opt | 0.980 | 1800 | 16.931 | 1.7223 | 0.0923 | 56.77 |
| 3J_opt | 0.980 | 2600 | 56.905 | 6.4798 | 0.1022 | 61.15 |
| 2J_opt | 0.985 | 1000 | 1.699 | 0.1949 | 0.1029 | 44.28 |
| 2J_opt | 0.985 | 1400 | 5.181 | 0.5806 | 0.1008 | 51.30 |
| 2J_opt | 0.985 | 1800 | 11.850 | 1.3756 | 0.1040 | 55.30 |
| 2J_opt | 0.985 | 2200 | 22.672 | 2.8084 | 0.1102 | 57.62 |
| 2J_opt | 0.985 | 2600 | 38.367 | 5.1642 | 0.1186 | 58.91 |
| 3J_opt | 0.985 | 1000 | 1.940 | 0.1909 | 0.0896 | 45.82 |
| 3J_opt | 0.985 | 1800 | 14.815 | 1.3271 | 0.0822 | 58.25 |
| 3J_opt | 0.985 | 2600 | 50.242 | 4.9703 | 0.0900 | 62.89 |

The bin edge comes from 3.2 at the given `R_sub`, with below-gap absorptance 1 − `R_sub`.

- **Test 1 (always):** implement the reference function in 6 as a test helper and assert it reproduces this table (±0.2% on Q, ±0.02 %-pt on eta_total). That validates the emissivity function and the formulas independently of the codebase.
- **Test 2 (if possible):**
  - If the codebase's optics can be configured as this two-surface case, assert its binned Q_above / Q_below match the table within the codebase's own numerical tolerance (likely ~1%, depending on population size).
  - If it cannot, assert only that `eta_total` from the codebase's own Q's is within ±0.5 points of the table at the same T. The sub-gap fraction is what links the two.
- Call the reference helper with `a_below = 1 - R_sub`.

### 5.4 End-to-end smoke test

Run one optimizer or system evaluation each with `2J_opt` and `3J_opt` at a shield temperature of 1500 °C and 2000 °C, using both emissivity models and `R_sub` = 0.98 and 0.985. Check that:
- `P_el + Q_cell_heat == Q_above + Q_below`;
- `eta_total` is within about 1 point of the table above. Both IG210 and gray are fine; gray runs about 0.5–0.9 points lower at low T.
- Raising `R_sub` from 0.98 to 0.985 raises 2J `eta_total` by roughly 1.4–2.0 points.

---

## 6. Reference two-surface helper (for tests only)

```python
import numpy as np
H, C, KB = 6.62607015e-34, 2.99792458e8, 1.380649e-23

def q_bins_reference(T_C, lam_g_um, eps_fn, area_ratio=1.5, a_above=0.95, a_below=0.02):
    """Cell fully enclosed by emitter (F_cell->emitter = 1), two-surface gray-band enclosure,
    evaluated wavelength by wavelength. Returns (Q_above, Q_below) absorbed by the cell, W/cm2."""
    T = T_C + 273.15
    lam = np.linspace(0.2, 200.0, 400001) * 1e-6                       # m
    Eb = 2*np.pi*H*C**2 / (lam**5 * np.expm1(H*C/(lam*KB*T)))        # W/m2/m, hemispherical
    eps = eps_fn(lam*1e6, T)
    s = 1.0 / area_ratio                                             # A_cell / A_emitter
    x = lambda a: 1.0 / (1.0/a + s*(1.0/eps - 1.0))                  # exchange factor per band
    above = lam*1e6 < lam_g_um
    Q_above = np.trapezoid(np.where(above,  x(a_above)*Eb, 0.0), lam) / 1e4
    Q_below = np.trapezoid(np.where(~above, x(a_below)*Eb, 0.0), lam) / 1e4
    return Q_above, Q_below
```

(`np.trapezoid` needs NumPy ≥ 2.0; use `np.trapz` on older NumPy.)

---

## 7. Basis and limitations (put a short version in docstrings)

- **Cell basis ("moderate"):**
  - sub-bandgap reflectance `R_sub` (input, 0.97–0.995), above-gap absorptance 0.95, IQE 0.98;
  - Voc 70 mV above the radiative limit per junction (record cells sit about 85 mV above);
  - series resistance 15 mΩ·cm², series-connected;
  - bandgaps chosen for maximum efficiency per total absorbed heat at T_design;
  - cell at a 25 °C sink + 0.5 K·cm²/W.
- **Efficiency definition:** η_total = P_el / (P_incident − P_reflected), the same as LaPotin et al. (Nature 2022) and Roy-Layinde et al. (Joule 2024).
- **Temperature trend:** efficiency rises with temperature through a cell-side Carnot-like voltage factor, Voc/ΣEg ≈ 1 − T_cell/T_emitter. Spectral efficiency stays roughly constant with T.
- **Dominant uncertainty:** sub-bandgap reflectance, which is now an input. Going from 98% to 98.5% gains about 1.4–2.0 points of total efficiency (2J), and from 98% to 99% about 3.1–4.6 points.
- **Design-point model:** off-design behavior is fitted only within ±300 °C of T_design.

---

## 8. Report back

When done, summarize:
- files changed;
- how cases and emissivity are selected;
- which surfaces use the new emissivity;
- test results, including the regression result for old cases;
- any place the existing architecture forced a deviation from this spec.
