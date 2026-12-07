# Spec: `2J_SS` cell case, built from Sylvia Spruytte's tandem TPV model and regenerable from her parameters

**Audience:** Claude Code, working in the Tinless Python model (the `thermal` package, system optimizer, notebooks).
**Source model:** Sylvia Spruytte (contractor), tandem TPV efficiency and power-density maps, Dec 2026. Figure-title assumptions: VF = 1, 98% sub-gap reflectance, 10% parasitic (non-generating) above-gap absorption, Voc = Eg/q − 0.2 V at 25 °C, −2 mV/°C per junction, n = 1 diode maximum power point, R_th = 0.5 °C·cm²/W, 25 °C sink.
**Why:** the system optimizer should use the same cell model as the contractor doing the cell work. She may refine her model, so her assumptions live in one parameter file. A generator script turns that file into a lookup table, and the optimizer reads the table. To update, edit the parameter file and rerun the generator. **No refitting by hand.**

The physics in Section 3 was checked against both of her figures: efficiency within reading accuracy (~0.5 pt), max-power bottom gap within 0.01 eV, power contours within ~10 °C, and cell-temperature lines within 0.05 °C. Every test value in Section 8 comes from an independent reference implementation of Section 3.

---

## 0. What to build (summary)

1. **Parameter file** `ss_tandem_params.json` holding her assumptions and the table grid (Section 2).
2. **Physics module** implementing her model exactly (Section 3), with the 2J design rule (Section 4).
3. **Generator script** that builds the lookup table from the parameter file, checks its own interpolation accuracy and writes the table file (Section 5).
4. **New cell case `2J_SS`** in the efficiency model, reading the table (Section 6), with:
   - the bin edge from the design rule;
   - bin absorptances from the parameter file (above-gap 1.0, below-gap 1 − R_sub);
   - efficiency on the above-gap basis, including off-design operation.
5. **Design temperature handling** (Section 7). When the optimizer sets a cell-flux target, solve for the liner design temperature that delivers it.
6. **Optional bottom-gap offset `dEg`**: a lower bottom gap trades efficiency for power density. It is off by default (Section 6.4).
7. **Map-plotting check tool** that redraws her two figures from the current parameters, for visual comparison when she sends updates (Section 9).
8. **Tests** (Section 8).

**Non-goals:**
- Do not change old cases, `2J_opt`, `3J_opt`, the radiation solver, the population/binning method or the inactive/bare-area treatment.
- No 3J case on her assumptions: she has only modeled tandems. Write the physics function for N junctions (no harder), but the design rule, table and case are 2J only.
- Do not compare `2J_SS` against `3J_opt` in the same study without flagging it. They use different loss assumptions; `3J_opt` is on our ~2% in-cell loss basis.

**Relation to the earlier spec** (`tpv_opt_cell_cases_spec.md`, v2): `2J_SS` plugs into the same case registry (`basis="above_gap"`, per-case bin edge and absorptances, `Q_above`/`Q_below` passed separately). If v2 is not implemented yet, implement its Section 4 registry pieces first; its IG210 emissivity and `_opt` cases are not required for this spec.

---

## 1. Discovery first (before editing)

Summarize in your first response:

- Whether the v2 registry exists, and how `2J_opt` gets its `T_design_C`.
- **The optimizer's cell-related design variable:**
  - Is it a cell-flux target (W/cm² of *absorbed* heat), a liner/shield temperature, or both?
  - What area is the flux target per: active cell area, or total stick area?
  - Expect the flux target to be absorbed heat per active area, bounded 5–20 W/cm². Confirm.
- **The liner-to-cell spectral exchange routine:**
  - the function that gives absorbed flux on the cells for a given liner temperature, bin edge and absorptances;
  - whether the liner is axially non-uniform during the plateau.
- **Where active, inactive and bare stick area are handled,** and their current fractions and absorptances (expected 85.5% / 9.5% / 5%).
- **Any multipliers applied after cell efficiency** (e.g. wear or degradation), and where.
- **The current bin absorptances of the default cell** (expected 0.9 above / 0.015 below a 1.24 µm edge).

Stop and ask only if the code contradicts an assumption here in a way that changes the design. Example: the efficiency is not applied to absorbed energy, or the flux target is on electrical output.

---

## 2. Parameter file `ss_tandem_params.json`

```json
{
  "label": "SS_2026-12",
  "source": "Sylvia Spruytte, tandem TPV efficiency and power-density maps, Dec 2026",
  "n_junctions": 2,
  "emitter": "blackbody",
  "view_factor": 1.0,
  "R_sub": 0.98,
  "a_above": 1.0,
  "f_parasitic": 0.10,
  "W_oc_V": 0.200,
  "T_ref_C": 25.0,
  "dVoc_dT_V_per_K": -0.002,
  "n_ideal": 1.0,
  "Rs_ohm_cm2": 0.0,
  "R_th_K_cm2_per_W": 0.5,
  "T_sink_C": 25.0,
  "grid": {
    "T_design_C":   [1300, 2200, 25],
    "dEg_eV":       [-0.40, 0.0, 0.05],
    "dT_emitter_C": [-400, 400, 25]
  }
}
```

Grid entries are `[start, stop, step]`, inclusive of both ends.

How each entry maps to her model, and what was inferred rather than stated:

| Parameter | Value | Meaning | Basis |
|---|---|---|---|
| `R_sub` | 0.98 | fraction of below-gap light reflected back to the liner | her title |
| `a_above` | 1.0 | all above-gap light is absorbed (none reflected) | inferred, see note 1 |
| `f_parasitic` | 0.10 | fraction of absorbed above-gap photons that make no current; the energy stays in the cell as heat | her title |
| `W_oc_V` | 0.200 | Eg/q − Voc per junction at `T_ref_C`, independent of current density | her title |
| `dVoc_dT_V_per_K` | −0.002 | Voc change per K of cell temperature, per junction | her title |
| `n_ideal` | 1.0 | diode ideality factor | her title |
| `Rs_ohm_cm2` | 0.0 | series resistance | not in her title; 0.0 reproduces her figures, see note 2 |
| `R_th`, `T_sink_C` | 0.5, 25 | cell temperature = sink + R_th × cell heat flux | her title |
| `emitter`, `view_factor` | blackbody, 1 | incident spectrum is the hemispherical Planck spectrum at the emitter temperature | her title (VF = 1); blackbody inferred |

1. **`a_above` = 1.0 with `f_parasitic` = 0.10 is the only reading that reproduces her efficiency map.** If the 10% were reflected back to the liner instead (`a_above` = 0.9, `f_parasitic` = 0), her map would read 54.6% at 1650 °C instead of 49.7%. So the 10% is light that enters the cell and is lost as heat: front grid, contact layers, uncollected carriers. It is **not** inactive area between cells.
2. **`Rs` = 0 reproduces both figures.** If she adds series resistance later, set it here.
3. **The emitter spectrum hardly matters for this case.** The table uses her blackbody spectrum, and the optimizer supplies the real graphite spectrum through its own optics. In-band efficiency of the same cells differs by ≤0.02 pt between a blackbody and IG210 graphite at a 1.5 area ratio (test 8.7). Total efficiency differs by ~0.2 pt, but the optimizer computes that from its own `Q_below`.

---

## 3. Physics (her model; implement exactly)

All fluxes are per cm² of cell. Gaps are in eV, ordered top first. Constants are CODATA 2018.

Reference implementation. Port it into the codebase's style, but keep the numerics: a 0.005–8.0 eV linear energy grid with 16,000 points, cumulative trapezoid integration, and bounded maximum-power search. The grid matters at the test tolerances: with 9,000 points the optimum bottom gap moves by 0.0004 eV and eta_inband by 0.01 pt.

```python
import numpy as np
from dataclasses import dataclass
from scipy.optimize import minimize_scalar

KB = 8.617333262e-5; Q = 1.602176634e-19; H = 4.135667696e-15; C = 2.99792458e8
CPH = 2*np.pi/(H**3*C**2)                    # photons / (s m2 eV3), hemispherical
E = np.linspace(0.005, 8.0, 16000)           # eV

@dataclass(frozen=True)
class SSParams:          # field names may follow the JSON keys; defaults = Section 2
    n_junctions: int = 2
    R_sub: float = 0.98
    a_above: float = 1.0
    f_parasitic: float = 0.10
    W_oc: float = 0.200
    T_ref_C: float = 25.0
    dVoc_dT: float = -0.002
    n_ideal: float = 1.0
    Rs: float = 0.0
    R_th: float = 0.5
    T_sink_C: float = 25.0

def spectra(T_e_C):
    """Cumulative photon flux and power from E = 0 (blackbody, VF = 1). Cache by T."""
    T = T_e_C + 273.15
    phi = CPH*E**2/np.expm1(E/(KB*T))/1e4                       # photons / (s cm2 eV)
    cum = lambda y: np.concatenate([[0.0], np.cumsum(0.5*(y[1:] + y[:-1])*np.diff(E))])
    return cum(phi), cum(phi*E*Q)                               # (photons/s/cm2, W/cm2)

def at(c, e):
    return c[-1] if np.isinf(e) else float(np.interp(e, E, c))

def performance(T_e_C, gaps, p=SSParams()):
    F, P = spectra(T_e_C)
    g = np.sort(np.asarray(gaps, float))[::-1]                  # top junction first
    edges = np.concatenate([[np.inf], g])
    Jph = np.array([Q*p.a_above*(1 - p.f_parasitic)*(at(F, edges[i]) - at(F, edges[i+1]))
                    for i in range(len(g))])                    # A/cm2; top absorbs all above its gap
    Q_above = p.a_above*(P[-1] - at(P, g[-1]))                  # all absorbed above-gap power
    Q_below = (1 - p.R_sub)*at(P, g[-1])
    Q_abs = Q_above + Q_below
    Tc = p.T_sink_C
    for _ in range(60):                                         # cell temperature fixed point
        Vt = p.n_ideal*KB*(Tc + 273.15)
        Voc = g - p.W_oc + p.dVoc_dT*(Tc - p.T_ref_C)           # per junction
        J0 = Jph/np.expm1(Voc/Vt)
        negP = lambda J: -J*(np.sum(Vt*np.log1p((Jph - J)/J0)) - J*p.Rs)
        r = minimize_scalar(negP, bounds=(1e-9*Jph.min(), Jph.min()*(1 - 1e-12)),
                            method="bounded", options={"xatol": 1e-11*Jph.min()})
        P_max, J_mp = -r.fun, r.x
        Tc_new = p.T_sink_C + p.R_th*(Q_abs - P_max)
        if abs(Tc_new - Tc) < 1e-7:
            Tc = Tc_new; break
        Tc = Tc_new
    return dict(P_max=P_max, J_mp=J_mp, Jph=Jph, Voc=Voc, Q_above=Q_above, Q_below=Q_below,
                T_cell_C=Tc, eta_total=P_max/Q_abs, eta_inband=P_max/Q_above, gaps=g)
```

Notes:
- **`eta_inband` is P_max / Q_above, where Q_above includes the 10% lost inside the cell.** This is the quantity the table stores and the optimizer multiplies by its own above-gap absorbed energy.
- **Her Voc rule is fixed per junction.** It does not depend on current density or on Planck/radiative-limit terms. Do not "improve" it; match her model.

---

## 4. 2J design rule

A real cell has fixed gaps, chosen for a **design emitter temperature `T_design`**.

```python
def top_gap_for(T_C, Eb, p):
    """Top gap maximizing power (equivalently efficiency: Q_abs depends only on Eb) for bottom gap Eb."""
    r = minimize_scalar(lambda d: -performance(T_C, [Eb + d, Eb], p)["P_max"],
                        bounds=(0.01, 1.5), method="bounded", options={"xatol": 1e-7})
    return Eb + r.x

def Eb_opt(T_d, p):
    """Bottom gap maximizing eta_total at T_d, top gap re-optimized for each trial bottom gap."""
    kT = KB*(T_d + 273.15)
    f = lambda Eb: -performance(T_d, [top_gap_for(T_d, Eb, p), Eb], p)["eta_total"]
    return minimize_scalar(f, bounds=(4*kT, 8*kT), method="bounded", options={"xatol": 1e-6}).x

def cell_gaps(T_d, dEg, p):
    """Cell designed for T_d, with the bottom gap lowered by |dEg| (dEg <= 0) for more power density."""
    Eb = Eb_opt(T_d, p) + dEg
    return top_gap_for(T_d, Eb, p), Eb                          # (top, bottom)
```

- **Total efficiency is flat near the optimum bottom gap, but in-band efficiency and Q_above are not.** Port the search bounds and tolerances as written, and the gaps reproduce to ~1e-4 eV. Tests allow ±0.001 eV.
- **Off-design:** a cell designed for `T_design` and run at another emitter temperature keeps **both** gaps fixed. Her maps re-optimize the top gap at every point, so reading off-design performance along a horizontal line of her figure overstates it. Example, cell designed for 1600 °C: her chart reading gives −1.9 pt at 1450 °C and +1.1 at 1800 °C; the fixed cell gives −3.8 and −2.3.

---

## 5. Generator and table file

Script, e.g. `tools/generate_ss_tandem_table.py`:

```
python tools/generate_ss_tandem_table.py --params ss_tandem_params.json --out data/ss_tandem_2J.npz [--plot-maps]
```

1. **Grid axes, from the parameter file:**
   - `T_design_C`: 1300–2200 °C, 37 values;
   - `dEg_eV`: −0.40 to 0, 9 values;
   - `dT_emitter_C` = T_emitter − T_design: −400 to +400 °C, 33 values.

   **Use the offset, not absolute T_emitter, as the third axis.** Efficiency has a kink at T_emitter = T_design, where the junction that limits the series current switches. With the offset axis that kink always sits on a grid node, so linear interpolation keeps it.
2. **Fill the arrays:**
   - `Eb_opt[T_design]`;
   - `Et[T_design, dEg]` = top gap from `cell_gaps`;
   - `eta_inband[T_design, dEg, dT]` = `performance(T_design + dT, cell_gaps(T_design, dEg))["eta_inband"]`.

   Also store, for reporting and plots only: `eta_total`, `P_max`, `Q_above`, `Q_below` and `T_cell_C` (all for the blackbody spectrum).

   Expect ~11,000 performance calls plus 37 bottom-gap optimizations, about 20 s. The self-check below adds about a minute.
3. **Self-check (must pass, or the script exits non-zero):**
   - at ≥300 random off-grid points (seeded), compare the table interpolation (Section 6.2) with direct `performance` on `cell_gaps(T_design, dEg)`;
   - require max |error in eta_inband| ≤ 0.15 pt and max |error in Eb_opt| ≤ 0.001 eV;
   - print max and RMS errors. A reference build on this grid gave max 0.08 pt and RMS 0.03 pt.
4. **Write the table file:**
   - the `.npz` contains the axes, the arrays above and a `meta` JSON string. `meta` holds the full parameter file, a generator version, the date, the git commit if available and the self-check results;
   - also write `data/ss_tandem_2J_design.csv`, the design-point table (dEg = 0, dT = 0) for a quick human check against Section 8.2.
5. **`--plot-maps`:** run Section 9.

Commit the generated `.npz` so runs don't depend on regenerating.

---

## 6. The `2J_SS` case

### 6.1 Case definition

| Field | Value |
|---|---|
| `name` | `2J_SS` |
| `basis` | `above_gap`: `P_el = eta_inband × Q_above` |
| `bin_edge_um(T_design_C, dEg)` | `1.239841984 / (Eb_opt(T_design_C) + dEg)` |
| `abs_above` | `meta.a_above` (1.0) |
| `abs_below` | `1 − meta.R_sub` (0.02) |
| `efficiency` | table lookup, Section 6.2 |
| table file | default `data/ss_tandem_2J.npz`, overridable, e.g. `get_case("2J_SS", table="data/ss_tandem_2J_v2.npz")` |

Consistency rules (each one prevents a double count or a mismatch):

1. **Above-gap absorptance must be 1.0, not 0.95 (the `_opt` value) or 0.9 (the old default).** Her 10% loss is already inside `eta_inband` as absorbed-but-wasted energy. A lower absorptance would add a reflection on top of it and understate power per cm² by the same fraction.
2. **`R_sub` comes only from the table's `meta`.** The same value must drive `abs_below`, and it is not a runtime input for this case. If a user passes `R_sub` to `2J_SS`, raise an error that says to edit the parameter file and regenerate.
3. **Active area only.** Apply `2J_SS` to the active (cell-covered) area exactly as cases are applied today. Inactive and bare area keep their current treatment. Her 10% is an in-cell loss and does not overlap with them.
4. **No extra cell-temperature correction.** Cell temperature is inside the table, with sink + R_th from the parameter file.
5. **Keep any existing wear or degradation multiplier** applied after efficiency, unchanged.

### 6.2 Lookup

```python
Eb_spline = CubicSpline(T_design_axis, Eb_opt)                                  # bin edge
Et_interp = RegularGridInterpolator((T_design_axis, dEg_axis), Et)               # reporting only
eta_interp = RegularGridInterpolator((T_design_axis, dEg_axis, dT_axis), eta_inband, method="linear")

def eta_inband_SS(T_emitter_C, T_design_C, dEg=0.0):
    dT = T_emitter_C - T_design_C
    return float(eta_interp([T_design_C, dEg, dT])[0])
```

- `T_emitter_C` is the **instantaneous** liner (emitter) temperature, as for `2J_opt`.
- Build the interpolators once per table file and cache them. The optimizer calls this many times.

### 6.3 Outputs

Same as the v2 cases: `P_el`, `Q_cell_heat = Q_above + Q_below − P_el`, `eta_total = P_el/(Q_above + Q_below)` and `eta_inband`. Also report the cell gaps (top, bottom), the bin edge (µm) and the table `label`.

### 6.4 Optional bottom-gap offset `dEg`

- **What it does:** lowering the bottom gap below the efficiency optimum (and re-optimizing the top gap) raises power per cm² at some efficiency cost.

  At 1650 °C in her model:

  | dEg (eV) | 0 | −0.10 | −0.20 | −0.30 | −0.40 |
  |---|---|---|---|---|---|
  | eta_total (%) | 49.7 | 49.0 | 47.0 | 43.8 | 39.1 |
  | P_max (W/cm²) | 5.74 | 7.71 | 9.99 | 12.36 | 14.34 |

- **Case parameter:** `dEg` (eV), default 0.0, valid −0.40 to 0. It is fixed per run, like `T_design`.
- **Optimizer variable:** add `dEg` as an optional variable with bounds [−0.40, 0], **disabled by default** (held at 0). Nate decides when to turn it on.

### 6.5 Validity

| Situation | Behavior |
|---|---|
| `T_design_C` outside the table axis | `ValueError` |
| `dEg` outside the axis | `ValueError` |
| `|T_emitter − T_design|` beyond the axis | warn once per run; clamp the offset to the axis edge |

---

## 7. Design temperature `T_design`

A fixed-gap cell must be designed for the liner temperature at which it spends the discharge: the **regulated plateau**.

- **If the optimizer has a liner/shield temperature setpoint:** `T_design_C` = that setpoint, as in v2.
- **If the optimizer's variable is a cell-flux target (absorbed heat per active area)**, solve for `T_design_C` such that the cell designed for it absorbs exactly the target flux when the liner is at `T_design_C`:

  ```
  find T_d in [T_design axis min, max] such that
      Q_abs_cells(T_liner = T_d, bin_edge_um(T_d, dEg), abs_above, abs_below) = flux_target
  ```

  - Use the code's own liner-to-cell spectral exchange routine (the one the discharge model uses) with a uniform liner temperature.
  - Q_abs rises monotonically with T_d, so use `brentq`.
  - If no root exists in range, mark the design infeasible the same way the optimizer handles other constraint violations.
  - Solve once per design evaluation, before the discharge run. Never update `T_design` from instantaneous liner temperatures during a transient.
  - Report the solved `T_design_C` and, for comparison, the actual plateau liner temperature range from the discharge run.

Expected magnitudes (computed with a two-surface spectral exchange at a 1.5 area ratio; the code's own optics may differ by ~10–20 °C):

| Emitter emissivity | Flux target (W/cm² absorbed) | dEg | T_design (°C) | Bin edge (µm) | P_el (W/cm²) | eta_total (%) |
|---|---|---|---|---|---|---|
| gray 0.679+6e-5·T | 6.28 | 0 | ~1458 | 1.344 | 2.94 | 46.8 |
| gray | 8.0 | 0 | ~1555 | 1.282 | 3.83 | 47.8 |
| gray | 10.0 | 0 | ~1649 | 1.226 | 4.87 | 48.7 |
| gray | 10.0 | −0.20 | ~1370 | 1.819 | 4.29 | 42.9 |
| IG210 | 8.0 | 0 | ~1509 | 1.310 | 3.85 | 48.2 |

**Behavior change vs the old default cell:** the old cell has a fixed 1.24 µm edge, while `2J_SS` designed near 1450–1550 °C has a 1.28–1.34 µm edge. The new cell therefore absorbs more per degree. For the same flux target, the plateau liner temperature will drop by roughly 50–100 °C, and electrical output per cm² will fall versus the flat-55% runs. This is expected, not a bug.

---

## 8. Tests

### 8.1 Physics at fixed gaps (default parameters; no optimization involved)

Tolerances: Q and Jph ±0.1%, P_max ±0.1%, Voc ±1e-4 V, T_cell ±0.01 K, efficiencies ±0.01 pt.

| T_e (°C) | gaps top, bottom (eV) | Q_above | Q_below | Jph top, bottom (A/cm²) | Voc top, bottom (V) | P_max | T_cell (°C) | eta_total (%) | eta_inband (%) |
|---|---|---|---|---|---|---|---|---|---|
| 1650 | 1.17, 1.01 | 10.2550 | 1.34619 | 3.6761, 3.8405 | 0.96414, 0.80414 | 5.7449 | 27.928 | 49.520 | 56.021 |
| 1400 | 1.03, 0.90 | 5.3772 | 0.78121 | 2.2718, 2.1739 | 0.82672, 0.69672 | 2.8791 | 26.640 | 46.751 | 53.543 |
| 2000 | 1.36, 1.18 | 20.8732 | 2.61052 | 6.6310, 6.4312 | 1.14872, 0.96872 | 12.2049 | 30.639 | 51.972 | 58.472 |
| 1650 | 0.98, 0.81 | 20.2037 | 1.14722 | 8.5648, 8.9304 | 0.76867, 0.59867 | 10.0176 | 30.667 | 46.919 | 49.583 |

**Parameter plumbing**, so changed inputs actually propagate: with `f_parasitic` 0.05, `W_oc` 0.25, `dVoc_dT` −0.0018, `n_ideal` 1.1, `Rs` 0.01, `R_th` 0.6, `T_sink_C` 30, `R_sub` 0.985, `a_above` 0.97, at 1650 °C and gaps 1.17/1.01:

| Q_above | Q_below | Jph | Voc | P_max | T_cell | eta_total | eta_inband |
|---|---|---|---|---|---|---|---|
| 9.9473 | 1.00965 | 3.7639, 3.9323 | 0.90482, 0.74482 | 5.2380 | 33.431 | 47.805 | 52.657 |

With the same variant parameters, the 1650 °C design is Eb 1.1147, Et 1.2669, eta_total 48.851%, P_max 3.8200 (gaps ±0.001 eV, eta_total ±0.02 pt, P ±0.5%).

### 8.2 Design rule (default parameters, dEg = 0, run at T_design)

Tolerances: gaps ±0.001 eV, eta_total ±0.02 pt, eta_inband ±0.05 pt, P_max / Q_above / Q_below ±0.5%. eta_inband and Q_above move with the bottom gap (~28 pt/eV and ~0.4% per meV) while eta_total barely does. If those two fail but eta_total passes, compare the bottom gap first.

| T_design (°C) | Et | Eb | bin edge (µm) | eta_total (%) | eta_inband (%) | P_max | Q_above | Q_below | T_cell |
|---|---|---|---|---|---|---|---|---|---|
| 1300 | 0.9763 | 0.8493 | 1.4599 | 45.984 | 52.769 | 2.1874 | 4.1452 | 0.6117 | 26.285 |
| 1400 | 1.0306 | 0.8954 | 1.3848 | 47.198 | 53.904 | 2.9554 | 5.4827 | 0.7791 | 26.653 |
| 1500 | 1.0854 | 0.9418 | 1.3164 | 48.286 | 54.934 | 3.9054 | 7.1093 | 0.9789 | 27.091 |
| 1600 | 1.1402 | 0.9883 | 1.2546 | 49.264 | 55.857 | 5.0696 | 9.0760 | 1.2146 | 27.611 |
| 1650 | 1.1677 | 1.0117 | 1.2255 | 49.716 | 56.289 | 5.7371 | 10.1922 | 1.3474 | 27.901 |
| 1700 | 1.1954 | 1.0353 | 1.1976 | 50.145 | 56.702 | 6.4657 | 11.4029 | 1.4910 | 28.214 |
| 1800 | 1.2511 | 1.0826 | 1.1452 | 50.940 | 57.471 | 8.1234 | 14.1347 | 1.8122 | 28.912 |
| 1900 | 1.3069 | 1.1302 | 1.0970 | 51.658 | 58.169 | 10.0740 | 17.3184 | 2.1829 | 29.714 |
| 2000 | 1.3631 | 1.1782 | 1.0523 | 52.306 | 58.806 | 12.3422 | 20.9881 | 2.6082 | 30.627 |
| 2100 | 1.4203 | 1.2272 | 1.0103 | 52.890 | 59.400 | 14.9327 | 25.1391 | 3.0942 | 31.650 |

### 8.3 Off-design (physics, gaps fixed at 1.1402 / 0.9883 eV = the 1600 °C design)

Tolerance ±0.01 pt; P ±0.1%. These use the rounded gaps as given, so no optimization is involved.

| T_emitter (°C) | 1300 | 1400 | 1500 | 1550 | 1600 | 1650 | 1700 | 1800 | 1900 |
|---|---|---|---|---|---|---|---|---|---|
| eta_total (%) | 39.055 | 43.521 | 47.060 | 48.408 | 49.264 | 49.275 | 48.719 | 46.996 | 44.920 |
| eta_inband (%) | 50.733 | 53.153 | 55.044 | 55.679 | 55.858 | 55.187 | 53.987 | 51.184 | 48.274 |
| P_max (W/cm²) | 1.1045 | 1.9577 | 3.2537 | 4.0989 | 5.0691 | 6.1160 | 7.2429 | 9.8271 | 12.8969 |

### 8.4 Bottom-gap offset (design rule, run at T_design)

Tolerances as in 8.2.

| T_design | dEg | Et | Eb | eta_total (%) | eta_inband (%) | P_max |
|---|---|---|---|---|---|---|
| 1650 | 0.00 | 1.1677 | 1.0117 | 49.716 | 56.289 | 5.7371 |
| 1650 | −0.05 | 1.1200 | 0.9617 | 49.543 | 54.865 | 6.6787 |
| 1650 | −0.10 | 1.0725 | 0.9117 | 49.034 | 53.311 | 7.7120 |
| 1650 | −0.20 | 0.9786 | 0.8117 | 47.044 | 49.734 | 9.9941 |
| 1650 | −0.30 | 0.8864 | 0.7117 | 43.760 | 45.378 | 12.3553 |
| 1650 | −0.40 | 0.7971 | 0.6117 | 39.104 | 40.015 | 14.3401 |
| 1550 | 0.00 | 1.1128 | 0.9651 | 48.788 | 55.410 | 4.4581 |
| 1550 | −0.10 | 1.0177 | 0.8651 | 48.036 | 52.242 | 6.0859 |
| 1550 | −0.20 | 0.9238 | 0.7651 | 45.848 | 48.419 | 7.9741 |
| 1550 | −0.30 | 0.8319 | 0.6651 | 42.247 | 43.740 | 9.9035 |

### 8.5 Case API on the generated table (default parameters)

| T_design | dEg | T_emitter | expected eta_inband (%) | tol | bin edge (µm) |
|---|---|---|---|---|---|
| 1600 | 0 | 1600 | 55.857 | 0.05 | 1.2546 |
| 1600 | 0 | 1700 | 53.983 | 0.05 | 1.2546 |
| 1650 | −0.20 | 1650 | 49.734 | 0.05 | 1.5275 |
| 1612.5 | −0.125 | 1650.0 | 51.647 | 0.15 | 1.4264 |
| 1537.0 | 0 | 1477.0 | 54.994 | 0.15 | 1.2927 |
| 1845.0 | −0.23 | 1965.0 | 48.500 | 0.15 | 1.4184 |

- Bin-edge tolerance: ±0.003 µm.
- Also assert:
  - `abs_above == 1.0` and `abs_below == 0.02` for this table;
  - passing `R_sub` raises;
  - `P_el + Q_cell_heat == Q_above + Q_below`;
  - the generator's self-check passed (read it from `meta`).

### 8.6 Check against her figures (run only when the parameter file equals the Dec 2026 defaults; skip otherwise)

These points use **her figures' convention: the top gap is re-optimized at each point** (`top_gap_for(T, Eb)`). Assert against the rebuilt values (efficiency ±0.05 pt, gaps ±0.003 eV, temperatures ±3 °C, T_cell ±0.05 K). The figure readings are listed for reference only.

| Check | Rebuilt value | Read from her figure |
|---|---|---|
| eta_total at (1400 °C, Eb 0.90) | 47.20% | ~47 |
| eta_total at (1650 °C, Eb 1.02) | 49.71% | ~49.5 |
| eta_total at (2000 °C, Eb 1.18) | 52.31% | ~52.5 |
| eta_total at (1600 °C, Eb 0.60) | 38.81% | ~39 |
| eta_total at (1400 °C, Eb 1.20) | 38.07% | ~38.5 |
| eta_total at (1600 °C, Eb 0.75) | 45.31% | on the 45% contour |
| max-power bottom gap at 1400 / 1600 / 1800 / 2000 °C | 0.451 / 0.496 / 0.549 / 0.608 eV | 0.46 / 0.50 / 0.55 / 0.61 |
| max P_max at 2000 °C | 31.66 W/cm² | ~32 (colorbar top) |
| lowest T where max P_max reaches 15 / 20 / 25 W/cm² | 1644 / 1771 / 1878 °C | ~1645 / ~1760 / ~1885 |
| T_cell at (1400, 0.61) / (2000, 1.22) / (1600, 0.60) | 29.97 / 30.05 / 34.99 °C | 30 / 30 / 35 °C lines |

"Max power" means maximizing P_max over both gaps at that temperature.

### 8.7 Emitter independence (optional; needs the v2 Section 6 reference helper)

For the 8.2 design cells:
- run the v2 two-surface helper with the IG210 emitter at a 1.5 area ratio, `a_above` = 1.0 and `a_below` = 0.02;
- compute P_max with Section 3's diode and temperature model from those Q's, with photocurrent from the same exchange factor;
- assert eta_inband matches the blackbody value within 0.05 pt.

Reference values (IG210, AR 1.5): 1400 °C 53.90%, 1650 °C 56.30%, 2000 °C 58.83%.

### 8.8 Regression

Old cases, `2J_opt` and `3J_opt` produce identical outputs before and after (exact, or ≤1e-12 relative).

### 8.9 End-to-end smoke test

Run one optimizer design evaluation with `2J_SS` at the current baseline design (flux target ~6.3 W/cm², gray emissivity). Report:
- solved `T_design_C` (expect ~1440–1480 °C);
- bin edge;
- plateau and start-of-discharge eta_inband and eta_total;
- P_el per active area;
- the electricity line on the power plot.

Then repeat with `dEg` = −0.1 and report the same.

---

## 9. Map-plotting check tool

`--plot-maps` (or a separate function) redraws her two figures from the current parameter file, for side-by-side comparison when she sends a revision:

- **Axes:** x = emitter temperature 1400–2000 °C (20 °C steps); y = bottom gap 0.40–1.40 eV (0.01 eV steps); top gap re-optimized at each point (her convention).
- **Efficiency map:**
  - filled contours of eta_total (%), with labelled lines at 20, 30, 35, 40, 45, 48, 50 and 52%;
  - overlay the max-efficiency bottom gap line.
- **Power map:**
  - filled contours of P_max (W/cm²), with labelled lines at 1, 2, 4, 6, 8, 10, 12, 15, 20, 25 and 30;
  - dashed T_cell lines at 30–60 °C in 5 °C steps;
  - overlay the max-power bottom gap line.
- Put the parameter values in each title in her wording, and write PNGs next to the table file.

Each map point needs a 1-D top-gap search; at the grid above that is ~3,000 points and a few minutes per map. Use a coarser grid if runtime matters.

---

## 10. Updating when she revises her model

1. Edit `ss_tandem_params.json` (new `label`, changed parameters). If she adds a mechanism that is not a parameter here (e.g. current-dependent Voc or luminescent coupling), stop and ask Nate before changing Section 3.
2. Run the generator with `--plot-maps` to a new file name, and compare the maps to her new figures by eye.
3. Point the `2J_SS` case at the new table (config or `table=` argument) and rerun.
4. Section 8.6 skips automatically for non-default parameters. Sections 8.1–8.5 keep testing the physics with the default parameter set, so keep a copy of the Dec 2026 parameter file as `tests/ss_tandem_params_2026-12.json`.

---

## 11. Report back

When done, summarize:
- files added or changed;
- how `2J_SS`, its table and `dEg` are selected;
- how `T_design` is now set (and the solved value for the baseline design);
- generator self-check results and runtime;
- all test results, including regression;
- the smoke-test numbers;
- any place the architecture forced a deviation from this spec.
