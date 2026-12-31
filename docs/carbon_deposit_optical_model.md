# Carbon deposit effect on TPV cells and gold surfaces: model change for the system optimizer

## Summary

The optimizer currently treats a carbon deposit on the cells as a linear light blocker that is fully opaque at 10 nm. Replace this with fits to thin-film optics calculations. The fits say a deposit is a weak absorber:

- **At 1 nm**, it absorbs about 2% of the above-bandgap light and lowers the cell's sub-bandgap reflectance by about 2 points.
- **At 10 nm**, those figures are about 19% and 17 points. It is nowhere near opaque.

**Where the absorbed light goes.** Light absorbed in the deposit becomes heat in the cell. Most of the efficiency loss comes from the sub-bandgap side: light that the cell's back reflector should send back to the emitter is absorbed instead. The old model was 5–9× too harsh per nm below ~5 nm, and far too harsh above that. If the old code only reduced the flux reaching the cell, it also missed this heat.

**Gold-coated parts.** The same deposit raises the absorptance (emissivity) of gold surfaces such as the gas directors. A fit is given for that too.

## Definitions

- **Deposit thickness d (nm).** The thickness of a uniform film of density 2.0 g/cm³ holding the same mass of carbon, so 1 nm = 200 ng/cm².
  - Check what density the deposition code uses to convert deposited mass to thickness. If it uses a different density ρ, convert with d = d_model × ρ / 2.0.
- **Above-gap and below-gap bins.** The existing spectral bins, split at the bottom-junction bandgap wavelength λ_g.
- **R_sub.** The cell's sub-bandgap (back-reflector) reflectance, an existing model input (default 98%). The clean below-gap absorptance is 1 − R_sub.
- **Q_above and Q_below.** Power absorbed by the active cell area in each bin, from the existing optics.
- **η_inband.** The existing in-band conversion efficiency; currently P_el = η_inband · Q_above.

## Cell model change (active cell area)

Two saturating functions of d:

    ΔA_below(d) = A_s · (1 − exp(−d / d_s))    increase in below-gap absorptance (= drop in R_sub)
    f_dep(d)    = A_i · (1 − exp(−d / d_i))    fraction of absorbed above-gap light taken by the deposit

### Constants

The constants depend on the emitter temperature and on whether the cell has an anti-reflection coating. Use the anti-reflection-coated values unless told otherwise.

| Emitter temperature | Cell front | A_s | d_s (nm) | A_i | d_i (nm) |
|---|---|---|---|---|---|
| 1600 °C | Anti-reflection coated | 0.549 | 29.0 | 0.774 | 35.3 |
| 2000 °C | Anti-reflection coated | 0.563 | 27.4 | 0.764 | 34.5 |
| 2400 °C | Anti-reflection coated | 0.573 | 26.4 | 0.755 | 34.1 |
| 1600 °C | Uncoated | 0.398 | 32.3 | 0.750 | 73.1 |
| 2000 °C | Uncoated | 0.405 | 31.5 | 0.757 | 72.8 |
| 2400 °C | Uncoated | 0.410 | 31.0 | 0.765 | 72.6 |

- Interpolate linearly in emitter temperature, and clamp to the end values outside 1600–2400 °C.
- The fits match the transfer-matrix results to within 0.004 (absolute) for d = 0–50 nm.

### How to apply

1. **Below-gap bin absorptance:** a_below = min(1, (1 − R_sub) + ΔA_below(d)).
2. **Above-gap bin absorptance:** unchanged. The light is still absorbed, but some of it in the deposit instead of the semiconductor.
3. **Electrical output:** P_el = η_inband · Q_above · (1 − f_dep(d)).
4. **Cell heat:** Q_above + Q_below − P_el. Everything the deposit absorbs ends up as cell heat. This must feed the cell temperature and the coolant load.
5. **Efficiency:** keep the existing definition, P_el / (Q_above + Q_below).
6. **Remove the old factor:** delete the linear blockage factor (1 − d / 10 nm) everywhere it is applied, including anywhere it scales the incident flux or the output power.

### Bandgap adjustment (optional)

The constants above assume λ_g = 1.3 µm (about 0.95 eV). For a different bin edge, multiply A_s and A_i by these factors, interpolating linearly in λ_g:

| λ_g | Multiplier on A_s | Multiplier on A_i |
|---|---|---|
| 1.0 µm | 1.18 | 1.09 |
| 1.3 µm | 1.00 | 1.00 |
| 1.6 µm | 0.85 | 0.86 |

### Tandem cells (optional)

The deposit absorbs a little more at short wavelengths: about 2.4% per nm across 0.4–1.0 µm, against 2.1% per nm across 1.0–1.3 µm.

- If the model tracks each junction's current separately, apply the loss band by band.
- In a series-connected tandem, the current follows the junction that loses the most. Using f_dep × 1.1 approximates this.
- Otherwise ignore it.

## Gold surfaces (gas directors and other gold-coated parts)

Increase in hemispherical emissivity:

    Δε_gold(d) = a · d + b · d²       (d in nm, valid 0–30 nm)

| Emitter temperature | Clean evaporated gold ε | a (per nm) | b (per nm²) |
|---|---|---|---|
| 1600 °C | 0.0138 | 0.00128 | 2.94e-5 |
| 2000 °C | 0.0158 | 0.00186 | 4.14e-5 |
| 2400 °C | 0.0207 | 0.00255 | 5.23e-5 |

- Interpolate a and b linearly in emitter temperature.
- Add Δε_gold to the gold emissivity input already in the model.
- Plated gold starts higher than the clean evaporated values shown here. The increase from the deposit is what this fit gives.

## Optional sensitivity setting

Add a multiplier on d, default 1.0, for bear/bull sensitivity runs. The constants are for amorphous carbon. Graphite-like carbon absorbs about 4× more per nm, so a multiplier of 4 roughly bounds that case.

Scaling d is an approximation for graphite-like carbon, because its curve saturates differently. It is good enough for a sensitivity bound. The MTR deposition test is intended to set the real value.

## Check values

Anti-reflection-coated cell, 2000 °C emitter, λ_g = 1.3 µm, multiplier 1.0:

| d (nm) | ΔA_below | f_dep | Δε_gold |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 0.1 | 0.0021 | 0.0022 | 0.0002 |
| 1 | 0.0202 | 0.0218 | 0.0019 |
| 10 | 0.172 | 0.192 | 0.0227 |
| 50 | 0.472 | 0.585 | outside fit range |

**Tests to include:**
- d = 0 must reproduce the current clean results exactly.
- ΔA_below, f_dep and Δε_gold must all increase monotonically with d.
- a_below must never exceed 1.

**End-to-end plausibility check:** with R_sub = 98% and an emitter near 2000 °C, efficiency should fall by roughly 1 point for each 0.1–0.25 nm over the first nanometer, or about 3–10 points at 1 nm. A result of a few hundredths of a point per nm, or tens of points, means the change was wired in wrong.

## Basis and limits

- **Method.** Transfer-matrix thin-film optics, averaged over all incidence angles and both polarizations, weighted by a blackbody spectrum at the emitter temperature.
- **Optical data** come from the refractiveindex.info database:
  - amorphous carbon: Hagemann, evaporated carbon;
  - gold: Olmon, evaporated gold.
- **Cell stack.**
  - Carbon on a single-layer anti-reflection coating (index 1.9, 145 nm) over a semiconductor of index 3.5.
  - The back reflector is set so the clean sub-bandgap reflectance is 98%.
  - A real cell stack will land somewhere between the coated and uncoated rows.
- **Uniform film.** The deposit is treated as a uniform film. Below about 0.3 nm it is really scattered clusters, which absorb up to about 2× less per unit mass. The fits may therefore overstate the loss slightly at the smallest thicknesses.
- **Not covered:** uneven deposits, and the deposit on inactive (non-cell) area.

## Questions to confirm with Nate

1. **Gold emissivity input.** The gas directors use a fixed emissivity of 0.1 in the Nov 2026 shade deck, against 0.014–0.021 for clean gold here. Keep 0.1, or switch to the clean value plus Δε_gold?
2. **Inactive area.** What is the inactive cell area (wire bonds, busbars) made of? If it is gold or another metal, should the gold fit apply to it?
3. **Gas director deposit.** Should the gas directors get the same deposit thickness as the cells, or does the deposition model give them their own value?
