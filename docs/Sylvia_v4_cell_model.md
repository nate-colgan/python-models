# Sylvia Spruytte's v4 tandem TPV cell model

This note records Sylvia's v4 cell model as she described it. Everything below comes from her own note, figures and answers. Nothing here is a proposed change or an outside assessment.

## Sources

1. Her note to Nate with the v4 update (Dec 9, 2026), quoted in full below.
2. Her two v4 figures, "Tandem TPV efficiency (v4)" and "Tandem TPV power density (v4)". The parameter list comes from the figure subtitles.
3. Her answers to Nate's follow-up questions (Dec 10, 2026), quoted in full below.
4. For comparison only: the subtitles of her previous-version figures (Dec 7), and her slides "Achievable power density" (Aug 30, 2026), which hold the NREL extrapolation her note refers to.

## Her note (Dec 9, 2026)

> In the meantime, I did work to improve the Claude model. As mentioned the offset in Claude predicted power (5 W/Cm^2) and power expected based on extrapolation the NREL paper (2.8 W/cm^2) was a little too big for my liking.
> The items that caused the offset were:
> 1) NREL paper has lower power because W emitters with emissivity around .6. The previous version of the model I shared had an emissivity of 1 (black body). The latest model assumes grey body emitter with emissivity of .88 per discussion in Tuesday's meeting.
> 2) The voltage loss per junctions was too optimistic. I have updated the model and The voltage loss is now 0.3 V per junction, so Voc = Eg/q − 0.3 V at 25 °C. The −2 mV/°C temperature coefficient is still applied.
> 3) FF is fixed at 0.85, and electrical power out is Jsc × Voc × FF.
> Updated graphs are linked below.
>
> Following your priorities, the highest efficiency with an emitter temperature of 1600C and emissivity of .88 is around 41% with a bottom-cell bandgap of .around 9 eV with an expected power out of 3-4 W/cm^2.

"Around 9 eV" reads as 0.9 eV, which matches her efficiency figure at 1600 °C.

## Model inputs (v4)

| Parameter | v4 value | Where she states it |
|---|---|---|
| Cell | Two-junction (tandem) TPV cell | Figure titles |
| Emitter | Gray body, emissivity 0.88 | Note item 1; figure subtitles |
| View factor, emitter to cell | 1 | Figure subtitles |
| Above-gap reflection / shading | 10 % | Figure subtitles |
| Parasitic above-gap absorption | 10 % | Figure subtitles |
| Effective sub-gap reflectance | 98 % (2 % absorbed) | Figure subtitles |
| Open-circuit voltage | Voc = Eg/q − 0.3 V per junction, at 25 °C | Note item 2; figure subtitles |
| Voc temperature coefficient | −2 mV/°C per junction | Note item 2; figure subtitles |
| Fill factor | Fixed at 0.85 | Note item 3; figure subtitles |
| Electrical power out | P = Jsc × Voc × FF | Note item 3; power-figure color-bar label |
| Cell thermal resistance | 0.5 °C·cm²/W | Figure subtitles |
| Heat sink temperature | 25 °C | Figure subtitles |
| Efficiency | P_out / P_abs | Efficiency-figure color-bar label |

Her figure subtitle reads in full: "Gray emitter ε=0.88, VF=1, above-gap refl./shading 10%, parasitic above-gap abs. 10%, eff. sub-gap refl. 98% (2% absorbed), Voc=Eg/q−0.3 V @25 °C, FF=0.85, −2 mV/°C/junction, Rth=0.5 °C·cm²/W, sink 25 °C".

## What changed from her previous version

The previous-version figures (Dec 7) were titled "Tandem TPV efficiency" and "Tandem TPV power density". Their subtitles read: "VF=1, 98% sub-gap refl., 10% parasitic (non-generating) above-gap absorption, Voc=Eg/q−0.2 V @25 °C, −2 mV/°C/junction, n=1 diode MPP (FF included), Rth=0.5 °C·cm²/W, sink 25 °C".

| Item | Previous version | v4 | Her stated reason |
|---|---|---|---|
| Emitter | Blackbody (emissivity 1), VF = 1 | Gray, emissivity 0.88, VF = 1 | The NREL paper's tungsten emitters have emissivity around 0.6; 0.88 per Tuesday's meeting |
| Voltage loss | Voc = Eg/q − 0.2 V per junction | Voc = Eg/q − 0.3 V per junction | 0.2 V was too optimistic. Dec 10: 0.3 V gives a better match to LaPotin (state of the art) |
| Fill factor | From an n = 1 diode at the maximum power point | Fixed at 0.85, P = Jsc × Voc × FF | Listed as a change; no reason given |
| Above-gap reflection / shading | Not in the subtitle | 10 % | Not among the changes in her note; appears in the v4 subtitles |

Unchanged:
- view factor 1
- 98 % sub-gap reflectance
- 10 % parasitic above-gap absorption
- −2 mV/°C per junction
- 0.5 °C·cm²/W to a 25 °C sink

### Why she made the update

She judged the gap between the model's predicted power (5 W/cm²) and her extrapolation of the NREL paper (2.8 W/cm²) too large. The 2.8 W/cm² comes from her Aug 30 slide "Extrapolation of NREL tandem cells to 1650 ºC (with VF = 1, sub-bandgap reflectivity of 98%, and thermal resistivity 0.5 ºC/W/cm2)":

| Case | 1.2–1.4 eV tandem: Jsc (A/cm²) | Pmax (W/cm²) | 1.0–1.2 eV tandem: Jsc (A/cm²) | Pmax (W/cm²) |
|---|---|---|---|---|
| VF = 0.1, T = 2400 °C | 1.5 | 2.4 | 1.9 | 2.51 |
| VF = 1, T = 2400 °C | 15 | 22 | 19 | 23 |
| VF = 1, T = 1650 °C | 0.9 | 1.6 | 2.1 | 2.8 |

## Results she reported

**Headline (her note):** 1600 °C emitter, emissivity 0.88:
- highest efficiency around 41 %
- bottom-cell bandgap around 0.9 eV
- expected power out 3–4 W/cm²

"Following your priorities" in her note refers to optimizing for efficiency rather than power.

**Efficiency figure.**
- Axes: bottom-cell bandgap (0.4–1.4 eV) against emitter temperature (1400–2000 °C).
- Contours run from 20 % to 44 %.
- A black line marks the bottom gap with the highest efficiency at each temperature.
- Read from the figure: that line rises from about 0.87 eV at 1400 °C to about 1.14 eV at 2000 °C, and the 44 % contour is reached only near 2000 °C.

**Power-density figure.**
- Same axes.
- Contours run from 0.5 to 20 W/cm², with the color scale reaching about 22 W/cm².
- Red dashed lines are cell-temperature contours from 30 to 60 °C.
- A black line marks the bottom gap with the highest power.
- Read from the figure: that line rises from about 0.48 eV at 1400 °C to about 0.61 eV at 2000 °C.

## Her answers to follow-up questions (Dec 10, 2026)

Nate's question:

> Can you clarify, is the 0.3 V per junction voltage loss the current state-of-the-art or is it a best-case assumption of where the cell development can get to in say 5-10 years? Same question with the 10% parasitic absorption and above-gap shading?

Her answers:

> I had originally assumed .2 V per junction and that resulted in a poor match (although the bigger offset was probably caused by the emissivity offset). For the LaPotin paper(state of the art) a better match is obtained with 0.3 V per junction. I think in practice there is some voltage drop over the TJ, .15 V would be great for that and then the .2V per junction would be a very close match. In the 1.0/1.2 eV, the TJ is grown with Sb and that is a material that most growers avoid because of quality issues. But for the 1.0/1.2 EV tandem cell the Sb is required to minimize absorption. The big driver however is the emitter temperature.

> Just realized I did not answer the 10% parasitic absorption. I believe that is unavoidable. Things that contribute to that are free carrier absorption, absorption from doping (impurity), absorption due to disruptions in perfect ordering when you work with ternaries, lattice mismatch dislocations... As examples : in order to get the TPV to conduct electricity from where the carriers are generated to where the contacts are we need free carriers and doping, to get the right bandgap we need ternaries and quarternaries sometimes not lattice matched to the substrate, shading from front metal but If you don't have a dense enough front metal you have to much resistance and FF loss to get the carriers out.

In short:

- **Voltage loss (0.3 V per junction).** Chosen because it matches the LaPotin paper, which she calls state of the art, better than 0.2 V did. She thinks most of the earlier mismatch came from the emissivity. She expects some voltage drop over the tunnel junction (TJ) in practice: with 0.15 V for that, 0.2 V per junction would be a very close match.
- **Tunnel junction in a 1.0/1.2 eV tandem.** It is grown with antimony (Sb). Most growers avoid Sb because of quality issues, but it is needed to minimize absorption.
- **Main driver.** In her view, emitter temperature is the big driver.
- **Parasitic absorption (10 %).** She believes it is unavoidable. Contributors she lists:
  - free-carrier absorption
  - absorption from doping and impurities
  - disorder in ternary alloys
  - dislocations from lattice mismatch
- **Why these losses come with the cell.** Carriers need free carriers and doping to reach the contacts. The right bandgaps need ternary and quaternary alloys that are sometimes not lattice-matched to the substrate. Front metal shades the cell, but too little of it costs resistance and fill factor.

## Not specified in her description

These points are not stated in her note, figures or answers:

- how the top-cell bandgap is chosen for each bottom-cell bandgap (the figures plot the bottom gap only)
- whether above-gap light that is reflected or shaded returns to the emitter, and how the 10 % splits between reflection and front-metal shading
- exactly which absorbed powers make up P_abs in the efficiency
- series resistance, and any dependence of Voc or fill factor on current
