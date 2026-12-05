# Gold nanoshells vs nanorods per gram of gold at 808 nm

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24867706.svg)](https://doi.org/10.5281/zenodo.24867706)

*Mie theory, a discrete-dipole solver, Monte Carlo light transport and a bioheat model, written from scratch and
validated; used to rank gold nanoparticles by heat per gram of gold, to test the ranking against commercial batches,
and to compare it with a published in vivo experiment.*

**Author:** Liia Gabdulkhakova · **Preprint:** [`paper/main.pdf`](paper/main.pdf) · **Interactive model:** [liia-gabdulkhakova.github.io/photothermal-nanoshells/web](https://liia-gabdulkhakova.github.io/photothermal-nanoshells/web/)

Developed locally and uploaded to GitHub in December 2026.

## The question

Photothermal therapy heats a tumour loaded with gold nanoparticles using near-infrared light (650–900 nm penetrates
tissue best). How much gold reaches a tumour is limited, so the number that matters is **absorption at the laser line
per gram of gold**. Here particles are ranked by this measure, and the ranking is tested against commercial batches
and one in vivo study.

## Previous work and what is new here

Absorption and scattering of gold spheres, nanoshells and nanorods were compared by Jain et al. (2006) with
DDA and Mie theory; Cole et al. (2009) measured photothermal transduction efficiencies of nanoshells and nanorods and
found them within a factor of 3 of each other; Kessentini & Barchiesi (2012) optimised nanorods, nanoshells and
hollow spheres numerically; Mackey et al. (2014) looked for the most effective rod size; Skinner et al. (2025) used a
photothermal mass conversion efficiency to benchmark nanoshells, rods and stars and modelled heating at depth.
Surface damping in thin shells was treated by Westcott et al. (2002) and for arbitrary shapes by Coronado & Schatz
(2003), whose effective length L_eff = 4V/S is used here.

This repository puts these pieces into one chain and adds three things: (i) the comparison is per gram of gold with
surface damping, three gold data sets (Johnson & Christy 1972, Olmon et al. 2012, McPeak et al. 2015) and realistic
size spread; (ii) the ideal model is confronted with certificates of commercial nanoshell batches (inverse problem);
(iii) the in vivo experiment of Hirsch et al. (2003) is modelled from light transport to temperature, with tissue
absorption fixed by the control animals.

## Main results

![comparison](figures/fig4_comparison.png)

1. **Best nanoshell** (continuous shell ≥ 7 nm): silica core 90 nm + gold shell 7 nm, **10.8 m²/g** at 808 nm
   (9.8 / 10.8 / 10.4 m²/g for surface-damping constant A = 0 / 1 / 2: damping lowers the peak but broadens it towards
   808 nm and raises the absorbed share, so the value is highest near A = 1), resonance at 805 nm, 52 % of extinction absorbed. This is
   2.7× the classic 110/10 nm design of Hirsch et al. (2003, 4.0 m²/g), which loses 70 % of its extinction to scattering.
2. **Best nanorods** (random orientation): 15 × 57 nm, **17.7 m²/g** (DDA; lattice 1.25 / 1.0 / 0.75 nm gives
   16.4 / 17.7 / 18.1 m²/g); an independent spheroid model gives 19.5 m²/g. Rods need aspect ratio 3.7–3.8 for 808 nm,
   as in experiments. Diameters 10–20 nm are all within 15 % of the best.
3. **With realistic size spread the gap narrows**: rods ≈ 11.5 m²/g (sharp resonance, 10 % aspect-ratio spread),
   nanoshells 8.5 m²/g. Gold spheres: 0.17 m²/g, about 60× worse than the best shell at 808 nm (they absorb at 520–550 nm).
4. **Real nanoshells are worse than ideal ones.** Certificates of commercial batches (TEM, peak, OD, ICP-MS gold)
   can only be reproduced with gold shells 4.7–6.6 nm *thinner* than TEM shows, and only **53–68 % of the gold is
   optically effective**. The two values come from the two batches whose certificates give a mass extinction; the
   third batch (JMW2297) has no such number and gives only the shell thickness. This puts real nanoshells
   (≈ 4.5–5.8 m²/g) at less than half the rods.
5. **In vivo experiment of Hirsch et al.: the model reaches the mean, not the hottest mice.** The control mice (no
   particles) fix tissue absorption (μa ≈ 0.10 cm⁻¹); with it, the mean measured rise of 37 °C needs ≳ 6×10⁹ nanoshells/mL.
   Above ~10¹⁰ mL⁻¹ the predicted rise saturates at 35–36 °C, because the loaded tumour shields itself. The individual
   mice ranged from 28 to 60 °C (Hirsch et al., Table 1); the two hottest (45 and 60 °C) are beyond what the model can
   reach, which points to local particle accumulation or tissue parameters outside the calibrated range.
6. **Uncertainty analysis: rods stay ahead in all 2000 draws.** In 2000 random draws over ten uncertain inputs and the three gold data
   sets, rods beat real nanoshells in every draw (by 2.5×, 90 % range 1.8–4.1×) and ideal nanoshells in 99 % of draws.
   Each gold data set alone gives the same picture (rods/real shells 2.4×, 2.6×, 2.6×). The *dose* depends on the
   tissue (tumour size, light attenuation, perfusion); the *ranking* depends on surface damping, rod size spread and
   the active gold fraction. The comparison is not fully symmetric: nanoshells are penalised by the measured active
   gold fraction of real batches, while rods get only an aspect-ratio spread. Surfactant (CTAB) layers, spherical
   by-products and rod-batch certificates are not modelled; they would lower the rod values too.
7. **Pulsed light: damage below the skin limit.** Under 5 ns pulses a particle-heating model (heat
   capacity, Au–water interface conductance, conduction into water; latent heat added to get the full-melting
   fluence) puts a 16 × 58 nm rod at ≈ 800 °C (660–1100 °C over
   the conductance range) at the measured reshaping onset of 13.8 mJ/cm²; its predicted melting onset, 18 mJ/cm²,
   lies between the measured onset and the 50 % reshaping fluence (23 mJ/cm²). The gold-efficient thin 90/7 shell
   would start to melt at ≈ 14 mJ/cm², below the 31.7 mJ/cm² skin limit; a thicker commercial shell (120/11.9 nm)
   survives to ≈ 40 mJ/cm². These thresholds are upper estimates of the heating: if absorption in the particle were
   3× weaker, every threshold would move 3× higher (90/7 shell: 41 mJ/cm²). Under continuous light particles stay
   within ≈ 1 mK of their surroundings.

![uncertainty](figures/fig8_uncertainty.png)
![stability](figures/fig9_stability.png)

## What is in the repository

| part | method | file |
|---|---|---|
| gold optics | Johnson & Christy (1972), Olmon et al. (2012), McPeak et al. (2015) + surface-scattering damping A·v_F/L_eff, L_eff = 4V/S (Coronado & Schatz 2003) | `mie/gold.py`, `data/` |
| spheres, nanoshells | Mie / Aden–Kerker coated sphere | `mie/core.py` |
| nanorods; independent check | discrete dipole approximation, LDR polarisability, FFT + GMRES | `mie/dda.py` |
| nanorods, analytic check | Gans prolate spheroid, modified long-wavelength approximation | `mie/spheroid.py` |
| light in tissue | weighted-photon Monte Carlo (MCML-type), Fresnel boundary, delta tracking for the loaded tumour | `mie/mc.py` |
| heat in tissue | transient Pennes bioheat equation, axisymmetric finite volumes | `mie/heat.py` |
| nanoshell design map | 783 core/shell geometries | `scripts/design.py` |
| nanorod scan | DDA, D = 6–25 nm, aspect ratio 2.6–6 | `scripts/rods.py`, `scripts/rods_more.py` |
| inverse problem | commercial batches: TEM vs optics | `scripts/inverse.py` |
| in vivo experiment | Hirsch et al. 2003: controls → tissue, then particle concentration | `scripts/hirsch.py`, `scripts/hirsch_cal.py` |
| final ranking with size spread | | `scripts/compare.py` |
| uncertainty and sensitivity | 2000-draw Monte Carlo over ten inputs and three gold data sets, partial rank correlations | `scripts/uncertainty.py` |
| photostability | particle heat capacity + interface conductance + radial conduction + latent heat, vs measured damage thresholds | `scripts/stability.py` |
| interactive page | precomputed Mie tables + live Gans rods, bioheat dose and pulse heating in the browser | `web/`, `scripts/web_data.py` |

## Validation

| check | result | reference |
|---|---|---|
| Mie, m = 1.55, x = 5.213 | Q_ext = 3.10543 | 3.1054 (Bohren & Huffman) |
| Au spheres 20 / 40 / 80 nm | 524 / 527 / 549 nm | 520–550 nm (Jain et al. 2006) |
| nanoshell 110/10 nm | 795 nm | ~820 nm measured (Hirsch et al. 2003); see note below |
| DDA vs Mie, gold sphere at plasmon | +0.05 %, −1.8 % | Mie |
| DDA nanorod, lattice 1.25 / 1.0 / 0.75 nm | 16.4 / 17.7 / 18.1 m²/g | convergence |
| Gans spheroid, sphere limit (520 / 808 nm) | +1.5 %, −0.9 % | Mie |
| Monte Carlo slab (μa = 10, μs = 90 cm⁻¹, g = 0.75) | Rd = 0.09719 ± 0.00009, Tt = 0.66100 ± 0.00017 | 0.09739, 0.66096 (van de Hulst / MCML) |
| bioheat, heated sphere, steady state | −2.1 % | analytic Pennes solution |
| 40 nm spheres, commercial batch | peak 527 vs 526 nm, mass extinction +8 % | certificate |

All values in this table are written to `results/validation.json` by `scripts/validate.py`, except the DDA rows
(`results/dda_checks.json`) and the commercial-batch row (`results/inverse.json`).

The 110/10 nm shell peaks 25 nm bluer than measured; real shells are rough and thinner than nominal (result 4), both
of which shift the resonance to the red, so this is the expected direction.

Side result: DDA overestimates the *off-resonance* absorption of gold by 75–116 % (a known limitation for
metals). It does not affect the rods (the resonant mode carries 99.8 % of their absorption), but it is why DDA is
used only as a qualitative check for thin nanoshells (for a 60/10 nm shell the finest feasible lattice, 1.25 nm,
still differs from Mie by −1…+36 % in absorption and −20…+8 % in extinction at 560–700 nm).

The Gans spheroid is not the same shape as the DDA capped cylinder: a spheroid with the same aspect ratio resonates
far to the blue. For the analytic check the aspect ratio is therefore mapped, AR_spheroid = 1 + 1.46·(AR_rod − 1),
with the volume kept equal; this is why the spheroid optimum in `results/comparison.json` sits at AR ≈ 5.0
while the DDA optimum is at 3.8. With the mapping, the 16 × 58 nm rod peaks at 792 nm.

![dda](figures/fig7_dda_checks.png)
![inverse](figures/fig6_inverse.png)
![hirsch](figures/fig5_hirsch.png)

## Limits

Rods are idealised (no surfactant layer, no reshaping at high fluence); nanoshells are smooth with an effective
thickness; particles are independent (no aggregation in cells); tissue is homogeneous; the in vivo comparison assumes
particles spread evenly through the tumour. Particle rankings are robust; absolute doses are order-of-magnitude.
The pulsed-light thresholds depend on the interface conductance and on how much light the particle absorbs, so they
are estimates within a factor of about 3.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/validate.py && pytest -q          # checks (~1 min)
python scripts/design.py                         # nanoshell map (~2 min)
python scripts/rods.py; python scripts/rods_more.py   # nanorods by DDA (~1-2 h on 2 cores)
python scripts/dda_checks.py; python scripts/dda_vs_mie.py   # ~1 h
python scripts/inverse.py
python scripts/hirsch.py; python scripts/hirsch_cal.py; python scripts/hirsch_figure.py   # ~20 min
python scripts/compare.py
python scripts/uncertainty.py 2000; python scripts/stability.py; python scripts/web_data.py
cd paper && pdflatex main.tex && pdflatex main.tex   # twice, for references
```

## References

Johnson & Christy, Phys. Rev. B 6, 4370 (1972) · Olmon et al., Phys. Rev. B 86, 235147 (2012) · McPeak et al.,
ACS Photonics 2, 326 (2015) · Coronado & Schatz, J. Chem. Phys. 119, 3926 (2003) · Westcott et al., Phys. Rev. B 66,
155431 (2002) · Aden & Kerker, J. Appl. Phys. 22, 1242 (1951) · Bohren & Huffman, *Absorption and Scattering of
Light by Small Particles* (1983) · Kreibig & Vollmer, *Optical Properties of Metal Clusters* (1995) · Draine &
Goodman, ApJ 405, 685 (1993) · Goodman, Draine & Flatau, Opt. Lett. 16, 1198 (1991) · Meier & Wokaun, Opt. Lett. 8,
581 (1983) · Wang, Jacques & Zheng, Comput. Methods Programs Biomed. 47, 131 (1995) · Pennes, J. Appl. Physiol. 1, 93
(1948) · Jain et al., J. Phys. Chem. B 110, 7238 (2006) · Cole et al., J. Phys. Chem. C 113, 12090 (2009) ·
Kessentini & Barchiesi, Biomed. Opt. Express 3, 590 (2012) · Mackey et al., J. Phys. Chem. B 118, 1319 (2014) ·
Skinner et al., J. Phys. Chem. C 129, 1864 (2025) · Hirsch et al., PNAS 100, 13549 (2003) · Ge, Cahill & Braun, PRL
96, 186101 (2006) · Petrova et al., PCCP 8, 814 (2006) · Fales et al., Biomed. Opt. Express 10, 1919 (2019) ·
Fales et al., J. Biomed. Opt. 24, 065003 (2019) · Marino et al., J. Theor. Biol. 254, 178 (2008) · nanoComposix
certificates of analysis (lots DAG2471, WTJ0542, JMW2297, JAW0053).

## How to cite

Gabdulkhakova L. *Gold nanoshells vs nanorods per gram of gold at 808 nm* (2026). Zenodo.
doi:[10.5281/zenodo.24867706](https://doi.org/10.5281/zenodo.24867706)
