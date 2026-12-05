# Gold per degree: nanoshells, nanorods and nanospheres for 808 nm photothermal therapy

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24867706.svg)](https://doi.org/10.5281/zenodo.24867706)

*Mie theory, a discrete-dipole solver, Monte Carlo light transport and a bioheat model, all written from scratch and
validated; used to rank gold nanoparticles by heat per gram of gold, to test them against commercial batches, and to
reproduce a published in vivo experiment.*

**Author:** Liia Gabdulkhakova · **Preprint:** [`paper/main.pdf`](paper/main.pdf) (5 pages) · **Interactive model:** [liia-gabdulkhakova.github.io/photothermal-nanoshells/web](https://liia-gabdulkhakova.github.io/photothermal-nanoshells/web/)

## The question

Photothermal therapy heats a tumour loaded with gold nanoparticles using near-infrared light (650–900 nm penetrates
tissue best). How much gold reaches a tumour is limited, so the number that matters is **absorption at the laser line
per gram of gold**. Which particle is best by this measure — and do real particles and real tumours behave like the model?

## Main results

![comparison](figures/fig4_comparison.png)

1. **Best nanoshell** (continuous shell ≥ 7 nm): silica core 90 nm + gold shell 7 nm, **10.4 m²/g** at 808 nm —
   2.3× the classic 110/10 nm design of Hirsch et al. (2003), which loses 62 % of its extinction to scattering.
2. **Best nanorods** (random orientation): 15 × 57 nm, **13.3 m²/g** (DDA, converged to 1 %); an independent spheroid
   model gives 14.5 m²/g. Rods need aspect ratio 3.7–3.8 for 808 nm, as in experiments.
3. **With realistic size spread the gap closes**: rods ≈ 10 m²/g (sharp resonance, 10 % aspect-ratio spread),
   nanoshells 8.6 m²/g. Gold spheres: 0.2 m²/g — 50× worse at 808 nm (they absorb at 520–550 nm).
4. **Real nanoshells are worse than ideal ones.** Certificates of commercial batches (TEM, peak, OD, ICP-MS gold)
   can only be reproduced with gold shells 4.6–6.5 nm *thinner* than TEM shows, and only **57–74 % of the gold is
   optically effective** — which puts real nanoshells (≈ 5–6 m²/g) below rods.
5. **The in vivo experiment of Hirsch et al. is reproduced.** The control mice (no particles) fix tissue absorption
   (μa ≈ 0.10 cm⁻¹); with it, the measured 37 °C rise needs ≳ 5×10⁹ nanoshells/mL and sits at the ceiling the
   geometry allows — the loaded tumour shields itself above ~10¹⁰ mL⁻¹.
6. **The ranking survives the uncertainties.** In 2000 random draws over ten uncertain inputs, rods beat real
   nanoshells every time and ideal ones in 77 % of draws. The *dose* depends on the tissue (tumour size, light
   attenuation, perfusion); the *ranking* depends on surface damping, size spread and active gold fraction.
7. **But not under pulsed light.** Under 5 ns pulses, a particle-heating model reproduces the measured reshaping onset
   of rods (13.8 mJ/cm², particle at ≈ 540 °C) — below the 31.7 mJ/cm² skin limit — and shows that the gold-efficient
   thin 90/7 shell would melt at ≈ 14 mJ/cm². Thicker commercial shells survive to ≈ 34 mJ/cm². Under continuous light
   particles stay within 1 mK of their surroundings.

![uncertainty](figures/fig8_uncertainty.png)
![stability](figures/fig9_stability.png)

## What is in the repository

| part | method | file |
|---|---|---|
| gold optics | Johnson & Christy (1972) + surface-scattering damping A·v_F/L | `mie/gold.py` |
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
| uncertainty and sensitivity | 2000-draw Monte Carlo, partial rank correlations | `scripts/uncertainty.py` |
| photostability | particle heat capacity + interface conductance + radial conduction, vs measured damage thresholds | `scripts/stability.py` |
| interactive page | precomputed Mie tables + live Gans rods, bioheat dose and pulse heating in the browser | `web/`, `scripts/web_data.py` |

## Validation

| check | result | reference |
|---|---|---|
| Mie, m = 1.55, x = 5.213 | Q_ext = 3.10543 | 3.1054 (Bohren & Huffman) |
| Au spheres 20 / 40 / 80 nm | 524 / 527 / 549 nm | 520–550 nm (Jain et al. 2006) |
| nanoshell 110/10 nm | 796 nm | ~820 nm measured (Hirsch et al. 2003) |
| DDA vs Mie, gold sphere at plasmon | +0.3 %, −1.7 % | Mie |
| DDA nanorod, lattice 1.25 / 1.0 / 0.75 nm | 12.8 / 13.3 / 13.4 m²/g | convergence |
| Gans spheroid, sphere limit | < 2 % | Mie |
| Monte Carlo slab (μa = 10, μs = 90 cm⁻¹, g = 0.75) | Rd = 0.09737 ± 0.00018, Tt = 0.66131 ± 0.00029 | 0.09739, 0.66096 (van de Hulst / MCML) |
| bioheat, heated sphere, steady state | 2 % | analytic Pennes solution |
| 40 nm spheres, commercial batch | peak 527 vs 526 nm, mass extinction within 5 % | certificate |

Found along the way: DDA overestimates the *off-resonance* absorption of gold by 65–100 % (a known limitation for
metals). It does not affect the rods (the resonant mode carries 99.7 % of their absorption), but it is why DDA is
used only as a qualitative check for thin nanoshells. This replaces a COMSOL check: a second, independent full-wave method.

![dda](figures/fig7_dda_checks.png)
![inverse](figures/fig6_inverse.png)
![hirsch](figures/fig5_hirsch.png)

## Limits

Rods are idealised (no surfactant layer, no reshaping at high fluence); nanoshells are smooth with an effective
thickness; particles are independent (no aggregation in cells); tissue is homogeneous; the in vivo comparison assumes
particles spread evenly through the tumour. Particle rankings are robust; absolute doses are order-of-magnitude.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/validate.py && pytest -q          # checks (~1 min)
python scripts/design.py                         # nanoshell map (~2 min)
python scripts/rods.py; python scripts/rods_more.py   # nanorods by DDA (~1-2 h on 2 cores)
python scripts/dda_checks.py; python scripts/dda_vs_mie.py
python scripts/inverse.py
python scripts/hirsch.py; python scripts/hirsch_cal.py; python scripts/hirsch_figure.py   # ~20 min
python scripts/compare.py
python scripts/uncertainty.py 2000; python scripts/stability.py; python scripts/web_data.py
cd paper && pdflatex main.tex
```

## References

Johnson & Christy, Phys. Rev. B 6, 4370 (1972) · Aden & Kerker, J. Appl. Phys. 22, 1242 (1951) · Bohren & Huffman,
*Absorption and Scattering of Light by Small Particles* (1983) · Kreibig & Vollmer, *Optical Properties of Metal
Clusters* (1995) · Draine & Goodman, ApJ 405, 685 (1993) · Goodman, Draine & Flatau, Opt. Lett. 16, 1198 (1991) ·
Meier & Wokaun, Opt. Lett. 8, 581 (1983) · Wang, Jacques & Zheng, Comput. Methods Programs Biomed. 47, 131 (1995) ·
Pennes, J. Appl. Physiol. 1, 93 (1948) · Jain et al., J. Phys. Chem. B 110, 7238 (2006) · Hirsch et al., PNAS 100,
13549 (2003) · Ge, Cahill & Braun, PRL 96, 186101 (2006) · Petrova et al., PCCP 8, 814 (2006) · Fales et al. 2019 (PMC6485005) and 2020 (PMC6977022) · Marino et al., J. Theor. Biol. 254, 178 (2008) · nanoComposix certificates of analysis (lots DAG2471, WTJ0542, JMW2297, JAW0053).


## How to cite

Gabdulkhakova L. *Gold per degree: nanoshells vs nanorods vs nanospheres for 808 nm photothermal therapy* (2026). Zenodo. doi:[10.5281/zenodo.24867706](https://doi.org/10.5281/zenodo.24867706)
