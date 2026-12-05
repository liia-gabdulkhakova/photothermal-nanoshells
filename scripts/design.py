"""Which gold nanoparticle heats best at 808 nm per gram of gold?

1. Spectra of Au nanospheres and silica-Au nanoshells in water (n = 1.33), silica core n = 1.45.
2. Design map over core radius x shell thickness: absorption resonance and the figure of merit
   FOM = sigma_abs(808 nm) / m_Au   [m^2 per gram of gold]  -- the dose of gold is what is limited in vivo.
3. Sensitivity of the optimum to the surface-scattering parameter A (0, 1, 2).
4. Heating: one particle vs. a tumour loaded with particles (Pennes bioheat, sphere solution).
"""
import sys, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mie import efficiencies, spectrum, eps_size
from mie.gold import leff_shell, leff_sphere

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
EPS_SIO2 = 1.45 ** 2
N_MED = 1.33
LASER = 808.0
RHO_AU = 19.3e6          # g/m^3
WINDOW = (650, 900)


def shell_sigma(lam, rc, t, A=1.0):
    q = efficiencies(lam, rc, rc + t, np.sqrt(EPS_SIO2 + 0j), np.sqrt(eps_size(lam, leff_shell(rc, rc + t), A)), N_MED)
    return np.array(q) * np.pi * (rc + t) ** 2 * 1e-18          # m^2 (ext, sca, abs)


def sphere_sigma(lam, r, A=1.0):
    m = np.sqrt(eps_size(lam, leff_sphere(r), A))
    q = efficiencies(lam, 0.0, r, m, m, N_MED)
    return np.array(q) * np.pi * r ** 2 * 1e-18


def au_mass(rc, t):                                           # grams
    return RHO_AU * 4 / 3 * np.pi * ((rc + t) ** 3 - rc ** 3) * 1e-27


out = {}
lams = np.arange(400, 1101, 2.0)

# ---------------- 1. spectra
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for d, c in [(20, "#e6b800"), (40, "#e08000"), (80, "#b34700")]:
    s = np.array([sphere_sigma(l, d / 2) for l in lams])
    ax[0].plot(lams, s[:, 2] / au_mass(0, d / 2), color=c, label=f"Au sphere, {d} nm")
for (rc, t), c in [((55, 10), "#1f4e79"), ((60, 7), "#2e86c1"), ((60, 15), "#7fb3d5")]:
    s = np.array([shell_sigma(l, rc, t) for l in lams])
    ax[0].plot(lams, s[:, 2] / au_mass(rc, t), color=c, label=f"SiO2/Au shell, core {2*rc} nm, shell {t} nm")
    ax[1].plot(lams, s[:, 2] * 1e15, color=c, label=f"abs, {2*rc}/{t}")
    ax[1].plot(lams, s[:, 1] * 1e15, color=c, ls="--", lw=0.9)
for a in ax:
    a.axvspan(*WINDOW, color="#c0392b", alpha=0.06, lw=0)
    a.axvline(LASER, color="#c0392b", lw=0.8, ls=":")
    a.set_xlabel("wavelength, nm")
ax[0].set_ylabel("σ_abs / m_Au, m²/g"); ax[0].legend(fontsize=7); ax[0].set_title("Absorption per gram of gold")
ax[1].set_ylabel("cross-section, 10⁻¹⁵ m²"); ax[1].legend(fontsize=7, title="solid: absorption, dashed: scattering", title_fontsize=7)
ax[1].set_title("Nanoshells: absorption vs scattering")
plt.tight_layout(); plt.savefig(ROOT / "figures/fig1_spectra.png", dpi=150); plt.close()

# best sphere at 808
spheres = [(r, sphere_sigma(LASER, r)[2] / au_mass(0, r)) for r in np.arange(2, 80.1, 1)]
r_best, fom_sphere = max(spheres, key=lambda x: x[1])
out["best_sphere_at_808"] = dict(diameter_nm=2 * r_best, FOM_m2_per_g=fom_sphere)

# ---------------- 2. design map
cores = np.arange(30, 100.1, 2.5)
shells = np.arange(4, 30.1, 1.0)
lam_scan = np.arange(550, 1201, 5.0)


def design_map(A):
    res = np.full((len(cores), len(shells)), np.nan)
    fom = np.full_like(res, np.nan)
    frac = np.full_like(res, np.nan)
    for i, rc in enumerate(cores):
        for j, t in enumerate(shells):
            s = np.array([shell_sigma(l, rc, t, A)[0] for l in lam_scan])
            # dipole resonance = the longest-wavelength local maximum of extinction
            pk = [k for k in range(1, len(s) - 1) if s[k] >= s[k - 1] and s[k] > s[k + 1]]
            res[i, j] = lam_scan[pk[-1]] if pk else lam_scan[np.argmax(s)]
            e, sc, ab = shell_sigma(LASER, rc, t, A)
            fom[i, j] = ab / au_mass(rc, t)
            frac[i, j] = ab / e
    return res, fom, frac


maps = {A: design_map(A) for A in (0.0, 1.0, 2.0)}
res, fom, frac = maps[1.0]
T_MIN = 7.0   # thinner gold shells are usually not continuous (island growth), so they are excluded
ok = shells[None, :] >= T_MIN
i, j = np.unravel_index(np.nanargmax(np.where(ok, fom, np.nan)), fom.shape)
iu, ju = np.unravel_index(np.nanargmax(fom), fom.shape)
out["unconstrained_best_A1"] = dict(core_diameter_nm=2 * cores[iu], shell_nm=shells[ju], FOM_m2_per_g=fom[iu, ju])
best = dict(core_diameter_nm=2 * cores[i], shell_nm=shells[j], outer_diameter_nm=2 * (cores[i] + shells[j]),
            FOM_m2_per_g=fom[i, j], abs_fraction=frac[i, j], ext_resonance_nm=res[i, j],
            sigma_abs_m2=shell_sigma(LASER, cores[i], shells[j])[2])
out["best_shell_A1"] = best
out["shell_min_nm"] = T_MIN
for A in (0.0, 2.0):
    r_, f_, _ = maps[A]
    ii, jj = np.unravel_index(np.nanargmax(np.where(ok, f_, np.nan)), f_.shape)
    out[f"best_shell_A{int(A)}"] = dict(core_diameter_nm=2 * cores[ii], shell_nm=shells[jj], FOM_m2_per_g=f_[ii, jj])
hi = np.argmin(abs(cores - 55)); hj = np.argmin(abs(shells - 10))
out["Hirsch_shell_110_10"] = dict(FOM_m2_per_g=fom[hi, hj], abs_fraction=frac[hi, hj], ext_resonance_nm=res[hi, hj],
                                  sigma_abs_m2=shell_sigma(LASER, 55, 10)[2])
out["gain_best_shell_vs_best_sphere"] = best["FOM_m2_per_g"] / fom_sphere

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ext = [shells[0] - .5, shells[-1] + .5, 2 * cores[0] - 2.5, 2 * cores[-1] + 2.5]
im = ax[0].imshow(res, origin="lower", aspect="auto", extent=ext, cmap="Spectral_r", vmin=550, vmax=1200)
cs = ax[0].contour(shells, 2 * cores, res, levels=[650, 808, 900], colors="k", linewidths=[0.7, 1.4, 0.7])
ax[0].clabel(cs, fmt="%d nm", fontsize=7)
plt.colorbar(im, ax=ax[0], label="resonance, nm")
ax[0].set_title("Dipole plasmon resonance (extinction)")
im = ax[1].imshow(fom, origin="lower", aspect="auto", extent=ext, cmap="magma")
plt.colorbar(im, ax=ax[1], label="σ_abs(808 nm) / m_Au, m²/g")
ax[1].plot(best["shell_nm"], best["core_diameter_nm"], "c*", ms=14, label="optimum")
ax[1].plot(10, 110, "wo", mfc="none", ms=9, label="Hirsch et al. 2003")
for A, mk in [(0.0, "^"), (2.0, "v")]:
    b = out[f"best_shell_A{int(A)}"]
    ax[1].plot(b["shell_nm"], b["core_diameter_nm"], mk, color="c", mfc="none", ms=8, label=f"optimum, A = {int(A)}")
ax[1].axvspan(shells[0] - .5, T_MIN - .5, color="w", alpha=0.35, lw=0)
ax[1].text(shells[0] + 0.2, 2 * cores[-1] - 4, "too thin to\nbe continuous", fontsize=6, ha="left", va="top", color="w")
ax[1].legend(fontsize=7, loc="lower right")
ax[1].set_title("Heating per gram of gold at 808 nm")
im = ax[2].imshow(frac, origin="lower", aspect="auto", extent=ext, cmap="viridis", vmin=0, vmax=1)
plt.colorbar(im, ax=ax[2], label="σ_abs / σ_ext at 808 nm")
ax[2].set_title("Share of extinction that becomes heat")
for a in ax:
    a.set_xlabel("gold shell thickness, nm")
    a.set_ylabel("silica core diameter, nm")
plt.tight_layout(); plt.savefig(ROOT / "figures/fig2_design_map.png", dpi=150); plt.close()

# ---------------- 4. heating
I = 1.0e4             # W/m^2, 1 W/cm^2 as in many studies (the dose scales as 1/I)
kappa = 0.5           # W/m/K, tissue
w_b = 1.0e-3          # 1/s, perfusion
rho_c = 4.0e6         # J/m^3/K, blood
a_t = 5e-3            # m, tumour radius
mu_eff = 200.0        # 1/m (2 /cm), effective attenuation of 808 nm light in soft tissue
fluence_avg = (1 - np.exp(-mu_eff * 2 * a_t)) / (mu_eff * 2 * a_t)     # mean over the tumour depth

# single particle: dT at the surface = sigma_abs I / (4 pi kappa_water R)
for name, sig, R in [("optimum shell", best["sigma_abs_m2"], (best["outer_diameter_nm"] / 2) * 1e-9),
                     ("Hirsch shell", out["Hirsch_shell_110_10"]["sigma_abs_m2"], 65e-9)]:
    out[f"single_particle_dT_K_{name}"] = sig * I / (4 * np.pi * 0.6 * R)

m = np.sqrt(w_b * rho_c / kappa)


def dT_center(q):
    return q / (rho_c * w_b) * (1 - (1 + m * a_t) * np.exp(-m * a_t))


def gold_needed(fom_m2_per_g, dT=6.0):
    """gold concentration (ug per g tissue = g/m^3) for a centre temperature rise dT (37 -> 43 C)."""
    q_per_conc = fom_m2_per_g * I * fluence_avg          # W/m^3 per (g/m^3)
    return dT / dT_center(q_per_conc)


out["heating_assumptions"] = dict(I_W_cm2=I / 1e4, tumour_radius_mm=a_t * 1e3, perfusion_1_s=w_b,
                                  kappa=kappa, mu_eff_1_cm=mu_eff / 100, mean_fluence_factor=fluence_avg,
                                  target_dT_K=6.0)
out["gold_dose_ug_per_g"] = {"optimum shell": gold_needed(best["FOM_m2_per_g"]),
                             "Hirsch shell": gold_needed(out["Hirsch_shell_110_10"]["FOM_m2_per_g"]),
                             f"best Au sphere ({2*r_best:.0f} nm)": gold_needed(fom_sphere),
                             "40 nm Au sphere": gold_needed(sphere_sigma(LASER, 20)[2] / au_mass(0, 20))}

fig, ax = plt.subplots(figsize=(6, 3.4))
names = list(out["gold_dose_ug_per_g"])
vals = [out["gold_dose_ug_per_g"][n] for n in names]
ax.barh(names, vals, color=["#1f4e79", "#2e86c1", "#e08000", "#e6b800"])
ax.set_xscale("log")
ax.set_xlabel("gold needed for +6 °C at the tumour centre, µg per g of tissue")
for y, v in enumerate(vals):
    ax.text(v * 1.1, y, f"{v:.0f}" if v >= 10 else f"{v:.1f}", va="center", fontsize=8)
ax.set_title("808 nm, 1 W/cm², tumour 10 mm, perfused tissue", fontsize=9)
plt.tight_layout(); plt.savefig(ROOT / "figures/fig3_gold_dose.png", dpi=150); plt.close()

json.dump(out, open(ROOT / "results/design.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=lambda v: float(v)))
