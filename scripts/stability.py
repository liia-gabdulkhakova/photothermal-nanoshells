"""Photostability: how hot does one particle get under a nanosecond laser pulse, and is that consistent with
measured damage thresholds?

Model: the particle is a lumped heat capacity (gold + silica core) that absorbs sigma_abs * F * g(t) (Gaussian pulse,
5 ns FWHM) and loses heat through an interface conductance G (Au-water, ~1e8 W/m^2/K; Ge, Cahill & Braun,
PRL 96, 186101 (2006)) into water, solved as 1-D radial conduction (finite volumes, implicit). A rod is replaced by
a sphere with the same surface area (heat exchange) and its own heat capacity; its absorption is the Gans
spheroid at the mapped aspect ratio 1 + 1.46 (AR - 1) (peak near 800 nm, like the real rods). The latent heat of
fusion is not in the time-dependent model; it is added afterwards to turn the melting-onset fluence into a lower
bound for full melting. The temperature dependence of the optical constants is ignored.

Experiments used for comparison (5 ns OPO pulses, particles in water):
  * gold nanorods 58 x 16 nm, 800 nm: plasmon loss 10 % / 50 % at 13.8 / 23 mJ/cm^2 (Fales et al.,
    Biomed. Opt. Express 10, 1919 (2019), PMC6485005);
  * silica-gold nanoshells, 154 nm, 800 nm: vapour bubbles at 40 +/- 7 mJ/cm^2; PEG nanorods 800 nm: 750 mJ/cm^2
    (Fales et al., J. Biomed. Opt. 24, 065003 (2019), PMC6977022);
  * skin MPE at 800 nm, 10 Hz: 31.7 mJ/cm^2 per pulse.
Continuous light (therapy, ~1 W/cm^2) is checked too: steady particle overheating = sigma_abs I / (4 pi k R).
"""
import sys, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded
from mie import efficiencies, eps_size
from mie.gold import leff_shell, leff_rod, leff_sphere
from mie.spheroid import cross_sections as gans, rod_volume

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
K_W, RC_W = 0.6, 4.18e6                    # water
C_AU, RHO_AU = 129.0, 19300.0              # J/kg/K, kg/m^3
C_SI, RHO_SI = 740.0, 2200.0
FWHM = 5e-9
MPE = 31.7                                 # mJ/cm^2, skin, 800 nm, 10 Hz


def pulse_peak(sigma_abs_m2, heat_cap, R_eff, F_mJcm2, G=1.0e8, n=240, tmax=60e-9):
    """Peak particle temperature rise and peak water temperature rise at the interface (K)."""
    F = F_mJcm2 * 10.0                      # J/m^2
    r = R_eff * np.geomspace(1, 200, n + 1)
    rc = 0.5 * (r[1:] + r[:-1]); dr = np.diff(r)
    vol = 4 / 3 * np.pi * (r[1:] ** 3 - r[:-1] ** 3)
    area = 4 * np.pi * r ** 2
    cond = np.zeros(n + 1)                  # conductance between cells i-1 and i through face i (W/K)
    cond[1:-1] = K_W * area[1:-1] / (rc[1:] - rc[:-1])
    g_int = 1 / (1 / (G * area[0]) + 1 / (K_W * area[0] / (rc[0] - r[0])))
    dt = 0.05e-9
    nt = int(tmax / dt)
    t0 = 3 * FWHM
    s = FWHM / 2.3548
    Tp, Tw = 0.0, np.zeros(n)
    peak_p = peak_w = 0.0
    for k in range(nt):
        t = (k + 1) * dt
        P = sigma_abs_m2 * F * np.exp(-0.5 * ((t - t0) / s) ** 2) / (s * np.sqrt(2 * np.pi))
        # implicit system for [Tp, Tw0..Tw(n-1)]
        N = n + 1
        ab = np.zeros((3, N)); b = np.zeros(N)
        ab[1, 0] = heat_cap / dt + g_int; ab[0, 1] = -g_int; b[0] = heat_cap / dt * Tp + P
        for i in range(n):
            j = i + 1
            cap = RC_W * vol[i] / dt
            left = g_int if i == 0 else cond[i]
            right = cond[i + 1] if i < n - 1 else 0.0
            ab[1, j] = cap + left + right
            ab[2, j - 1] = -left
            if i < n - 1:
                ab[0, j + 1] = -right
            b[j] = cap * Tw[i]
        x = solve_banded((1, 1), ab, b)
        Tp, Tw = x[0], x[1:]
        peak_p = max(peak_p, Tp); peak_w = max(peak_w, Tw[0])
    return peak_p, peak_w


def shell_particle(dc, t, lam=800.0):
    rc, ro = dc / 2, dc / 2 + t
    q = efficiencies(lam, rc, ro, 1.45 + 0j, np.sqrt(eps_size(lam, leff_shell(rc, ro))), 1.33)
    sig = q[2] * np.pi * ro ** 2 * 1e-18
    v_au = 4 / 3 * np.pi * (ro ** 3 - rc ** 3) * 1e-27
    v_si = 4 / 3 * np.pi * rc ** 3 * 1e-27
    return sig, v_au * RHO_AU * C_AU + v_si * RHO_SI * C_SI, ro * 1e-9, v_au * RHO_AU * 1e3


AR_MAP = 1.46   # Gans spheroid aspect ratio 1 + 1.46 (AR - 1) matches the DDA peak of a capped cylinder


def rod_gans_abs(lam, D, L):
    """Orientation-averaged absorption of a capped-cylinder rod: Gans spheroid at the mapped aspect ratio,
    rescaled to the true rod volume."""
    Lm = D * (1 + AR_MAP * (L / D - 1))
    s = gans(lam, D, Lm, eps_size(lam, leff_rod(D, L)))["avg_abs"]
    return s * rod_volume(D, L) / rod_volume(D, Lm)


def rod_particle(D, L, lam):
    s = {"avg_abs": rod_gans_abs(lam, D, L)}
    V = rod_volume(D, L) * 1e-27
    S = (np.pi * D * (L - D) + np.pi * D ** 2) * 1e-18
    return s["avg_abs"] * 1e-18, V * RHO_AU * C_AU, np.sqrt(S / (4 * np.pi)), V * RHO_AU * 1e3


# rods: Gans spheroid of the Fales rods (58 x 16 nm), scaled to the DDA optimum ratio; evaluated at its own peak
comp = json.load(open(ROOT / "results/comparison.json"))
ratio = comp["rods"]["15"]["dda_ideal"] / comp["rods"]["15"]["gans_ideal"]
lams = np.arange(650, 1100, 2.0)
D, L = 16.0, 58.0
peak_lam = lams[np.argmax([rod_gans_abs(l, D, L) for l in lams])]
particles = {
    "nanorod 58×16 nm (Fales 2019)": rod_particle(D, L, peak_lam),
    "nanoshell 120/11.9 nm (commercial, optical shell)": shell_particle(119.7, 11.9),
    "nanoshell 90/7 nm (optimum)": shell_particle(90, 7, 808.0),
}
sig, cap, R, m = particles["nanorod 58×16 nm (Fales 2019)"]
particles["nanorod 58×16 nm (Fales 2019)"] = (sig * ratio, cap, R, m)

F = np.array([1, 2, 5, 10, 14, 20, 31.7, 40, 60, 100])
L_FUS = 63.7e3        # J/kg, latent heat of fusion of gold
T_MELT = 1064.0       # C
out = {"rod_gans_peak_nm": float(peak_lam), "particles": {}}
for name, (sig, cap, R, m) in particles.items():
    tp, tw = zip(*[pulse_peak(sig, cap, R, f) for f in F])
    out["particles"][name] = dict(sigma_abs_m2=sig, heat_capacity_J_K=cap, R_eff_m=R,
                                  adiabatic_dT_per_mJcm2=sig * 10 / cap,
                                  F=F.tolist(), dT_particle=list(tp), dT_water=list(tw),
                                  cw_dT_1Wcm2=sig * 1e4 / (4 * np.pi * K_W * R))
    print(name, f"sigma={sig:.2e} m2", "dT_p at MPE %.0f K" % np.interp(MPE, F, tp),
          "dT_w at MPE %.0f K" % np.interp(MPE, F, tw), "CW 1 W/cm2: %.1e K" % out["particles"][name]["cw_dT_1Wcm2"], flush=True)

rod = out["particles"]["nanorod 58×16 nm (Fales 2019)"]
shl = out["particles"]["nanoshell 120/11.9 nm (commercial, optical shell)"]
out["check"] = {
    "rod_particle_T_at_measured_onset_13.8": 20 + float(np.interp(13.8, F, rod["dT_particle"])),
    "rod_particle_T_at_measured_50pct_23": 20 + float(np.interp(23, F, rod["dT_particle"])),
    "shell_interface_water_T_at_bubble_40": 20 + float(np.interp(40, F, shl["dT_water"])),
    "shell_interface_water_T_range_33_47": [20 + float(np.interp(33, F, shl["dT_water"])),
                                             20 + float(np.interp(47, F, shl["dT_water"]))],
}
# G sensitivity for the rod check
out["check"]["rod_T_at_13.8_G_5e7_2e8"] = [20 + pulse_peak(rod["sigma_abs_m2"], rod["heat_capacity_J_K"], rod["R_eff_m"], 13.8, G=g)[0]
                                           for g in (5e7, 2e8)]
# melting thresholds: onset (particle reaches the melting point) and full melting (latent heat added on top,
# ignoring heat losses during melting -> a lower bound); also for 3x weaker heating, the factor by which this
# model overestimates the nanoshell bubble threshold
Ff = np.geomspace(1, 300, 60)
out["melting"] = {}
for name, (sig, cap, R, m) in particles.items():
    tp = np.array([pulse_peak(sig, cap, R, f)[0] for f in Ff])
    f_on = float(np.interp(T_MELT - 20, tp, Ff))
    f_full = f_on + L_FUS * (m * 1e-3) / sig / 10.0          # J/m^2 -> mJ/cm^2
    out["melting"][name] = dict(F_onset=f_on, F_full_lower_bound=f_full, F_onset_if_heating_3x_weaker=3 * f_on)
    print(name, "melt onset %.1f, full %.1f mJ/cm2" % (f_on, f_full), flush=True)
json.dump(out, open(ROOT / "results/stability.json", "w"), indent=1, default=float)
print(json.dumps(out["check"], indent=1))

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4))
cols = ["#e08000", "#2e86c1", "#1f4e79"]
for (name, d), c in zip(out["particles"].items(), cols):
    ax[0].loglog(F, 20 + np.array(d["dT_particle"]), "o-", color=c, ms=3, label=name)
    ax[0].loglog(F, 20 + np.array(d["dT_water"]), ":", color=c, lw=1)
ax[0].axvline(MPE, color="k", lw=0.8, ls="--"); ax[0].text(MPE * 1.03, 3300, "skin\nlimit", fontsize=7)
ax[0].axvspan(13.8, 23, color="#e08000", alpha=0.15, lw=0)
ax[0].text(13.9, 140, "rods lose\n10–50 %\nof plasmon", fontsize=7, color="#a04000")
ax[0].axvspan(33, 47, color="#2e86c1", alpha=0.15, lw=0)
ax[0].text(34, 140, "nanoshells:\nvapour\nbubbles", fontsize=7, color="#1f4e79")
for T, lab in [(1064, "gold melts"), (250, "rods reshape in 1 h (oven)")]:
    ax[0].axhline(T, color="0.5", lw=0.6); ax[0].text(60, T * 1.07, lab, fontsize=7, color="0.35", ha="right")
ax[0].set_xlabel("fluence per 5 ns pulse, mJ/cm²"); ax[0].set_ylabel("peak temperature, °C")
ax[0].set_ylim(20, 5000); ax[0].legend(fontsize=6.5, loc="upper left")
ax[0].set_title("One particle under a nanosecond pulse (solid: particle, dotted: water at its surface)", fontsize=8.5)

names = list(out["particles"])
cw = [out["particles"][n]["cw_dT_1Wcm2"] * 1e3 for n in names]
ax[1].barh(range(3), cw, color=cols)
ax[1].set_yticks(range(3)); ax[1].set_yticklabels([n.split(" (")[0] for n in names], fontsize=8)
ax[1].set_xlabel("overheating of one particle, mK (continuous light, 1 W/cm²)")
ax[1].set_title("Continuous-wave therapy: particles are not stressed", fontsize=8.5)
plt.tight_layout(); plt.savefig(ROOT / "figures/fig9_stability.png", dpi=150); plt.close()
