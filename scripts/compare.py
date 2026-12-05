"""Final comparison of particle types: absorption at 808 nm per gram of gold, ideal and with realistic size spread.

Nanoshells: Mie (optimum 90/7 nm and Hirsch 110/10 nm); ensemble = core diameter CV 7 %, shell +/- 1 nm.
Nanorods: DDA (capped cylinders, random orientation) and, as an independent check, Gans/MLWA spheroids;
          ensemble = aspect-ratio CV 10 % (typical of seed-mediated synthesis).
Spheres: Mie.
'Real' nanoshells: ideal FOM x optically active gold fraction found from commercial batches (inverse problem).
Gold dose for +6 C in the tumour model of design.py scales as 1/FOM.
"""
import sys, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mie import efficiencies, eps_size
from mie.gold import leff_shell, leff_rod
from mie.spheroid import cross_sections as gans, rod_volume

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
LAM, RHO = 808.0, 19.3e6
design = json.load(open(ROOT / "results/design.json"))
inv = json.load(open(ROOT / "results/inverse.json"))
scan = json.load(open(ROOT / "results/rods_scan.json"))
GX, GW = np.polynomial.hermite_e.hermegauss(9)
GW = GW / GW.sum()


def shell_fom(dc, t):
    rc = dc / 2
    q = efficiencies(LAM, rc, rc + t, 1.45 + 0j, np.sqrt(eps_size(LAM, leff_shell(rc, rc + t))), 1.33)
    m = RHO * 4 / 3 * np.pi * ((rc + t) ** 3 - rc ** 3) * 1e-27
    return q[2] * np.pi * (rc + t) ** 2 * 1e-18, m


def shell_ensemble(dc, t, cv=0.07, st=1.0):
    S = M = 0.0
    for x, wx in zip(GX, GW):
        for y, wy in zip(GX, GW):
            s, m = shell_fom(dc * (1 + cv * x), max(t + st * y, 3.0))
            S += wx * wy * s; M += wx * wy * m
    return S / M


def gans_fom(D, AR):
    s = gans(LAM, D, D * AR, eps_size(LAM, leff_rod(D, D * AR)))
    return s["avg_abs"] * 1e-18 / (RHO * rod_volume(D, D * AR) * 1e-27)


def gans_ensemble(D, AR0, cv=0.10):
    S = M = 0.0
    for x, w in zip(GX, GW):
        AR = AR0 * (1 + cv * x)
        V = rod_volume(D, D * AR)
        S += w * gans(LAM, D, D * AR, eps_size(LAM, leff_rod(D, D * AR)))["avg_abs"]; M += w * V
    return S * 1e-18 / (RHO * M * 1e-27)


def dda_curve(D):
    pts = sorted((x["AR"], x["FOM_avg"], x["avg_abs"], x["mass_g"]) for x in scan if x["D"] == D)
    return np.array(pts)


def dda_ensemble(D, cv=0.10):
    c = dda_curve(D)
    i = np.argmax(c[:, 1]); AR0 = c[i, 0]
    S = M = 0.0
    for x, w in zip(GX, GW):
        AR = AR0 * (1 + cv * x)
        if AR < c[0, 0] or AR > c[-1, 0]:
            continue                                     # outside the scanned range: contributes ~0 absorption
        S += w * np.interp(AR, c[:, 0], c[:, 2]); M += w * np.interp(AR, c[:, 0], c[:, 3])
    # particles outside the scanned range still carry gold: add their mass with zero absorption (conservative)
    wout = sum(w for x, w in zip(GX, GW) if not (c[0, 0] <= AR0 * (1 + cv * x) <= c[-1, 0]))
    M += wout * c[i, 3]
    return S * 1e-18 / M, AR0


out = {}
act = [b["active_gold_fraction_from_km"] for b in inv["batches"] if b.get("active_gold_fraction_from_km")]
opt = design["best_shell_A1"]
out["shell_opt"] = dict(ideal=opt["FOM_m2_per_g"], ensemble=shell_ensemble(opt["core_diameter_nm"], opt["shell_nm"]),
                        active_fraction=(min(act), max(act)))
out["shell_hirsch"] = dict(ideal=design["Hirsch_shell_110_10"]["FOM_m2_per_g"], ensemble=shell_ensemble(110, 10))
rods = {}
for D in sorted({x["D"] for x in scan}):
    c = dda_curve(D)
    if c[:, 1].max() < 1:
        continue
    i = np.argmax(c[:, 1])
    ens, AR0 = dda_ensemble(D)
    g = max((gans_fom(D, ar), ar) for ar in np.arange(3, 7, 0.02))
    ge = gans_ensemble(D, g[1])
    rods[D] = dict(dda_ideal=c[i, 1], dda_AR=c[i, 0], dda_ensemble_truncated_scan=ens,
                   gans_ideal=g[0], gans_AR=g[1], gans_ensemble=ge,
                   # size-spread penalty taken from the smooth Gans curve, applied to the DDA optimum
                   dda_ensemble_est=c[i, 1] * ge / g[0])
out["rods"] = rods
out["sphere"] = design["best_sphere_at_808"]
json.dump(out, open(ROOT / "results/comparison.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))

# ---------------- figure
bestD = 15      # DDA lattice convergence was checked for this rod (dda_checks.py); D = 15-20 nm are within 3 %
r = rods[bestD]
dose = lambda f: design["gold_dose_ug_per_g"]["optimum shell"] * opt["FOM_m2_per_g"] / f
rows = [
    (f"Nanorod {bestD}×{bestD * r['dda_AR']:.0f} nm (DDA)", r["dda_ideal"], r["dda_ensemble_est"], "#e08000"),
    (f"Nanorod, Gans spheroid (check)", r["gans_ideal"], r["gans_ensemble"], "#f0b27a"),
    ("Nanoshell 90/7 nm (optimum)", out["shell_opt"]["ideal"], out["shell_opt"]["ensemble"], "#1f4e79"),
    ("Nanoshell 90/7, real gold", out["shell_opt"]["ensemble"] * np.mean(act), None, "#5d8aa8"),
    ("Nanoshell 110/10 nm (Hirsch 2003)", out["shell_hirsch"]["ideal"], out["shell_hirsch"]["ensemble"], "#2e86c1"),
    (f"Best Au sphere ({out['sphere']['diameter_nm']:.0f} nm)", out["sphere"]["FOM_m2_per_g"], None, "#e6b800"),
]
fig, ax = plt.subplots(figsize=(8, 3.9))
y = np.arange(len(rows))[::-1]
for yi, (name, ideal, ens, col) in zip(y, rows):
    ax.barh(yi, ideal, color=col, alpha=0.35 if ens is not None else 1.0, height=0.7)
    if ens is not None:
        ax.barh(yi, ens, color=col, height=0.7)
    shown = ens if ens is not None else ideal
    ax.text(max(ideal, shown) * 1.07, yi, f"{shown:.1f} m²/g · {dose(shown):.0f} µg/g", va="center", fontsize=7.5)
ax.set_yticks(y); ax.set_yticklabels([r_[0] for r_ in rows], fontsize=8)
ax.set_xscale("log"); ax.set_xlim(0.1, 60)
ax.set_xlabel("absorption at 808 nm per gram of gold, m²/g   (pale: ideal; solid: realistic size spread)")
ax.set_title("Which particle heats best per gram of gold (and the gold dose for +6 °C)")
plt.tight_layout(); plt.savefig(ROOT / "figures/fig4_comparison.png", dpi=150); plt.close()
