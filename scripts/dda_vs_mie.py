"""Cross-check of the Mie code with an independent full-wave method (DDA, mie/dda.py) — in place of a COMSOL model.

(a) Solid gold spheres, results/dda_checks.json (scripts/dda_checks.py).
(b) Silica-gold nanoshell, core 60 nm, shell 10 nm, in water, three lattice spacings (4, 6, 8 dipoles across the
    shell); cached in results/dda_shell_raw.json, only missing points are computed.
(c) Nanorod: lattice convergence (dda_checks.json) and DDA vs Gans/MLWA spheroids (rods_scan.json).
"""
import sys, pathlib, json, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mie import efficiencies, eps_size
from mie.gold import leff_shell, leff_rod
from mie.dda import DDA, lattice
from mie.spheroid import cross_sections as gans, rod_volume

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
RC, T = 30.0, 10.0
PLAN = {2.5: [560.0, 620.0, 660.0, 700.0, 740.0, 800.0], 1.667: [560.0, 620.0, 660.0, 700.0, 740.0, 800.0],
        1.25: [560.0, 620.0, 660.0, 700.0]}
CACHE = ROOT / "results/dda_shell_raw.json"
cache = json.load(open(CACHE)) if CACHE.exists() else {}

for d, lams in PLAN.items():
    R = RC + T
    mask = lattice(lambda X, Y, Z: X ** 2 + Y ** 2 + Z ** 2 <= R ** 2, (R,) * 3, d)[0]
    X, Y, Z = lattice(lambda X, Y, Z: X, (R,) * 3, d)[1]
    core = (X ** 2 + Y ** 2 + Z ** 2 <= RC ** 2)[mask]
    for lam in lams:
        key = f"{d}|{lam}"
        if key in cache:
            continue
        t0 = time.time()
        eps = np.where(core, 1.45 ** 2 + 0j, eps_size(lam, leff_shell(RC, RC + T)))
        eps_grid = np.zeros(mask.shape, complex); eps_grid[mask] = eps
        r = DDA(mask, d, lam, eps_grid).solve(pol=2)
        scale = (4 / 3 * np.pi * R ** 3) / (mask.sum() * d ** 3)
        cache[key] = dict(C_ext=r["ext"] * scale, C_abs=r["abs"] * scale, N=int(mask.sum()), sec=time.time() - t0)
        json.dump(cache, open(CACHE, "w"))
        print(key, cache[key], flush=True)

chk = json.load(open(ROOT / "results/dda_checks.json"))
scan = json.load(open(ROOT / "results/rods_scan.json"))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))

# (a) spheres
labels, vals = [], []
for s in chk["spheres"]:
    labels.append(f"D={s['D']} nm\nd={s['d']} nm\n{s['lam']:.0f} nm")
    vals.append(100 * s["err_abs"])
cols = ["#1f4e79" if s["lam"] < 600 else "#c0392b" for s in chk["spheres"]]
ax[0].bar(range(len(vals)), vals, color=cols)
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set_xticks(range(len(vals))); ax[0].set_xticklabels(labels, fontsize=6.5)
ax[0].set_ylabel("DDA − Mie, absorption, %")
ax[0].set_title("Gold spheres: blue = at plasmon (520 nm),\nred = off resonance (808 nm)", fontsize=8.5)

# (b) nanoshell spectra
fl = np.arange(520, 860, 2.0)
ms = np.array([efficiencies(l, RC, RC + T, 1.45 + 0j, np.sqrt(eps_size(l, leff_shell(RC, RC + T))), 1.33) for l in fl]) * np.pi * (RC + T) ** 2
ax[1].plot(fl, ms[:, 2] / 1e3, color="#c0392b", label="Mie, absorption")
ax[1].plot(fl, ms[:, 0] / 1e3, color="#1f4e79", label="Mie, extinction")
for d, mk in zip(PLAN, ["^", "s", "D"]):
    ls = [l for l in PLAN[d] if f"{d}|{l}" in cache]
    ax[1].plot(ls, [cache[f"{d}|{l}"]["C_abs"] / 1e3 for l in ls], mk, color="#c0392b", mfc="none", ms=4,
               label=f"DDA, {T/d:.0f} dipoles across shell")
    ax[1].plot(ls, [cache[f"{d}|{l}"]["C_ext"] / 1e3 for l in ls], mk, color="#1f4e79", mfc="none", ms=4)
ax[1].set_xlabel("wavelength, nm"); ax[1].set_ylabel("cross-section, 10³ nm²")
ax[1].set_title("Nanoshell 60/10 nm", fontsize=8.5); ax[1].legend(fontsize=6.5)

# (c) rods: DDA capped cylinders vs Gans spheroids, D = 15 nm
c = sorted((x["AR"], x["FOM_avg"]) for x in scan if x["D"] == 15)
ax[2].plot([a for a, _ in c], [f for _, f in c], "o-", color="#e08000", ms=3, label="DDA, capped cylinder")
ars = np.arange(3.0, 6.5, 0.02)
gf = [gans(808, 15, 15 * a, eps_size(808, leff_rod(15, 15 * a)))["avg_abs"] * 1e-18 / (19.3e6 * rod_volume(15, 15 * a) * 1e-27) for a in ars]
ax[2].plot(ars, gf, "--", color="#7f8c8d", label="Gans/MLWA spheroid (same volume)")
for cc in chk["rod_convergence"]:
    ax[2].plot(3.8, cc["FOM_avg"], "k_", ms=10)
ax[2].set_xlabel("aspect ratio (length / diameter)"); ax[2].set_ylabel("σ_abs(808) / m_Au, m²/g")
ax[2].set_title("Nanorods, D = 15 nm, random orientation\n(ticks: DDA at 1.25, 1.0, 0.75 nm lattice)", fontsize=8.5)
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(ROOT / "figures/fig7_dda_checks.png", dpi=150); plt.close()

res = {}
for d in PLAN:
    for l in PLAN[d]:
        k = f"{d}|{l}"
        if k in cache:
            m = np.array(efficiencies(l, RC, RC + T, 1.45 + 0j, np.sqrt(eps_size(l, leff_shell(RC, RC + T))), 1.33)) * np.pi * (RC + T) ** 2
            res[k] = dict(err_abs=cache[k]["C_abs"] / m[2] - 1, err_ext=cache[k]["C_ext"] / m[0] - 1)
json.dump(res, open(ROOT / "results/dda_vs_mie.json", "w"), indent=1)
print({k: (round(v["err_abs"] * 100), round(v["err_ext"] * 100)) for k, v in res.items()})
