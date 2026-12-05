"""Uncertainty and sensitivity analysis of the main results.

Every poorly known input is drawn from a range taken from the literature or from this project, the whole chain
(optics -> FOM -> gold dose for +6 C in the tumour model of design.py) is recomputed for each draw, and we report
medians and 90 % intervals. Sensitivity: partial rank correlation coefficients (PRCC; Marino et al.,
J. Theor. Biol. 254, 178 (2008)), the usual global method for biomedical models.

Inputs (uniform unless noted):
  A           surface-scattering parameter                     0 .. 2
  shell_cv    nanoshell core-diameter spread (CV)              0.04 .. 0.10
  shell_sd    nanoshell shell-thickness spread, nm              0.5 .. 1.5
  active      optically active gold fraction of real shells     from inverse problem (comparison.json)
  rod_cv      nanorod aspect-ratio spread (CV)                  0.05 .. 0.15
  rod_err     DDA lattice / model error of the rod optimum      -5 % .. +5 %  (convergence + Gans difference)
  kappa       tissue thermal conductivity, W/m/K               0.45 .. 0.60
  perf        perfusion, 1/s                                   log-uniform 3e-4 .. 3e-3
  mu_eff      effective attenuation at 808 nm, 1/cm            1.5 .. 3.0
  a_t         tumour radius, mm                                 3 .. 7
  gold data   bulk optical constants: Johnson & Christy 1972, Olmon et al. 2012 (evaporated),
              McPeak et al. 2015, one third of the draws each (categorical; reported per data set,
              not in the PRCC)
"""
import sys, pathlib, json, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.stats import rankdata
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mie import efficiencies, eps_size
from mie import gold
from mie.gold import leff_shell, leff_rod
from mie.spheroid import cross_sections as gans, rod_volume

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
LAM, RHO, I, DT, RHO_C = 808.0, 19.3e6, 1.0e4, 6.0, 4.0e6
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
GX, GW = np.polynomial.hermite_e.hermegauss(7)
GW = GW / GW.sum()
comp = json.load(open(ROOT / "results/comparison.json"))
rod15 = comp["rods"]["15"]
DDA_OVER_GANS = rod15["dda_ideal"] / rod15["gans_ideal"]          # anchors the Gans model to the DDA optimum
GANS_AR = rod15["gans_AR"]

RANGES = {"A": (0, 2), "shell_cv": (0.04, 0.10), "shell_sd": (0.5, 1.5), "active": tuple(comp["shell_opt"]["active_fraction"]),
          "rod_cv": (0.05, 0.15), "rod_err": (-0.05, 0.05), "kappa": (0.45, 0.60),
          "log10_perf": (np.log10(3e-4), np.log10(3e-3)), "mu_eff": (1.5, 3.0), "a_t_mm": (3, 7)}


def shell_fom(dc, t, A, cv, sd):
    S = M = 0.0
    for x, wx in zip(GX, GW):
        for y, wy in zip(GX, GW):
            rc = dc * (1 + cv * x) / 2
            tt = max(t + sd * y, 3.0)
            q = efficiencies(LAM, rc, rc + tt, 1.45 + 0j, np.sqrt(eps_size(LAM, leff_shell(rc, rc + tt), A)), 1.33)
            S += wx * wy * q[2] * np.pi * (rc + tt) ** 2
            M += wx * wy * RHO * 4 / 3 * np.pi * ((rc + tt) ** 3 - rc ** 3) * 1e-27
    return S * 1e-18 / M


def rod_fom(D, AR0, A, cv):
    S = M = 0.0
    for x, w in zip(GX, GW):
        AR = AR0 * (1 + cv * x)
        S += w * gans(LAM, D, D * AR, eps_size(LAM, leff_rod(D, D * AR), A))["avg_abs"]
        M += w * RHO * rod_volume(D, D * AR) * 1e-27
    return S * 1e-18 / M * DDA_OVER_GANS


def dose(fom, kappa, perf, mu_eff_cm, a_mm):
    a = a_mm * 1e-3
    mu = mu_eff_cm * 100
    fl = (1 - np.exp(-mu * 2 * a)) / (mu * 2 * a)
    m = np.sqrt(perf * RHO_C / kappa)
    dTc_per_q = (1 - (1 + m * a) * np.exp(-m * a)) / (RHO_C * perf)
    return DT / (fom * I * fl * dTc_per_q)                    # g/m^3 = ug/g tissue


rng = np.random.default_rng(2026)
X = {k: rng.uniform(lo, hi, N) for k, (lo, hi) in RANGES.items()}
out = {k: np.zeros(N) for k in ["fom_shell", "fom_shell_real", "fom_hirsch", "fom_rod",
                                "dose_shell", "dose_shell_real", "dose_hirsch", "dose_rod", "ratio_rod_shell_real"]}
t0 = time.time()
DATASETS = list(gold.DATASETS)
au_idx = rng.integers(0, len(DATASETS), N)
for i in range(N):
    gold.use_dataset(DATASETS[au_idx[i]])
    A = X["A"][i]
    fs = shell_fom(90, 7, A, X["shell_cv"][i], X["shell_sd"][i])
    fh = shell_fom(110, 10, A, X["shell_cv"][i], X["shell_sd"][i])
    fr = rod_fom(15, GANS_AR, A, X["rod_cv"][i]) * (1 + X["rod_err"][i])
    tissue = (X["kappa"][i], 10 ** X["log10_perf"][i], X["mu_eff"][i], X["a_t_mm"][i])
    out["fom_shell"][i], out["fom_hirsch"][i], out["fom_rod"][i] = fs, fh, fr
    out["fom_shell_real"][i] = fs * X["active"][i]
    for k, f in [("shell", fs), ("shell_real", fs * X["active"][i]), ("hirsch", fh), ("rod", fr)]:
        out["dose_" + k][i] = dose(f, *tissue)
    out["ratio_rod_shell_real"][i] = fr / (fs * X["active"][i])
    if i % 250 == 0:
        print(f"{i}/{N} {time.time()-t0:.0f}s", flush=True)


def prcc(Xm, y):
    R = np.column_stack([rankdata(c) for c in Xm.T]); ry = rankdata(y)
    res = []
    for j in range(R.shape[1]):
        Z = np.column_stack([np.ones(len(y)), np.delete(R, j, axis=1)])
        ex = R[:, j] - Z @ np.linalg.lstsq(Z, R[:, j], rcond=None)[0]
        ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        res.append(float(np.corrcoef(ex, ey)[0, 1]))
    return res


Xm = np.column_stack([X[k] for k in RANGES])
summary = {}
for k, v in out.items():
    summary[k] = dict(median=float(np.median(v)), p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)))
summary["P_rod_better_than_ideal_shell"] = float(np.mean(out["fom_rod"] > out["fom_shell"]))
summary["P_rod_better_than_real_shell"] = float(np.mean(out["ratio_rod_shell_real"] > 1))
summary["P_optimum_shell_better_than_hirsch"] = float(np.mean(out["fom_shell"] > out["fom_hirsch"]))
summary["by_gold_data"] = {d: {k: float(np.median(out[k][au_idx == j])) for k in
                               ["fom_rod", "fom_shell", "fom_shell_real", "ratio_rod_shell_real"]} |
                              {"P_rod_better_than_real_shell": float(np.mean(out["ratio_rod_shell_real"][au_idx == j] > 1)),
                               "n": int(np.sum(au_idx == j))}
                           for j, d in enumerate(DATASETS)}
gold.use_dataset("johnson_christy")
sens = {y: dict(zip(RANGES, prcc(Xm, out[y]))) for y in ["dose_shell", "dose_rod", "ratio_rod_shell_real"]}
json.dump(dict(N=N, ranges={k: list(v) for k, v in RANGES.items()}, summary=summary, prcc=sens),
          open(ROOT / "results/uncertainty.json", "w"), indent=1)
print(json.dumps(summary, indent=1)); print(json.dumps(sens, indent=1))

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
cols = {"rod": "#e08000", "shell": "#1f4e79", "shell_real": "#5d8aa8", "hirsch": "#2e86c1"}
names = {"rod": "nanorod 15×57", "shell": "nanoshell 90/7 (ideal)", "shell_real": "nanoshell 90/7 (real gold)",
         "hirsch": "nanoshell 110/10"}
bins = np.geomspace(1, 300, 70)
for k in ["rod", "shell", "shell_real", "hirsch"]:
    ax[0].hist(out["dose_" + k], bins=bins, histtype="step", lw=1.5, color=cols[k], label=names[k])
ax[0].set_xscale("log"); ax[0].set_xlabel("gold dose for +6 °C, µg per g of tissue"); ax[0].set_ylabel("count")
ax[0].legend(fontsize=7); ax[0].set_title(f"Dose distribution ({N} random draws)", fontsize=9)

r = out["ratio_rod_shell_real"]
ax[1].hist(r, bins=50, color="#7f8c8d")
ax[1].axvline(1, color="k", lw=0.8)
ax[1].set_xlabel("FOM nanorod / FOM real nanoshell")
ax[1].set_title(f"Rods better in {100*summary['P_rod_better_than_real_shell']:.0f} % of draws "
                f"(vs ideal shells: {100*summary['P_rod_better_than_ideal_shell']:.0f} %)", fontsize=9)

lab = {"A": "surface damping A", "shell_cv": "shell core spread", "shell_sd": "shell thickness spread",
       "active": "active gold fraction", "rod_cv": "rod aspect-ratio spread", "rod_err": "rod model error",
       "kappa": "tissue conductivity", "log10_perf": "perfusion", "mu_eff": "light attenuation",
       "a_t_mm": "tumour size"}
keys = list(RANGES)
yy = np.arange(len(keys))
w = 0.38
ax[2].barh(yy + w / 2, [sens["dose_shell"][k] for k in keys], height=w, color="#1f4e79", label="dose, nanoshell")
ax[2].barh(yy - w / 2, [sens["ratio_rod_shell_real"][k] for k in keys], height=w, color="#e08000",
           label="rod / real shell")
ax[2].set_yticks(yy); ax[2].set_yticklabels([lab[k] for k in keys], fontsize=7.5)
ax[2].axvline(0, color="k", lw=0.6); ax[2].set_xlim(-1, 1)
ax[2].set_xlabel("partial rank correlation (PRCC)"); ax[2].legend(fontsize=7, loc="lower right")
ax[2].set_title("What the answer depends on", fontsize=9)
plt.tight_layout(); plt.savefig(ROOT / "figures/fig8_uncertainty.png", dpi=150); plt.close()
