"""Inverse problem on real batches: what geometry do the measured optical data imply, and how does it compare with TEM?

Data: nanoComposix certificates of analysis (TEM sizes, peak wavelength, max OD at 1 cm, gold mass by ICP-MS):
  * 800 nm nanoshells, PVP, lot DAG2471: core 119.7 +/- 8.8 nm, total 152.7 +/- 6.8 nm, lambda_max 793 nm, OD 25.13, Au 1.09 mg/mL
  * 660 nm nanoshells, PVP, lot WTJ0542: core 78 +/- 5 nm, total 117 +/- 8 nm, lambda_max 669 nm, OD 1.9, Au 0.054 mg/mL
  * 150 nm nanoshells, NHS, lot JMW2297: core 118 +/- 5 nm, total 148 +/- 6 nm, lambda_max 816 nm (no Au mass given)
  * 40 nm Au spheres, lot JAW0053 (control case): 40 nm, CV 7 %, lambda_max 526 nm, OD 10.0, Au 0.45 mg/mL
Mass extinction coefficient: k_m = OD * ln(10) / (c_Au * 1 cm)  [cm^2/g] -> sigma_ext / m_Au of one particle.

Steps: (1) forward model with the TEM sizes and their spread; (2) shell thickness that reproduces lambda_max with
the TEM core; (3) core and shell that reproduce both lambda_max and k_m.
"""
import sys, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq, least_squares
from mie import efficiencies, eps_size
from mie.gold import leff_shell, leff_sphere

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
RHO = 19.3          # g/cm^3
N_SIO2 = 1.45
LN10 = np.log(10)

BATCHES = [
    dict(name="800 nm shells (DAG2471)", core=119.7, core_sd=8.8, total=152.7, lam=793, od=25.13, au=1.09e-3),
    dict(name="660 nm shells (WTJ0542)", core=78.0, core_sd=5.0, total=117.0, lam=669, od=1.9, au=0.054e-3),
    dict(name="NHS shells (JMW2297)", core=118.0, core_sd=5.0, total=148.0, lam=816, od=None, au=None),
]
SPHERE = dict(name="40 nm spheres (JAW0053)", d=40.0, cv=0.07, lam=526, od=10.0, au=0.45e-3)
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(7)
GH_W = GH_W / GH_W.sum()


def shell_ext(lam, d_core, t, A=1.0):
    rc = d_core / 2
    q = efficiencies(lam, rc, rc + t, N_SIO2 + 0j, np.sqrt(eps_size(lam, leff_shell(rc, rc + t), A)), 1.33)
    sig = q[0] * np.pi * ((rc + t) * 1e-7) ** 2                     # cm^2
    m = RHO * 4 / 3 * np.pi * (((rc + t) * 1e-7) ** 3 - (rc * 1e-7) ** 3)
    return sig, m


def ensemble(lams, d_core, sd, t, A=1.0):
    """extinction per gram of gold for a Gaussian distribution of core diameters, fixed shell."""
    S = np.zeros(len(lams)); M = 0.0
    for x, w in zip(GH_X, GH_W):
        dc = d_core + sd * x
        s = np.array([shell_ext(l, dc, t, A)[0] for l in lams])
        S += w * s; M += w * shell_ext(500, dc, t, A)[1]
    return S / M


def peak(lams, y):
    i = int(np.argmax(y))
    if 0 < i < len(y) - 1:
        y0, y1, y2 = y[i - 1:i + 2]
        return lams[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (lams[1] - lams[0]), y1
    return lams[i], y[i]


def lam_and_km(d_core, sd, t, A=1.0, window=(550, 1100)):
    lams = np.arange(window[0], window[1], 4.0)
    y = ensemble(lams, d_core, sd, t, A)
    lp, _ = peak(lams, y)
    fine = np.arange(lp - 12, lp + 12.1, 2.0)
    return peak(fine, ensemble(fine, d_core, sd, t, A))


out = {"batches": []}
# ---------- control: spheres
lams = np.arange(480, 600, 1.0)
S = np.zeros(len(lams)); M = 0
for x, w in zip(GH_X, GH_W):
    d = SPHERE["d"] * (1 + SPHERE["cv"] * x)
    m_ = np.sqrt(eps_size(lams, leff_sphere(d / 2)))
    s = np.array([efficiencies(l, 0, d / 2, mm, mm, 1.33)[0] for l, mm in zip(lams, m_)]) * np.pi * (d / 2 * 1e-7) ** 2
    S += w * s; M += w * RHO * 4 / 3 * np.pi * (d / 2 * 1e-7) ** 3
lp, km = peak(lams, S / M)
out["sphere_control"] = dict(lam_model=lp, lam_meas=SPHERE["lam"], km_model=km,
                             km_meas=SPHERE["od"] * LN10 / SPHERE["au"])

for b in BATCHES:
    r = dict(name=b["name"], core_TEM=b["core"], shell_TEM=(b["total"] - b["core"]) / 2, lam_meas=b["lam"])
    r["km_meas"] = b["od"] * LN10 / b["au"] if b["au"] else None
    # (1) forward with TEM sizes
    r["lam_model_TEM"], r["km_model_TEM"] = lam_and_km(b["core"], b["core_sd"], r["shell_TEM"])
    # (2) shell thickness reproducing lambda_max with TEM core, for A = 0, 1, 2
    r["shell_optical"] = {}
    for A in (0.0, 1.0, 2.0):
        f = lambda t: lam_and_km(b["core"], b["core_sd"], t, A)[0] - b["lam"]
        try:
            r["shell_optical"][str(A)] = brentq(f, 5.0, r["shell_TEM"] + 5, xtol=0.05)
        except ValueError:
            r["shell_optical"][str(A)] = None
    # how much of the gold "works" optically: measured k_m vs the k_m of the smooth optical shell
    t_opt = r["shell_optical"]["1.0"]
    r["km_model_optical_shell"] = lam_and_km(b["core"], b["core_sd"], t_opt)[1]
    if b["au"]:
        r["active_gold_fraction_from_km"] = r["km_meas"] / r["km_model_optical_shell"]
    rc = b["core"] / 2
    r["gold_mass_ratio_optical_vs_TEM"] = ((rc + t_opt) ** 3 - rc ** 3) / ((rc + r["shell_TEM"]) ** 3 - rc ** 3)
    # (3) core + shell from lambda_max and k_m
    if b["au"]:
        def res(p):
            lp, km = lam_and_km(p[0], b["core_sd"], p[1])
            return [(lp - b["lam"]) / 3.0, (km - r["km_meas"]) / (0.05 * r["km_meas"])]
        sol = least_squares(res, [b["core"], r["shell_optical"]["1.0"]], bounds=([40, 4], [200, 30]),
                            diff_step=0.02)
        J = sol.jac
        cov = np.linalg.pinv(J.T @ J)
        r["core_and_shell_from_optics"] = dict(core=sol.x[0], shell=sol.x[1],
                                               core_err=float(np.sqrt(cov[0, 0])), shell_err=float(np.sqrt(cov[1, 1])),
                                               residuals=[float(x) for x in sol.fun])
    out["batches"].append(r)
    print(json.dumps(r, default=float), flush=True)
print(json.dumps(out["sphere_control"], default=float))

# literature check: US patent 7,371,457 (Halas, West et al.): TEM shells 20, 26, 29, 33 nm vs theoretical 14, 17, 24, 30 nm
out["patent_7371457_TEM_minus_optical_nm"] = [6, 9, 5, 3]

# ---------- figure
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
lams = np.arange(550, 1100, 4.0)
cols = ["#1f4e79", "#c0392b", "#2e86c1"]
for b, r, c in zip(BATCHES, out["batches"], cols):
    yT = ensemble(lams, b["core"], b["core_sd"], r["shell_TEM"])
    yO = ensemble(lams, b["core"], b["core_sd"], r["shell_optical"]["1.0"])
    ax[0].plot(lams, yT / 1e4, color=c, ls=":", lw=1)
    ax[0].plot(lams, yO / 1e4, color=c, label=f"{b['name']}")
    ax[0].axvline(b["lam"], color=c, lw=0.6, ls="--")
    if r["km_meas"]:
        ax[0].plot(b["lam"], r["km_meas"] / 1e4, "o", color=c, mfc="none", ms=7)
ax[0].set_xlabel("wavelength, nm"); ax[0].set_ylabel("extinction per gram of gold, m²/g")
ax[0].set_title("Dotted: TEM shell. Solid: optical shell. Circles/dashed: measured")
ax[0].legend(fontsize=7)
x = np.arange(len(BATCHES))
tem = [r["shell_TEM"] for r in out["batches"]]
opt = [r["shell_optical"]["1.0"] for r in out["batches"]]
lo = [min(r["shell_optical"].values()) for r in out["batches"]]
hi = [max(r["shell_optical"].values()) for r in out["batches"]]
ax[1].bar(x - 0.18, tem, 0.36, color="0.7", label="TEM (vendor)")
ax[1].bar(x + 0.18, opt, 0.36, color="#1f4e79", label="from the measured peak (A = 0…2)",
          yerr=[np.array(opt) - np.array(lo), np.array(hi) - np.array(opt)], capsize=3)
ax[1].set_xticks(x); ax[1].set_xticklabels([b["name"].split(" (")[0] for b in BATCHES], fontsize=8)
ax[1].set_ylabel("gold shell thickness, nm"); ax[1].legend(fontsize=7)
ax[1].set_title("Optical shell is thinner than the TEM shell")
plt.tight_layout(); plt.savefig(ROOT / "figures/fig6_inverse.png", dpi=150); plt.close()
json.dump(out, open(ROOT / "results/inverse.json", "w"), indent=1, default=float)
