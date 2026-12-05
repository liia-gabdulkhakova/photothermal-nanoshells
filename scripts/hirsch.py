"""Reproduce the in vivo heating of Hirsch et al., PNAS 100, 13549 (2003) with
Mie (particles) + Monte Carlo (light in tissue) + Pennes (heat).

Experiment: SCID mice, s.c. tumours ~1.0 cm, nanoshells (110 nm core, 10 nm shell) injected interstitially,
820 nm, 4 W/cm^2, 5 mm spot, 4-6 min; MR thermometry ~2.5 mm below the skin.
Measured temperature rise: nanoshells 37.4 +/- 6.6 C; controls (no nanoshells) 4.7-9.1 C in six mice (Table 1),
mean 7.4 C. The nanoshell concentration injected in vivo (20-50 uL) was not reported.

Step 1 (no free parameters for the particles): the control experiment tests the tissue optics + bioheat model.
Step 2: the nanoshell experiment is used to infer the particle concentration in the tumour that the model needs,
which is then compared with what was injected.
"""
import sys, pathlib, json, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mie import efficiencies, asymmetry, eps_size
from mie.gold import leff_shell
from mie.mc import run, Homogeneous, SphereInTissue
from mie.heat import solve

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
LAM, I, BEAM_R = 820.0, 4.0e4, 2.5e-3            # nm, W/m^2, m
P = I * np.pi * BEAM_R ** 2
T_EXPO, DEPTH = 300.0, 2.5e-3                     # s (middle of 4-6 min), m
TUMOUR_R, TUMOUR_ZC = 5.0e-3, 5.5e-3              # 1 cm tumour just under ~0.5 mm of skin
N_PH = 150_000

# nanoshell optics at 820 nm
rc, t = 55.0, 10.0
q = efficiencies(LAM, rc, rc + t, 1.45 + 0j, np.sqrt(eps_size(LAM, leff_shell(rc, rc + t))), 1.33)
area = np.pi * (rc + t) ** 2 * 1e-14                # cm^2
sig_abs, sig_sca = q[2] * area, q[1] * area        # cm^2
g_np = asymmetry(LAM, rc, rc + t, 1.45 + 0j, np.sqrt(eps_size(LAM, leff_shell(rc, rc + t))), 1.33)

# grids (MC tallies in cm; heat in m)
mc_r = np.arange(0, 1.5001, 0.025)
mc_z = np.arange(0, 2.0001, 0.025)
h_r = np.arange(0, 0.025001, 0.00025)
h_z = np.arange(0, 0.030001, 0.00025)


def heat_from_A(A, perf):
    q = np.zeros((len(h_r) - 1, len(h_z) - 1))
    V = np.pi * (mc_r[1:] ** 2 - mc_r[:-1] ** 2)[:, None] * np.diff(mc_z)[None, :] * 1e-6     # m^3
    q[: A.shape[0], : A.shape[1]] = A * P / V
    times, rec, _ = solve(q, h_r, h_z, T_EXPO, dt=2.0, perf=perf, record_points=[(0.0, DEPTH)], record_every=10.0)
    return times, rec[:, 0]


def simulate(tissue, conc_per_ml, perf, seed=1):
    if conc_per_ml > 0:
        opt = SphereInTissue(tissue, (conc_per_ml * sig_abs, conc_per_ml * sig_sca, g_np),
                             TUMOUR_R * 100, TUMOUR_ZC * 100)
    else:
        opt = Homogeneous(*tissue)
    r = run(N_PH, opt, n_tissue=1.37, beam_radius=BEAM_R * 100, r_edges=mc_r, z_edges=mc_z, seed=seed)
    times, T = heat_from_A(r["A"], perf)
    return times, T, r


if __name__ == "__main__":
    out = dict(particle=dict(sigma_abs_cm2=sig_abs, sigma_sca_cm2=sig_sca, g=g_np))
    tissue0 = (0.3, 100.0, 0.9)          # mu_a, mu_s (1/cm), g at 820 nm, soft tissue
    perf0 = 1e-3 * 4.0e6
    t0 = time.time()
    # ---- step 1: controls, with a spread of plausible tissue parameters
    ctrl = {}
    for name, tis, pf in [("baseline", tissue0, perf0),
                          ("mu_a 0.15", (0.15, 100.0, 0.9), perf0), ("mu_a 0.5", (0.5, 100.0, 0.9), perf0),
                          ("mu_s' 5", (0.3, 50.0, 0.9), perf0), ("mu_s' 15", (0.3, 150.0, 0.9), perf0),
                          ("perfusion x0.5", tissue0, perf0 / 2), ("perfusion x2", tissue0, perf0 * 2)]:
        times, T, r = simulate(tis, 0, pf)
        ctrl[name] = dict(dT_end=float(T[-1]), times=times.tolist(), T=T.tolist(), absorbed=r["absorbed"], Rd=r["Rd"])
        print(f"control {name:15s} dT(2.5 mm, 5 min) = {T[-1]:.1f} C   ({time.time()-t0:.0f}s)", flush=True)
    out["controls"] = ctrl
    # ---- step 2: nanoshell concentration scan
    scan = []
    for c in [1e8, 3e8, 1e9, 3e9, 1e10]:
        times, T, r = simulate(tissue0, c, perf0)
        scan.append(dict(conc_per_ml=c, dT_end=float(T[-1]), times=times.tolist(), T=T.tolist(), absorbed=r["absorbed"]))
        print(f"nanoshells {c:.0e}/mL: dT = {T[-1]:.1f} C   ({time.time()-t0:.0f}s)", flush=True)
    out["scan"] = scan
    cs = np.array([s["conc_per_ml"] for s in scan]); dts = np.array([s["dT_end"] for s in scan])
    inv = lambda target: float(10 ** np.interp(target, dts, np.log10(cs)))
    out["inferred_conc_per_ml"] = dict(mean=inv(37.4), low=inv(37.4 - 6.6), high=inv(37.4 + 6.6))
    json.dump(out, open(ROOT / "results/hirsch.json", "w"), indent=1, default=float)
    print(json.dumps(out["inferred_conc_per_ml"]))
