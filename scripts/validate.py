"""Checks of the Mie code before it is used for anything.

1. Bohren & Huffman reference case (BHMIE): m = 1.55, x = 5.213 -> Qext = Qsca = 3.1054.
2. A core-shell sphere whose core and shell are the same material equals a homogeneous sphere.
3. Small-particle (Rayleigh / quasi-static) limit: Qabs -> 4 x Im[(m^2-1)/(m^2+2)].
4. Large non-absorbing sphere: Qext -> 2 (extinction paradox).
5. Literature: Au spheres 20-80 nm in water peak at ~520-550 nm (Jain et al. 2006);
   silica-gold nanoshell, 110 nm core diameter + 10 nm shell -> strongest absorption ~820 nm (Hirsch et al. 2003).
6. Gans spheroid in the sphere limit vs Mie (10 nm radius sphere, 520 and 808 nm).
7. Monte Carlo: van de Hulst slab used to validate MCML (mu_a = 10, mu_s = 90 /cm, g = 0.75, d = 0.2 mm, n = 1):
   Rd = 0.09739, Tt = 0.66096. 10 runs of 200 000 photons, mean and standard error.
8. Bioheat: uniformly heated sphere in perfused tissue, steady state vs the analytic Pennes solution.
"""
import sys, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from mie import sphere, efficiencies, spectrum, eps_size
from mie.gold import leff_shell, leff_sphere

out = {}
q = sphere(632.8, 525.0, 1.55 + 0j, 1.0)
out["BH_reference_Qext"] = (q[0], 3.1054)

m = 0.2 + 3.5j
a, b = sphere(500, 40, m), efficiencies(500, 25, 40, m, m)
out["coated_equals_homogeneous_max_diff"] = float(np.max(np.abs(np.array(a) - np.array(b))))

mm, r, lam = 1.5 + 0.1j, 2.0, 550.0
x = 2 * np.pi * r / lam
out["rayleigh_Qabs"] = (sphere(lam, r, mm, 1.0)[2], 4 * x * ((mm ** 2 - 1) / (mm ** 2 + 2)).imag)

out["large_sphere_Qext_x200"] = sphere(500, 200 * 500 / (2 * np.pi), 1.33 + 0j, 1.0)[0]

lams = np.arange(400, 1101, 1.0)
for d in (20, 40, 80):
    s = spectrum(lams, 0, d / 2, 0, lambda l: eps_size(l, leff_sphere(d / 2)))
    out[f"Au_sphere_{d}nm_peak_nm"] = float(lams[np.argmax(s[:, 0])])
s = spectrum(lams, 55, 65, 2.04, lambda l: eps_size(l, leff_shell(55, 65)))
out["Hirsch_shell_110_10_peak_nm"] = (float(lams[np.argmax(s[:, 2])]), 820)

from mie.spheroid import cross_sections
dev = []
for lam in (520.0, 808.0):
    e = eps_size(lam, 10)
    g = cross_sections(lam, 20, 20.0001, e)
    q = np.array(efficiencies(lam, 0, 10, np.sqrt(e), np.sqrt(e))) * np.pi * 100
    dev.append(g["par_abs"] / q[2] - 1)
out["gans_sphere_limit_rel_dev_520_808"] = dev

from mie.mc import run, Homogeneous
rd, tt = [], []
for seed in range(10):
    r = run(200_000, Homogeneous(10.0, 90.0, 0.75), n_tissue=1.0, n_out=1.0, thickness=0.02, seed=100 + seed)
    rd.append(r["Rd"]); tt.append(r["Tt"])
out["mc_slab_Rd_mean_se_ref"] = (float(np.mean(rd)), float(np.std(rd, ddof=1) / np.sqrt(10)), 0.09739)
out["mc_slab_Tt_mean_se_ref"] = (float(np.mean(tt)), float(np.std(tt, ddof=1) / np.sqrt(10)), 0.66096)

from mie.heat import solve
a, zc, q0, k, perf = 3e-3, 15e-3, 1e5, 0.5, 4e3
e = np.arange(0, 0.03001, 0.0005)
c = 0.5 * (e[1:] + e[:-1])
R, Z = np.meshgrid(c, c, indexing="ij")
qh = np.where(R ** 2 + (Z - zc) ** 2 <= a ** 2, q0, 0.0)
_, rec, _ = solve(qh, e, e, 3000, dt=50, k=k, perf=perf, record_points=[(0, zc)], record_every=500, h=1e9)
mm_ = np.sqrt(perf / k)
out["bioheat_sphere_rel_dev"] = float(rec[-1, 0] / (q0 / perf * (1 - (1 + mm_ * a) * np.exp(-mm_ * a))) - 1)

(ROOT / "results").mkdir(exist_ok=True)
json.dump(out, open(ROOT / "results/validation.json", "w"), indent=1, default=float)
for k, v in out.items():
    print(f"{k:38s} {v}")
