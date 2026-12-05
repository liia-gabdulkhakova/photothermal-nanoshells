"""Checks of the Mie code before it is used for anything.

1. Bohren & Huffman reference case (BHMIE): m = 1.55, x = 5.213 -> Qext = Qsca = 3.1054.
2. A core-shell sphere whose core and shell are the same material equals a homogeneous sphere.
3. Small-particle (Rayleigh / quasi-static) limit: Qabs -> 4 x Im[(m^2-1)/(m^2+2)].
4. Large non-absorbing sphere: Qext -> 2 (extinction paradox).
5. Literature: Au spheres 20-80 nm in water peak at ~520-550 nm (Jain et al. 2006);
   silica-gold nanoshell, 110 nm core diameter + 10 nm shell -> strongest absorption ~820 nm (Hirsch et al. 2003).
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
out["Hirsch_shell_55_10_peak_nm"] = (float(lams[np.argmax(s[:, 2])]), 820)

(ROOT / "results").mkdir(exist_ok=True)
json.dump(out, open(ROOT / "results/validation.json", "w"), indent=1, default=float)
for k, v in out.items():
    print(f"{k:38s} {v}")
