"""DDA accuracy checks used to put error bars on the nanorod results.

1. Solid gold spheres (compact particles, like rods): DDA vs exact Mie, same volume.
2. Lattice convergence for the best nanorod at 808 nm: spacing 1.25, 1.0, 0.75 nm.
"""
import sys, pathlib, json, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from mie import efficiencies, eps_size
from mie.dda import DDA, lattice
from rods import rod_sigma

out = {"spheres": [], "rod_convergence": []}
t0 = time.time()
for D, d in [(20, 1.0), (20, 0.67), (40, 1.25)]:
    mask = lattice(lambda X, Y, Z: X ** 2 + Y ** 2 + Z ** 2 <= (D / 2) ** 2, (D / 2,) * 3, d)[0]
    r_eq = (3 * mask.sum() * d ** 3 / (4 * np.pi)) ** (1 / 3)
    for lam in (520.0, 808.0):
        eps = eps_size(lam, D / 2 * 4 / 3)  # 4V/S of a sphere
        s = DDA(mask, d, lam, eps).solve(pol=2)
        q = np.array(efficiencies(lam, 0.0, r_eq, np.sqrt(eps), np.sqrt(eps), 1.33)) * np.pi * r_eq ** 2
        rec = dict(D=D, d=d, lam=lam, N=int(mask.sum()), dda_abs=s["abs"], mie_abs=q[2], dda_ext=s["ext"], mie_ext=q[0],
                   err_abs=s["abs"] / q[2] - 1, err_ext=s["ext"] / q[0] - 1)
        out["spheres"].append(rec)
        print(f"sphere D={D} d={d} lam={lam:.0f} N={rec['N']} abs err {rec['err_abs']*100:+.1f}% ext err {rec['err_ext']*100:+.1f}% "
              f"t={time.time()-t0:.0f}s", flush=True)
for d in (1.25, 1.0, 0.75):
    r = rod_sigma(15, 57.0, 808.0, d=d)
    fom = r["avg_abs"] * 1e-18 / r["mass_g"]
    out["rod_convergence"].append(dict(d=d, FOM_avg=fom, N=r["n_dipoles"]))
    print(f"rod 15x57 d={d} FOM={fom:.2f} N={r['n_dipoles']} t={time.time()-t0:.0f}s", flush=True)
json.dump(out, open(ROOT / "results/dda_checks.json", "w"), indent=1, default=float)
