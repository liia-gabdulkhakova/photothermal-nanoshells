"""Gold nanorods (cylinders with hemispherical caps) by DDA: absorption per gram of gold at 808 nm.

Random orientation in tissue: sigma = (sigma_par + 2 sigma_perp) / 3 (dipolar particles).
Scan: diameter D x length L. Also full spectra of the best rod.
Surface-scattering length for the gold dielectric function: L_s = D/2.
Lattice spacing 1 nm (D <= 15 nm) or 1.25 nm (D > 15 nm).
"""
import sys, pathlib, json, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from mie.dda import DDA, lattice
from mie import eps_size
from mie.gold import leff_rod

RHO_AU = 19.3e6
LASER = 808.0


def rod_mask(D, L, d):
    def f(X, Y, Z):
        zc = np.clip(Z, -(L - D) / 2, (L - D) / 2)
        return X ** 2 + Y ** 2 + (Z - zc) ** 2 <= (D / 2) ** 2
    return lattice(f, (D / 2, D / 2, L / 2), d)[0]


def rod_sigma(D, L, lam, d=None):
    d = d or (1.0 if D <= 15 else 1.25)
    m = rod_mask(D, L, d)
    s = DDA(m, d, lam, eps_size(lam, leff_rod(D, L)))
    par, perp = s.solve(pol=2), s.solve(pol=1)
    vol = m.sum() * d ** 3                         # nm^3, as discretised
    return dict(par_abs=par["abs"], perp_abs=perp["abs"], par_ext=par["ext"], perp_ext=perp["ext"],
                avg_abs=(par["abs"] + 2 * perp["abs"]) / 3, avg_ext=(par["ext"] + 2 * perp["ext"]) / 3,
                mass_g=RHO_AU * vol * 1e-27, n_dipoles=int(m.sum()))


if __name__ == "__main__":
    out = []
    t0 = time.time()
    for D in (6, 8, 10, 12, 15, 20, 25):
        for AR in np.arange(2.6, 6.01, 0.2):
            L = round(D * AR, 1)
            r = rod_sigma(D, L, LASER)
            r.update(D=D, L=L, AR=L / D, FOM_avg=r["avg_abs"] * 1e-18 / r["mass_g"],
                     FOM_aligned=r["par_abs"] * 1e-18 / r["mass_g"])
            out.append(r)
            print(f"D={D} L={L} AR={L/D:.2f} FOM_avg={r['FOM_avg']:.2f} aligned={r['FOM_aligned']:.2f} "
                  f"N={r['n_dipoles']} t={time.time()-t0:.0f}s", flush=True)
            json.dump(out, open(ROOT / "results/rods_scan.json", "w"), indent=1, default=float)
