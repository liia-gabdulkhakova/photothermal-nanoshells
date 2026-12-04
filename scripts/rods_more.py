"""Extend the nanorod scan to thicker rods (D = 20, 25 nm), finer aspect-ratio steps around the 808 nm match."""
import sys, pathlib, json, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
sys.path.insert(0, str(ROOT / "scripts"))
from rods import rod_sigma, LASER

out = json.load(open(ROOT / "results/rods_scan.json"))
done = {(x["D"], round(x["L"], 1)) for x in out}
t0 = time.time()
for D in (20, 25):
    for AR in np.arange(3.4, 4.41, 0.1):
        L = round(D * AR, 1)
        if (D, L) in done:
            continue
        r = rod_sigma(D, L, LASER)
        r.update(D=D, L=L, AR=L / D, FOM_avg=r["avg_abs"] * 1e-18 / r["mass_g"],
                 FOM_aligned=r["par_abs"] * 1e-18 / r["mass_g"])
        out.append(r)
        print(f"D={D} L={L} AR={L/D:.2f} FOM_avg={r['FOM_avg']:.2f} N={r['n_dipoles']} t={time.time()-t0:.0f}s", flush=True)
        json.dump(out, open(ROOT / "results/rods_scan.json", "w"), indent=1, default=float)
