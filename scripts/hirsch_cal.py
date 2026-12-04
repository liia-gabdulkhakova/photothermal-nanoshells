"""Second pass of the Hirsch et al. comparison: tissue absorption calibrated on the controls.

The controls (no particles) fix the only poorly known tissue parameter, mu_a at 820 nm. Then the nanoshell scan is
repeated with that mu_a and the concentration needed for the measured 37.4 +/- 6.6 C is inferred.
Appends to results/hirsch.json.
"""
import sys, pathlib, json, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from hirsch import simulate

out = json.load(open(ROOT / "results/hirsch.json"))
perf0 = 1e-3 * 4.0e6
t0 = time.time()
cal = {}
for mua in (0.05, 0.1):
    times, T, r = simulate((mua, 100.0, 0.9), 0, perf0)
    cal[mua] = dict(dT_end=float(T[-1]), times=times.tolist(), T=T.tolist())
    print(f"control mu_a {mua}: dT = {T[-1]:.1f} C ({time.time()-t0:.0f}s)", flush=True)
out["controls_cal"] = {str(k): v for k, v in cal.items()}
# mu_a that reproduces the mean control (7.4 C): interpolate over all control runs with mu_s=100, base perfusion
pts = sorted([(0.05, cal[0.05]["dT_end"]), (0.1, cal[0.1]["dT_end"]),
              (0.15, out["controls"]["mu_a 0.15"]["dT_end"]), (0.3, out["controls"]["baseline"]["dT_end"]),
              (0.5, out["controls"]["mu_a 0.5"]["dT_end"])])
mua_fit = float(np.interp(7.4, [p[1] for p in pts], [p[0] for p in pts]))
out["mu_a_fit_to_controls"] = mua_fit
print("mu_a fitted to controls:", mua_fit, flush=True)
scan = []
for c in [3e8, 1e9, 3e9, 1e10, 3e10]:
    times, T, r = simulate((mua_fit, 100.0, 0.9), c, perf0)
    scan.append(dict(conc_per_ml=c, dT_end=float(T[-1]), times=times.tolist(), T=T.tolist(), absorbed=r["absorbed"]))
    print(f"calibrated, {c:.0e}/mL: dT = {T[-1]:.1f} C ({time.time()-t0:.0f}s)", flush=True)
out["scan_cal"] = scan
cs = np.array([s["conc_per_ml"] for s in scan]); dts = np.array([s["dT_end"] for s in scan])
inv = lambda target: float(10 ** np.interp(target, dts, np.log10(cs)))
out["inferred_conc_cal"] = dict(mean=inv(37.4), low=inv(37.4 - 6.6), high=inv(37.4 + 6.6))
json.dump(out, open(ROOT / "results/hirsch.json", "w"), indent=1, default=float)
print(out["inferred_conc_cal"])
