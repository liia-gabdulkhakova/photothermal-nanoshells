"""Precompute Mie tables for the interactive page (web/): nanoshells and spheres, per gram of gold."""
import sys, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from mie import efficiencies, eps_size
from mie.gold import leff_shell, leff_sphere

RHO = 19.3e6
lams = np.arange(500, 1101, 5.0)
cores = np.arange(60, 201, 5.0)
shells = np.arange(4, 31, 1.0)
spheres = np.arange(10, 151, 5.0)
abs_s, sca_s = [], []
for dc in cores:
    for t in shells:
        rc, ro = dc / 2, dc / 2 + t
        m = RHO * 4 / 3 * np.pi * (ro ** 3 - rc ** 3) * 1e-27
        q = np.array([efficiencies(l, rc, ro, 1.45 + 0j, np.sqrt(eps_size(l, leff_shell(rc, ro))), 1.33) for l in lams])
        s = q * np.pi * ro ** 2 * 1e-18 / m
        abs_s.append(np.round(s[:, 2], 3).tolist()); sca_s.append(np.round(s[:, 1], 3).tolist())
abs_p, sca_p = [], []
for d in spheres:
    r = d / 2
    m = RHO * 4 / 3 * np.pi * r ** 3 * 1e-27
    q = np.array([efficiencies(l, 0, r, np.sqrt(eps_size(l, leff_sphere(r))), np.sqrt(eps_size(l, leff_sphere(r))), 1.33) for l in lams])
    s = q * np.pi * r ** 2 * 1e-18 / m
    abs_p.append(np.round(s[:, 2], 4).tolist()); sca_p.append(np.round(s[:, 1], 4).tolist())
jc = np.loadtxt(ROOT / "data/au_johnson_christy.csv", delimiter=",", skiprows=1)
comp = json.load(open(ROOT / "results/comparison.json"))
out = dict(lams=lams.tolist(), cores=cores.tolist(), shells=shells.tolist(), shell_abs=abs_s, shell_sca=sca_s,
           spheres=spheres.tolist(), sphere_abs=abs_p, sphere_sca=sca_p,
           jc=[[float(a), float(b), float(c)] for a, b, c in jc],
           rod_dda_over_gans=comp["rods"]["15"]["dda_ideal"] / comp["rods"]["15"]["gans_ideal"])
json.dump(out, open(ROOT / "web/data.json", "w"), separators=(",", ":"))
print(len(json.dumps(out, separators=(",", ":"))) / 1e3, "kB")
