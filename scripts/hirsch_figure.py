"""Figure for the comparison with Hirsch et al. (2003): results/hirsch.json -> figures/fig5_hirsch.png"""
import pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
h = json.load(open(ROOT / "results/hirsch.json"))
AU_PER_SHELL = 19.3 * 4 / 3 * np.pi * (65.0 ** 3 - 55.0 ** 3) * 1e-21 * 1e6     # ug per nanoshell
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))

names = list(h["controls"]) + [f"mu_a {k}" for k in h["controls_cal"]]
vals = [h["controls"][n]["dT_end"] for n in h["controls"]] + [v["dT_end"] for v in h["controls_cal"].values()]
lab = [n.replace("mu_a", "μa").replace("mu_s'", "μs'") for n in names]
lab = [("baseline (μa 0.3, μs' 10 /cm)" if n == "baseline" else n) + (" /cm" if n.startswith("μa") or n.startswith("μs") else "")
       for n in lab]
o = np.argsort(vals)
ax[0].barh(np.arange(len(vals)), np.array(vals)[o], color="#7f8c8d")
ax[0].set_yticks(np.arange(len(vals))); ax[0].set_yticklabels(np.array(lab)[o], fontsize=7)
ax[0].axvspan(4.7, 9.1, color="#27ae60", alpha=0.2, lw=0, label="measured, 6 mice (4.7–9.1 °C)")
ax[0].set_xlabel("ΔT at 2.5 mm after 5 min, °C"); ax[0].legend(fontsize=7, loc="lower right")
ax[0].set_title("Controls (no particles): fixes tissue absorption", fontsize=8.5)

for key, lbl, col in [("scan", "μa = 0.3 /cm (literature baseline)", "#95a5a6"),
                      ("scan_cal", f"μa = {h['mu_a_fit_to_controls']:.2f} /cm (fitted to controls)", "#1f4e79")]:
    c = [s["conc_per_ml"] for s in h[key]]; d = [s["dT_end"] for s in h[key]]
    ax[1].semilogx(c, d, "o-", color=col, label=lbl, ms=4)
ax[1].axhspan(37.4 - 6.6, 37.4 + 6.6, color="#c0392b", alpha=0.15, lw=0, label="measured with nanoshells (37.4 ± 6.6 °C)")
ax[1].set_xlabel("nanoshells per mL in the tumour"); ax[1].set_ylabel("ΔT at 2.5 mm, °C")
sec = ax[1].secondary_xaxis("top", functions=(lambda c: c * AU_PER_SHELL, lambda m: m / AU_PER_SHELL))
sec.set_xlabel("gold, µg per mL of tumour", fontsize=8)
ax[1].legend(fontsize=6.5, loc="upper left"); ax[1].set_title("Nanoshell concentration needed", fontsize=8.5, pad=22)

cal = h["scan_cal"]
for s, col in [(cal[1], "#5d8aa8"), (cal[3], "#1f4e79")]:
    ax[2].plot(np.array(s["times"]) / 60, s["T"], color=col, label=f"{s['conc_per_ml']:.0e} nanoshells/mL")
ct = h["controls_cal"]["0.1"]
ax[2].plot(np.array(ct["times"]) / 60, ct["T"], color="#7f8c8d", label="control")
ax[2].axhspan(37.4 - 6.6, 37.4 + 6.6, color="#c0392b", alpha=0.15, lw=0)
ax[2].axhspan(4.7, 9.1, color="#27ae60", alpha=0.2, lw=0)
ax[2].set_xlabel("time, min"); ax[2].set_ylabel("ΔT at 2.5 mm, °C"); ax[2].legend(fontsize=7)
ax[2].set_title("Heating curves (calibrated tissue)", fontsize=8.5)
plt.tight_layout(); plt.savefig(ROOT / "figures/fig5_hirsch.png", dpi=150); plt.close()
print("Au per shell, ug:", AU_PER_SHELL, " inferred:", h["inferred_conc_cal"],
      {k: v * AU_PER_SHELL for k, v in h["inferred_conc_cal"].items()})
