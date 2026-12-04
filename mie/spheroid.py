"""Gold nanorod as a prolate spheroid in the dipole approximation (Gans theory) with the modified long-wavelength
approximation (dynamic depolarisation + radiation damping; Meier & Wokaun, Opt. Lett. 8, 581 (1983);
Kuwata et al., Appl. Phys. Lett. 83, 4625 (2003)). Gaussian units, lengths in nm.

A capped cylinder (diameter D, length L) is replaced by the spheroid with the same length and the same volume.
"""
import numpy as np


def depolarisation(a, b):
    """geometric factors (L_par, L_perp) of a prolate spheroid with semi-axes a > b = c."""
    e = np.sqrt(1 - (b / a) ** 2)
    Lz = (1 - e ** 2) / e ** 2 * (np.log((1 + e) / (1 - e)) / (2 * e) - 1)
    return Lz, (1 - Lz) / 2


def rod_volume(D, L):
    r = D / 2
    return np.pi * r ** 2 * (L - 2 * r) + 4 / 3 * np.pi * r ** 3


def cross_sections(lam, D, L, eps, n_med=1.33):
    """returns dict with par/perp/avg absorption & extinction cross-sections (nm^2)."""
    V = rod_volume(D, L)
    a = L / 2
    b = np.sqrt(3 * V / (4 * np.pi * a))
    Lpar, Lperp = depolarisation(a, b)
    em = n_med ** 2
    k = 2 * np.pi * n_med / lam
    out = {}
    for name, Li, ai in [("par", Lpar, a), ("perp", Lperp, b)]:
        al = V / (4 * np.pi) * (eps - em) / (em + Li * (eps - em))
        al = al / (1 - k ** 2 / ai * al - 2j / 3 * k ** 3 * al)
        ext = 4 * np.pi * k * al.imag
        sca = 8 * np.pi / 3 * k ** 4 * abs(al) ** 2
        out[name + "_ext"], out[name + "_abs"] = ext, ext - sca
    out["avg_abs"] = (out["par_abs"] + 2 * out["perp_abs"]) / 3
    out["avg_ext"] = (out["par_ext"] + 2 * out["perp_ext"]) / 3
    out["V"] = V
    return out
