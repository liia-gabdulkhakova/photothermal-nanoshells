"""Dielectric function of gold.

Bulk: Johnson & Christy, Phys. Rev. B 6, 4370 (1972), tabulated n, k (data/au_johnson_christy.csv),
interpolated with a cubic spline in photon energy.

Size correction (electrons scatter at the surface when the metal is thin): the free-electron
(Drude) part is replaced,  eps(L) = eps_JC - drude(gamma0) + drude(gamma0 + A*v_F/L),
with hbar*omega_p = 9.0 eV, hbar*gamma0 = 0.07 eV, v_F = 1.40e6 m/s, A ~ 1 (Kreibig & Vollmer, 1995).
L is the effective electron mean free path set by the boundaries, L_eff = 4V/S
(Coronado & Schatz, J. Chem. Phys. 119, 3926 (2003)): 4r/3 for a sphere, ~2t for a thin
shell (both shell surfaces scatter), ~D for a long rod. Use leff_* below.
"""
import pathlib
import numpy as np
from scipy.interpolate import CubicSpline

_DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
DATASETS = {   # bulk gold optical constants; Johnson & Christy is the default
    "johnson_christy": "au_johnson_christy.csv",   # Phys. Rev. B 6, 4370 (1972)
    "olmon_ev": "au_olmon_ev.csv",                 # Olmon et al., Phys. Rev. B 86, 235147 (2012), evaporated
    "mcpeak": "au_mcpeak.csv",                     # McPeak et al., ACS Photonics 2, 326 (2015)
}
_SPL = {}


def _splines(name):
    if name not in _SPL:
        d = np.loadtxt(_DATA / DATASETS[name], delimiter=",", skiprows=1)
        d = d[np.argsort(d[:, 0])[::-1]]
        E = 1.239841984 / d[:, 0]
        _SPL[name] = (CubicSpline(E, d[:, 1]), CubicSpline(E, d[:, 2]))
    return _SPL[name]


CURRENT = "johnson_christy"


def use_dataset(name):
    """Switch the bulk optical constants used by eps_bulk / eps_size."""
    global CURRENT
    _splines(name)
    CURRENT = name


HBAR = 6.582119569e-16      # eV s
WP = 9.0                    # eV
G0 = 0.07                   # eV
V_F = 1.40e6                # m/s


def eps_bulk(lam_nm):
    E = 1239.841984 / np.asarray(lam_nm, float)
    n, k = _splines(CURRENT)
    return (n(E) + 1j * k(E)) ** 2


def _drude(E, g):
    return -WP ** 2 / (E ** 2 + 1j * g * E)


def eps_size(lam_nm, L_nm, A=1.0):
    E = 1239.841984 / np.asarray(lam_nm, float)
    g = G0 + HBAR * A * V_F / (L_nm * 1e-9)
    return eps_bulk(lam_nm) - _drude(E, G0) + _drude(E, g)


def leff_sphere(r):
    """4V/S for a sphere of radius r: 4r/3."""
    return 4.0 * r / 3.0


def leff_shell(rc, ro):
    """4V/S for a spherical shell; both the inner and the outer surface scatter electrons."""
    return (4.0 / 3.0) * (ro ** 3 - rc ** 3) / (ro ** 2 + rc ** 2)


def leff_rod(D, L):
    """4V/S for a cylinder of diameter D and total length L with hemispherical caps."""
    R = D / 2.0
    V = np.pi * R ** 2 * (L - 2 * R) + 4.0 / 3.0 * np.pi * R ** 3
    S = 2 * np.pi * R * (L - 2 * R) + 4 * np.pi * R ** 2
    return 4.0 * V / S
