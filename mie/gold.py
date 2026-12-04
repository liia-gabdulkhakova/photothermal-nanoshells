"""Dielectric function of gold.

Bulk: Johnson & Christy, Phys. Rev. B 6, 4370 (1972), tabulated n, k (data/au_johnson_christy.csv),
interpolated with a cubic spline in photon energy.

Size correction (electrons scatter at the surface when the metal is thin): the free-electron
(Drude) part is replaced,  eps(L) = eps_JC - drude(gamma0) + drude(gamma0 + A*v_F/L),
with hbar*omega_p = 9.0 eV, hbar*gamma0 = 0.07 eV, v_F = 1.40e6 m/s, A ~ 1 (Kreibig & Vollmer, 1995).
L = radius for a sphere, shell thickness for a shell.
"""
import pathlib
import numpy as np
from scipy.interpolate import CubicSpline

_D = np.loadtxt(pathlib.Path(__file__).resolve().parents[1] / "data/au_johnson_christy.csv",
                delimiter=",", skiprows=1)
_E = 1.239841984 / _D[::-1, 0]                 # eV, increasing
_n = CubicSpline(_E, _D[::-1, 1])
_k = CubicSpline(_E, _D[::-1, 2])

HBAR = 6.582119569e-16      # eV s
WP = 9.0                    # eV
G0 = 0.07                   # eV
V_F = 1.40e6                # m/s


def eps_bulk(lam_nm):
    E = 1239.841984 / np.asarray(lam_nm, float)
    return (_n(E) + 1j * _k(E)) ** 2


def _drude(E, g):
    return -WP ** 2 / (E ** 2 + 1j * g * E)


def eps_size(lam_nm, L_nm, A=1.0):
    E = 1239.841984 / np.asarray(lam_nm, float)
    g = G0 + HBAR * A * V_F / (L_nm * 1e-9)
    return eps_bulk(lam_nm) - _drude(E, G0) + _drude(E, g)
