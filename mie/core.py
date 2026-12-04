"""Mie theory for a homogeneous sphere and a core-shell sphere (Aden & Kerker, J. Appl. Phys. 22, 1242
(1951); notation of Bohren & Huffman, 'Absorption and Scattering of Light by Small Particles', 1983, §8.1).

All lengths in nm. m_core, m_shell are refractive indices (complex), n_med the medium index.
Returns efficiencies Q = sigma / (pi R_outer^2) and cross-sections sigma in nm^2.
"""
from __future__ import annotations
import numpy as np
from scipy.special import spherical_jn, spherical_yn


def _psi(n, z):
    return z * spherical_jn(n, z)


def _dpsi(n, z):
    return spherical_jn(n, z) + z * spherical_jn(n, z, derivative=True)


def _chi(n, z):                       # BH convention chi_n = -z y_n
    return -z * spherical_yn(n, z)


def _dchi(n, z):
    return -(spherical_yn(n, z) + z * spherical_yn(n, z, derivative=True))


def _nmax(y):
    return int(np.ceil(abs(y) + 4.05 * abs(y) ** (1 / 3) + 2))     # Wiscombe criterion


def coated_coefficients(lam, r_core, r_out, m_core, m_shell, n_med=1.33):
    k = 2 * np.pi * n_med / lam
    m1, m2 = m_core / n_med, m_shell / n_med
    x, y = k * r_core, k * r_out
    n = np.arange(1, _nmax(y) + 1)
    if r_core <= 0:
        A = B = np.zeros(n.size, complex)
    else:
        A = (m2 * _psi(n, m2 * x) * _dpsi(n, m1 * x) - m1 * _dpsi(n, m2 * x) * _psi(n, m1 * x)) / \
            (m2 * _chi(n, m2 * x) * _dpsi(n, m1 * x) - m1 * _dchi(n, m2 * x) * _psi(n, m1 * x))
        B = (m2 * _psi(n, m1 * x) * _dpsi(n, m2 * x) - m1 * _psi(n, m2 * x) * _dpsi(n, m1 * x)) / \
            (m2 * _dchi(n, m2 * x) * _psi(n, m1 * x) - m1 * _dpsi(n, m1 * x) * _chi(n, m2 * x))
    psi_y, dpsi_y = _psi(n, y), _dpsi(n, y)
    xi_y = psi_y - 1j * _chi(n, y)
    dxi_y = dpsi_y - 1j * _dchi(n, y)
    P, dP = _psi(n, m2 * y), _dpsi(n, m2 * y)
    X, dX = _chi(n, m2 * y), _dchi(n, m2 * y)
    a = (psi_y * (dP - A * dX) - m2 * dpsi_y * (P - A * X)) / \
        (xi_y * (dP - A * dX) - m2 * dxi_y * (P - A * X))
    b = (m2 * psi_y * (dP - B * dX) - dpsi_y * (P - B * X)) / \
        (m2 * xi_y * (dP - B * dX) - dxi_y * (P - B * X))
    return n, a, b, y


def efficiencies(lam, r_core, r_out, m_core, m_shell, n_med=1.33):
    n, a, b, y = coated_coefficients(lam, r_core, r_out, m_core, m_shell, n_med)
    w = 2 * n + 1
    Qext = 2 / y ** 2 * np.sum(w * (a + b).real)
    Qsca = 2 / y ** 2 * np.sum(w * (abs(a) ** 2 + abs(b) ** 2))
    return Qext, Qsca, Qext - Qsca


def sphere(lam, r, m, n_med=1.33):
    return efficiencies(lam, 0.0, r, m, m, n_med)


def spectrum(lams, r_core, r_out, eps_core, eps_shell_fn, n_med=1.33):
    """eps_core: number; eps_shell_fn(lam) -> complex eps.  Returns arrays of sigma_ext, sigma_sca, sigma_abs (nm^2)."""
    out = np.array([efficiencies(l, r_core, r_out, np.sqrt(eps_core + 0j), np.sqrt(eps_shell_fn(l)), n_med)
                    for l in lams])
    return out * np.pi * r_out ** 2


def asymmetry(lam, r_core, r_out, m_core, m_shell, n_med=1.33):
    """asymmetry parameter g = <cos theta> of the scattered light (Bohren & Huffman eq. 4.62)."""
    n, a, b, y = coated_coefficients(lam, r_core, r_out, m_core, m_shell, n_med)
    qsca = 2 / y ** 2 * np.sum((2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2))
    t1 = np.sum(n[:-1] * (n[:-1] + 2) / (n[:-1] + 1) * (a[:-1] * np.conj(a[1:]) + b[:-1] * np.conj(b[1:])).real)
    t2 = np.sum((2 * n + 1) / (n * (n + 1)) * (a * np.conj(b)).real)
    return float(4 / (y ** 2 * qsca) * (t1 + t2))
