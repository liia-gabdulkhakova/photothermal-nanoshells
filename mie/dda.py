"""Discrete dipole approximation (DDA), FFT-accelerated.

An independent full-wave method: the particle is replaced by a cubic lattice of point dipoles that respond to the
incident field and to each other (Purcell & Pennypacker 1973; Draine & Flatau, JOSA A 11, 1491 (1994)).
Used here (1) to check the Mie code on spheres with a completely different method and
(2) to compute gold nanorods, for which Mie theory does not apply.

Units: Gaussian, lengths in nm, everything inside the host medium (k = 2 pi n_med / lambda, eps_rel = eps / n_med^2).
Polarisability: lattice dispersion relation (Draine & Goodman, ApJ 405, 685 (1993)) for propagation along x and
polarisation along a lattice axis (S = 0).
Matrix-vector products use 3-D FFT convolution; the linear system is solved with GMRES.
"""
from __future__ import annotations
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

B1, B2, B3 = -1.8915316, 0.1648469, -1.7700004


def lattice(shape_fn, bbox, d):
    """Occupied lattice points: shape_fn(x, y, z) -> bool array; bbox = (xmax, ymax, zmax) half-sizes in nm."""
    axes = [np.arange(-b + d / 2, b, d) for b in bbox]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    mask = shape_fn(X, Y, Z)
    return mask, (X, Y, Z)


class DDA:
    def __init__(self, mask, d, lam, eps, n_med=1.33):
        self.mask = mask
        self.d = d
        self.k = 2 * np.pi * n_med / lam
        self.idx = np.flatnonzero(mask)
        self.nd = self.idx.size
        eps_rel = np.broadcast_to(np.asarray(eps, complex) / n_med ** 2, mask.shape)[mask]
        a_cm = 3 * d ** 3 / (4 * np.pi) * (eps_rel - 1) / (eps_rel + 2)
        kd = self.k * d
        self.alpha = a_cm / (1 + (a_cm / d ** 3) * ((B1 + eps_rel * B2) * kd ** 2 - 2j / 3 * kd ** 3))
        self._build_green()

    def _build_green(self):
        nx, ny, nz = self.mask.shape
        P = (2 * nx, 2 * ny, 2 * nz)
        ix = np.fft.fftfreq(P[0], 1 / P[0]).astype(int)
        iy = np.fft.fftfreq(P[1], 1 / P[1]).astype(int)
        iz = np.fft.fftfreq(P[2], 1 / P[2]).astype(int)
        X, Y, Z = np.meshgrid(ix * self.d, iy * self.d, iz * self.d, indexing="ij")
        R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
        R[0, 0, 0] = 1.0
        k = self.k
        ph = np.exp(1j * k * R) / R
        c1 = k ** 2 - (1 - 1j * k * R) / R ** 2          # coefficient of I
        c2 = -k ** 2 + 3 * (1 - 1j * k * R) / R ** 2     # coefficient of r r^
        comps = {}
        r = (X / R, Y / R, Z / R)
        for a, b in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]:
            g = ph * (c2 * r[a] * r[b] + (c1 if a == b else 0))
            g[0, 0, 0] = 0
            # zero the wrap-around row at index N (Nyquist) to avoid double counting
            g[nx, :, :] = 0; g[:, ny, :] = 0; g[:, :, nz] = 0
            comps[(a, b)] = np.fft.fftn(g)
        self.Gf = comps
        self.P = P

    def _apply_G(self, p):
        """field at every occupied site from all dipoles p (nd, 3)."""
        nx, ny, nz = self.mask.shape
        pf = []
        for c in range(3):
            grid = np.zeros(self.P, complex)
            sub = np.zeros(self.mask.shape, complex)
            sub.flat[self.idx] = p[:, c]
            grid[:nx, :ny, :nz] = sub
            pf.append(np.fft.fftn(grid))
        out = np.zeros((self.nd, 3), complex)
        for a in range(3):
            acc = 0
            for b in range(3):
                key = (min(a, b), max(a, b))
                acc = acc + self.Gf[key] * pf[b]
            e = np.fft.ifftn(acc)[:nx, :ny, :nz]
            out[:, a] = e.flat[self.idx]
        return out

    def solve(self, pol=2, tol=1e-5, maxiter=2000):
        """incident plane wave along +x, E along axis `pol` (0=x not allowed, 1=y, 2=z). Returns cross-sections nm^2."""
        nx, ny, nz = self.mask.shape
        xs = (np.arange(nx) - (nx - 1) / 2) * self.d
        X = np.broadcast_to(xs[:, None, None], self.mask.shape).flat[self.idx]
        e0 = np.zeros((self.nd, 3), complex)
        e0[:, pol] = np.exp(1j * self.k * X)
        inv_a = 1 / self.alpha

        def mv(v):
            p = v.reshape(self.nd, 3)
            return (p * inv_a[:, None] - self._apply_G(p)).ravel()

        A = LinearOperator((3 * self.nd, 3 * self.nd), matvec=mv, dtype=complex)
        x0 = (e0 * self.alpha[:, None]).ravel()
        p, info = gmres(A, e0.ravel(), x0=x0, rtol=tol, restart=60, maxiter=maxiter)
        self.info = info
        p = p.reshape(self.nd, 3)
        k = self.k
        cext = 4 * np.pi * k * np.sum(np.imag(np.conj(e0) * p))
        p2 = np.sum(abs(p) ** 2, 1)
        cabs = 4 * np.pi * k * np.sum(np.imag(np.conj(inv_a)) * p2 - 2 / 3 * k ** 3 * p2)
        return dict(ext=cext, abs=cabs, sca=cext - cabs, iters_info=info)
