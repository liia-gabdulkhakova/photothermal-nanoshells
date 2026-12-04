"""Transient Pennes bioheat equation on an axisymmetric (r, z) grid, implicit Euler, finite volumes.

rho_c dT/dt = div(k grad T) - w_b rho_b c_b T + q(r, z),   T = rise above body temperature.
Boundaries: z = 0 convective (h, ambient rise 0); r = R and z = Z fixed T = 0 (far field); r = 0 symmetry.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized


def solve(q, r_edges, z_edges, t_end, dt=1.0, k=0.5, rho_c=3.8e6, perf=1e-3 * 4.0e6, h=10.0,
          record_points=(), record_every=1.0, laser_off=None):
    """q: W/m^3 on cells (nr, nz); edges in metres. perf = w_b * rho_b * c_b (W/m^3/K).
    laser_off: time after which q = 0 (cooling). Returns times, T at record points, final T field."""
    re, ze = np.asarray(r_edges), np.asarray(z_edges)
    nr, nz = len(re) - 1, len(ze) - 1
    rc = 0.5 * (re[1:] + re[:-1])
    dr, dz = np.diff(re), np.diff(ze)
    V = np.pi * (re[1:] ** 2 - re[:-1] ** 2)[:, None] * dz[None, :]       # cell volumes
    idx = np.arange(nr * nz).reshape(nr, nz)
    rows, cols, vals = [], [], []
    diag = rho_c * V / dt + perf * V

    def add(i, j, c):
        rows.append(i); cols.append(j); vals.append(c)

    D = diag.copy()
    # radial faces
    for ir in range(nr - 1):
        A = 2 * np.pi * re[ir + 1] * dz                                  # face areas (nz,)
        G = k * A / (rc[ir + 1] - rc[ir])
        D[ir, :] += G; D[ir + 1, :] += G
        for iz in range(nz):
            add(idx[ir, iz], idx[ir + 1, iz], -G[iz]); add(idx[ir + 1, iz], idx[ir, iz], -G[iz])
    # outer radial boundary (T=0 at r = R)
    D[-1, :] += k * 2 * np.pi * re[-1] * dz / (re[-1] - rc[-1])
    # axial faces
    Az = np.pi * (re[1:] ** 2 - re[:-1] ** 2)
    zc = 0.5 * (ze[1:] + ze[:-1])
    for iz in range(nz - 1):
        G = k * Az / (zc[iz + 1] - zc[iz])
        D[:, iz] += G; D[:, iz + 1] += G
        for ir in range(nr):
            add(idx[ir, iz], idx[ir, iz + 1], -G[ir]); add(idx[ir, iz + 1], idx[ir, iz], -G[ir])
    # top: convection in series with half-cell conduction
    D[:, 0] += Az / (1 / h + (zc[0] - ze[0]) / k)
    # bottom: T = 0
    D[:, -1] += k * Az / (ze[-1] - zc[-1])
    for i in range(nr * nz):
        add(i, i, D.flat[i])
    M = sp.csc_matrix((vals, (rows, cols)), shape=(nr * nz, nr * nz))
    lu = factorized(M)
    T = np.zeros(nr * nz)
    src = (q * V).ravel()
    m = (rho_c * V / dt).ravel()
    times, rec = [0.0], [[0.0] * len(record_points)]
    pts = [(min(max(np.searchsorted(re, r, side='right') - 1, 0), nr - 1),
            min(max(np.searchsorted(ze, z, side='right') - 1, 0), nz - 1)) for r, z in record_points]
    t = 0.0
    while t < t_end - 1e-9:
        on = laser_off is None or t < laser_off
        T = lu(m * T + (src if on else 0))
        t += dt
        if abs((t / record_every) - round(t / record_every)) < 1e-6:
            times.append(t)
            Tf = T.reshape(nr, nz)
            rec.append([Tf[a, b] for a, b in pts])
    return np.array(times), np.array(rec), T.reshape(nr, nz)
