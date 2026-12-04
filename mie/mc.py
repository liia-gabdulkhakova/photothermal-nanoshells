"""Monte Carlo photon transport in tissue (vectorised over photon packets).

Weighted photon packets, Henyey-Greenstein scattering, Fresnel reflection at the air-tissue surface,
Russian roulette (as in MCML: Wang, Jacques & Zheng, Comput. Meth. Prog. Biomed. 47, 131 (1995)).
Heterogeneous media (a tumour region with nanoparticles) are handled with Woodcock / delta tracking:
free paths are drawn with the largest total attenuation, and a collision is 'real' with probability mu_t(x)/mu_max.

Geometry: tissue fills z > 0 (optionally a slab 0 < z < thickness); light enters at z = 0 along +z.
Absorbed energy is tallied on an axisymmetric (r, z) grid.
"""
from __future__ import annotations
import numpy as np


def fresnel(n1, n2, cos_i):
    """unpolarised Fresnel reflectance for incidence cosine cos_i (>0) from medium n1 into n2."""
    sin_t = n1 / n2 * np.sqrt(np.clip(1 - cos_i ** 2, 0, 1))
    tir = sin_t >= 1
    cos_t = np.sqrt(np.clip(1 - sin_t ** 2, 0, 1))
    rs = ((n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)) ** 2
    rp = ((n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i)) ** 2
    R = 0.5 * (rs + rp)
    return np.where(tir, 1.0, R)


def hg_sample(g, rng):
    xi = rng.random(g.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (1 - g ** 2) / (1 - g + 2 * g * xi)
        ct = (1 + g ** 2 - t ** 2) / (2 * g)
    ct = np.where(np.abs(g) < 1e-6, 2 * xi - 1, ct)
    return np.clip(ct, -1, 1)


def run(n_photons, optics, n_tissue=1.37, n_out=1.0, thickness=np.inf, beam_radius=0.0,
        r_edges=None, z_edges=None, batch=200_000, seed=1, w_min=1e-4):
    """optics(x, y, z) -> (mu_a, mu_s, g) arrays (1/cm); positions in cm.
    Returns dict with diffuse reflectance Rd, transmittance Tt, absorbed fraction, specular Rsp and the
    absorbed-energy grid A[r, z] (fraction of incident power per bin)."""
    rng = np.random.default_rng(seed)
    mu_max = optics.mu_max
    Rsp = ((n_out - n_tissue) / (n_out + n_tissue)) ** 2
    Rd = Tt = Ab = 0.0
    A = None if r_edges is None else np.zeros((len(r_edges) - 1, len(z_edges) - 1))
    done = 0
    while done < n_photons:
        n = min(batch, n_photons - done)
        done += n
        if beam_radius > 0:
            rr = beam_radius * np.sqrt(rng.random(n))
            ph = 2 * np.pi * rng.random(n)
            x, y = rr * np.cos(ph), rr * np.sin(ph)
        else:
            x, y = np.zeros(n), np.zeros(n)
        z = np.zeros(n)
        ux, uy, uz = np.zeros(n), np.zeros(n), np.ones(n)
        w = np.full(n, 1.0 - Rsp)
        alive = np.ones(n, bool)
        while alive.any():
            i = np.flatnonzero(alive)
            s = -np.log(rng.random(i.size)) / mu_max
            xn, yn, zn = x[i] + s * ux[i], y[i] + s * uy[i], z[i] + s * uz[i]
            # ---- top surface
            up = zn < 0
            if up.any():
                j = i[up]
                # move to the surface, then reflect or escape
                t = -z[j] / uz[j]
                xs, ys = x[j] + t * ux[j], y[j] + t * uy[j]
                R = fresnel(n_tissue, n_out, -uz[j])
                refl = rng.random(j.size) < R
                esc = j[~refl]
                Rd += w[esc].sum()
                alive[esc] = False
                k = j[refl]
                # internal reflection: put the packet on the surface and flip it; the unused part of the free
                # path is discarded, which is exact because free paths are memoryless (exponential)
                x[k], y[k], z[k] = xs[refl], ys[refl], 0.0
                uz[k] = -uz[k]
                xn[up], yn[up], zn[up] = np.nan, np.nan, np.nan
            down = zn > thickness
            if down.any():
                j = i[down]
                t = (thickness - z[j]) / uz[j]
                R = fresnel(n_tissue, n_out, uz[j])
                refl = rng.random(j.size) < R
                esc = j[~refl]
                Tt += w[esc].sum()
                alive[esc] = False
                k = j[refl]
                x[k], y[k], z[k] = x[k] + t[refl] * ux[k], y[k] + t[refl] * uy[k], thickness
                uz[k] = -uz[k]
                xn[down], yn[down], zn[down] = np.nan, np.nan, np.nan
            ok = ~np.isnan(zn)
            j = i[ok]
            x[j], y[j], z[j] = xn[ok], yn[ok], zn[ok]
            if j.size == 0:
                continue
            mua, mus, g = optics(x[j], y[j], z[j])
            real = rng.random(j.size) < (mua + mus) / mu_max
            j = j[real]
            mua, mus, g = mua[real], mus[real], g[real]
            dw = w[j] * mua / (mua + mus)
            w[j] -= dw
            Ab += dw.sum()
            if A is not None:
                ri = np.searchsorted(r_edges, np.hypot(x[j], y[j])) - 1
                zi = np.searchsorted(z_edges, z[j]) - 1
                inside = (ri >= 0) & (ri < A.shape[0]) & (zi >= 0) & (zi < A.shape[1])
                np.add.at(A, (ri[inside], zi[inside]), dw[inside])
            # scatter
            ct = hg_sample(g, rng)
            st = np.sqrt(1 - ct ** 2)
            phi = 2 * np.pi * rng.random(j.size)
            cp, sp = np.cos(phi), np.sin(phi)
            ux0, uy0, uz0 = ux[j], uy[j], uz[j]
            big = np.abs(uz0) > 0.99999
            den = np.sqrt(np.clip(1 - uz0 ** 2, 1e-12, None))
            nx = np.where(big, st * cp, st * (ux0 * uz0 * cp - uy0 * sp) / den + ux0 * ct)
            ny = np.where(big, st * sp, st * (uy0 * uz0 * cp + ux0 * sp) / den + uy0 * ct)
            nz = np.where(big, np.sign(uz0) * ct, -st * cp * den + uz0 * ct)
            norm = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
            ux[j], uy[j], uz[j] = nx / norm, ny / norm, nz / norm
            # roulette
            low = j[w[j] < w_min]
            if low.size:
                surv = rng.random(low.size) < 0.1
                w[low[surv]] *= 10
                kill = low[~surv]
                w[kill] = 0
                alive[kill] = False
    N = float(n_photons)
    return dict(Rsp=Rsp, Rd=Rd / N, Tt=Tt / N, absorbed=Ab / N, A=None if A is None else A / N)


class Homogeneous:
    def __init__(self, mua, mus, g):
        self.p = (mua, mus, g)
        self.mu_max = mua + mus

    def __call__(self, x, y, z):
        n = x.size
        return np.full(n, self.p[0]), np.full(n, self.p[1]), np.full(n, self.p[2])


class SphereInTissue:
    """tissue (mua, mus, g) with a spherical inclusion of radius a centred on the axis at depth zc,
    whose properties are tissue + nanoparticles (dmua, dmus, gp)."""

    def __init__(self, tissue, inclusion_extra, a, zc):
        self.t, self.e, self.a, self.zc = tissue, inclusion_extra, a, zc
        mua, mus, g = tissue
        dmua, dmus, gp = inclusion_extra
        self.mu_max = mua + mus + dmua + dmus

    def __call__(self, x, y, z):
        mua, mus, g = self.t
        dmua, dmus, gp = self.e
        inside = x ** 2 + y ** 2 + (z - self.zc) ** 2 <= self.a ** 2
        ma = np.where(inside, mua + dmua, mua)
        ms = np.where(inside, mus + dmus, mus)
        gg = np.where(inside, (mus * g + dmus * gp) / np.maximum(mus + dmus, 1e-12), g)
        return ma, ms, gg
