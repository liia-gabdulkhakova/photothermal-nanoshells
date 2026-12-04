import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from mie import sphere, efficiencies, spectrum, eps_bulk, eps_size


def test_bohren_huffman_reference():
    q = sphere(632.8, 525.0, 1.55 + 0j, 1.0)
    assert abs(q[0] - 3.1054) < 1e-3 and abs(q[2]) < 1e-10


def test_coated_reduces_to_homogeneous():
    m = 0.3 + 3.0j
    assert np.allclose(sphere(600, 50, m), efficiencies(600, 30, 50, m, m))


def test_rayleigh_limit():
    m, r, lam = 1.5 + 0.1j, 2.0, 550.0
    x = 2 * np.pi * r / lam
    assert abs(sphere(lam, r, m, 1.0)[2] / (4 * x * ((m ** 2 - 1) / (m ** 2 + 2)).imag) - 1) < 1e-3


def test_gold_interpolation_hits_table():
    # Johnson & Christy at 0.7045 um: n = 0.13, k = 4.103
    n = np.sqrt(eps_bulk(704.5))
    assert abs(n.real - 0.13) < 0.01 and abs(n.imag - 4.103) < 0.01


def test_size_correction_increases_damping():
    assert eps_size(800, 5).imag > eps_bulk(800).imag


def test_gold_sphere_plasmon_in_water():
    lams = np.arange(480, 600, 1.0)
    s = spectrum(lams, 0, 20, 0, lambda l: eps_size(l, 20))
    assert 520 <= lams[np.argmax(s[:, 0])] <= 535


def test_spheroid_sphere_limit_matches_mie():
    from mie.spheroid import cross_sections
    for lam in (520.0, 808.0):
        e = eps_size(lam, 10)
        s = cross_sections(lam, 20, 20.0001, e)
        q = np.array(efficiencies(lam, 0, 10, np.sqrt(e), np.sqrt(e))) * np.pi * 100
        assert abs(s["par_abs"] / q[2] - 1) < 0.03


def test_monte_carlo_van_de_hulst_slab():
    # van de Hulst benchmark used to validate MCML: mu_a=10, mu_s=90 /cm, g=0.75, d=0.02 cm, n=1 -> Rd=0.09739, Tt=0.66096
    from mie.mc import run, Homogeneous
    r = run(400_000, Homogeneous(10.0, 90.0, 0.75), n_tissue=1.0, n_out=1.0, thickness=0.02, seed=7)
    assert abs(r["Rd"] - 0.09739) < 0.0015 and abs(r["Tt"] - 0.66096) < 0.002


def test_bioheat_steady_sphere():
    from mie.heat import solve
    a, zc, q0, k, perf = 3e-3, 15e-3, 1e5, 0.5, 4e3
    e = np.arange(0, 0.03001, 0.0005)
    c = 0.5 * (e[1:] + e[:-1])
    R, Z = np.meshgrid(c, c, indexing="ij")
    q = np.where(R ** 2 + (Z - zc) ** 2 <= a ** 2, q0, 0.0)
    _, rec, _ = solve(q, e, e, 3000, dt=50, k=k, perf=perf, record_points=[(0, zc)], record_every=500, h=1e9)
    m = np.sqrt(perf / k)
    assert abs(rec[-1, 0] / (q0 / perf * (1 - (1 + m * a) * np.exp(-m * a))) - 1) < 0.05
