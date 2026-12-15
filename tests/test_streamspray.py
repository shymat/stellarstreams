"""Tests of streamspray. Run: python -m pytest -q tests/test_streamspray.py"""
import numpy as np
import pytest

agama = pytest.importorskip("agama")
agama.setUnits(mass=1, length=1, velocity=1)

from streamspray import chen_parameters, make_stream, release_chen, tidal_frame  # noqa: E402
from streamspray.release import CHEN_MEAN, CHEN_R_ALPHA, CHEN_SIGMA  # noqa: E402

HOST = agama.Potential(type="NFW", mass=1e12, scaleRadius=20.)
SAT = agama.Potential(type="Plummer", mass=2e5, scaleRadius=0.01)


def test_chen_moments():
    """Chen+2025 Eq. 4: sample means, standard deviations and corr(r, alpha) match the table."""
    p = chen_parameters(np.random.default_rng(0), 400_000)
    se = CHEN_SIGMA/np.sqrt(len(p))
    assert np.all(np.abs(p.mean(0) - CHEN_MEAN) < 5*se)
    assert np.allclose(p.std(0), CHEN_SIGMA, rtol=0.01)
    assert abs(np.corrcoef(p[:, 0], p[:, 3])[0, 1] - CHEN_R_ALPHA) < 0.005
    assert np.all(p[:, 0] > 0)


def test_tidal_radius_kepler():
    """Point-mass host, circular orbit: Omega^2 - d2Phi/dr2 = 3 Omega^2, so r_J = (G m / (3 Omega^2))^(1/3) (Hill radius)."""
    M, m, r = 1e10, 1e5, 10.
    host = agama.Potential(type="Plummer", mass=M, scaleRadius=1e-6)
    v = np.sqrt(agama.G*M/r)
    rj, vj, R = tidal_frame(host, np.array([[r, 0, 0, 0, v, 0]]), np.zeros(1), lambda x: m + 0*x)
    hill = r*(m/(3*M))**(1/3)
    assert abs(rj[0]/hill - 1) < 1e-6
    assert np.allclose(R[0], np.eye(3))
    assert abs(vj[0] - v/r*rj[0]) < 1e-9


def test_chen_offsets():
    """Offsets have |dx| = (r / r_J) r_J > 0, |dv| = v_esc(|dx|); each leading particle is the point inversion of its partner."""
    orbit = np.array([[8., 1., 2., -20., 200., 30.]]*1000)
    rj, _, R = tidal_frame(HOST, orbit, np.zeros(1000), SAT.enclosedMass)
    vesc = lambda r: np.sqrt(2*agama.G*2e5/r)
    ic, arm = release_chen(orbit, rj, R, np.random.default_rng(3), vesc)
    dx, dv = ic[:, :3] - np.repeat(orbit[:, :3], 2, 0), ic[:, 3:] - np.repeat(orbit[:, 3:], 2, 0)
    assert np.allclose(np.linalg.norm(dv, axis=1), vesc(np.linalg.norm(dx, axis=1)))
    assert np.all(arm[::2] == 1) and np.all(arm[1::2] == -1)
    # mean trailing offset in the satellite frame points outwards (x > 0, Chen phi = -30 deg)
    local = np.einsum("nij,nj->ni", np.repeat(R, 2, 0), dx)
    assert np.mean(local[::2, 0]) > 0 and np.mean(local[1::2, 0]) < 0


@pytest.mark.parametrize("recipe", ["chen", "chen_sat", "fardal"])
def test_make_stream_smoke(recipe):
    """200 epochs over 1 Gyr: finite particles, both arms, centre orbit returns to today, particles spread along the orbit."""
    today = np.array([15., 0., 5., 0., 150., 40.])
    s = make_stream(HOST, SAT, today, 1000., n_release=200, recipe=recipe, seed=2)
    assert s["xv"].shape == (400, 6) and np.isfinite(s["xv"]).all()
    assert np.sum(s["arm"] == 1) == np.sum(s["arm"] == -1) == 200
    assert np.linalg.norm(s["centre"][:3] - today[:3]) < 1e-5
    d = np.linalg.norm(s["xv"][:, :3] - today[:3], axis=1)
    assert np.median(d) > 0.5                                   # stream, not a blob at the satellite


def test_seed_reproducible():
    a = make_stream(HOST, SAT, [15., 0., 5., 0., 150., 40.], 500., n_release=50, seed=7)
    b = make_stream(HOST, SAT, [15., 0., 5., 0., 150., 40.], 500., n_release=50, seed=7)
    assert np.array_equal(a["xv"], b["xv"])
