"""Release laws for particle-spray streams: Fardal et al. (2015, gala-modified) and Chen et al. (2025).

All offsets are drawn in the satellite's instantaneous, non-rotating orbital frame:
    x  from the host centre to the satellite (outward),
    z  along the satellite's orbital angular momentum,
    y  = z cross x (direction of orbital motion for a circular orbit).
Particles are released in pairs: index 2k is the outer arm (trailing, arm = +1), 2k+1 the inner arm (leading, arm = -1);
the leading particle is the point inversion of the trailing one.

References
----------
Fardal, Huang & Weinberg 2015, MNRAS 452, 301, https://arxiv.org/abs/1410.1861
Chen, Valluri, Gnedin & Ash 2025, ApJS 276, 32, https://arxiv.org/abs/2408.01496 (reference code: github.com/ybillchen/particle_spray)
Units: AGAMA with agama.setUnits(mass=1, length=1, velocity=1), i.e. Msun, kpc, km/s; time unit 977.79 Myr.
"""
from __future__ import annotations

import numpy as np

# Chen+2025 Eq. 4: means and standard deviations of (r / r_J, phi, theta, alpha, beta) [angles in deg]; corr(r, alpha) = -0.7
CHEN_MEAN = np.array([1.6, -30., 0., 20., 0.])
CHEN_SIGMA = np.array([0.35, 23., 12., 20., 22.])
CHEN_R_ALPHA = -0.7


def tidal_frame(host, orbit, times, mass_of_r, n_iter=30):
    """Jacobi radius, v_J and the orbital frame of the satellite at each release epoch.

    Parameters
    ----------
    host : agama.Potential
        Host potential (may be time-dependent).
    orbit : (N, 6) array
        Satellite centre (x, y, z, vx, vy, vz) at the release epochs [kpc, km/s].
    times : (N,) array
        Release epochs [AGAMA time units].
    mass_of_r : callable
        Satellite mass enclosed within radius r [Msun]; r_J is solved iteratively from
        r_J^3 = G M(<r_J) / (Omega^2 - d^2Phi/dr^2), Omega = |L| / r^2.
    n_iter : int
        Fixed-point iterations for r_J (converges in a few for a centrally concentrated satellite).

    Returns
    -------
    rj : (N,) Jacobi radius [kpc]
    vj : (N,) Omega * r_J [km/s]
    R : (N, 3, 3) rows are the unit vectors x, y, z of the satellite frame in host coordinates
    """
    import agama
    x, y, z, vx, vy, vz = np.asarray(orbit, float).T
    Lx, Ly, Lz = y*vz - z*vy, z*vx - x*vz, x*vy - y*vx
    r = np.sqrt(x*x + y*y + z*z)
    L = np.sqrt(Lx*Lx + Ly*Ly + Lz*Lz)
    R = np.zeros((len(r), 3, 3))
    R[:, 0] = np.column_stack((x, y, z)) / r[:, None]
    R[:, 2] = np.column_stack((Lx, Ly, Lz)) / L[:, None]
    R[:, 1] = np.cross(R[:, 2], R[:, 0])
    der = host.eval(np.column_stack((x, y, z)), der=True, t=times)       # -d2Phi/dx_i dx_j: xx, yy, zz, xy, yz, zx
    d2 = -(x**2*der[:, 0] + y**2*der[:, 1] + z**2*der[:, 2]
           + 2*x*y*der[:, 3] + 2*y*z*der[:, 4] + 2*z*x*der[:, 5]) / r**2
    Om = L / r**2
    denom = np.maximum(Om**2 - d2, 1e-6)
    rj = np.full(len(r), 0.1)
    for _ in range(n_iter):
        rj = (agama.G * mass_of_r(rj) / denom)**(1/3)
    return rj, Om*rj, R


def _to_host(orbit, R, pos, vel):
    """Add satellite-frame offsets (2N, 3) to the satellite state, for interleaved pairs."""
    basis = np.repeat(R, 2, axis=0)
    ic = np.repeat(orbit, 2, axis=0).astype(float)
    ic[:, :3] += np.einsum("ni,nij->nj", pos, basis)
    ic[:, 3:] += np.einsum("ni,nij->nj", vel, basis)
    return ic


def release_fardal(orbit, rj, vj, R, rng):
    """Fardal+2015 offsets with the gala modifications (as AGAMA's tutorial_streams create_ic_particle_spray):
    x = (2.0 + 0.5 N) r_J, z = 0.5 N r_J, v_y = (0.3 + 0.5 N) v_J x / r_J, v_z = 0.5 N v_J, N standard normal.

    Returns ic (2N, 6) and arm (2N,) int8 (+1 trailing, -1 leading)."""
    n = len(rj)
    s = np.tile([1., -1.], n)
    rj2, vj2 = np.repeat(rj, 2)*s, np.repeat(vj, 2)*s
    rx = rng.normal(size=2*n)*0.5 + 2.0
    rz = rng.normal(size=2*n)*0.5*rj2
    rvy = (rng.normal(size=2*n)*0.5 + 0.3)*vj2*rx
    rvz = rng.normal(size=2*n)*0.5*vj2
    rx = rx*rj2
    zero = np.zeros(2*n)
    ic = _to_host(orbit, R, np.column_stack((rx, zero, rz)), np.column_stack((zero, rvy, rvz)))
    return ic, s.astype(np.int8)


def chen_parameters(rng, number):
    """Draw (r / r_J, phi, theta, alpha, beta) from the Chen+2025 5-D Gaussian (angles in deg); draws with r <= 0 are redrawn."""
    out = np.empty((number, 5))
    todo = np.arange(number)
    while todo.size:
        z = rng.normal(size=(todo.size, 5))
        z[:, 3] = CHEN_R_ALPHA*z[:, 0] + np.sqrt(1 - CHEN_R_ALPHA**2)*z[:, 3]
        p = CHEN_MEAN + CHEN_SIGMA*z
        ok = p[:, 0] > 0
        out[todo[ok]] = p[ok]
        todo = todo[~ok]
    return out


def release_chen(orbit, rj, R, rng, escape_speed):
    """Chen+2025 offsets (Eqs. 2-4): position at radius r in direction (phi, theta), velocity of magnitude v_esc(r) in direction
    (alpha, beta), both in the satellite frame; the leading particle is the point inversion of the trailing one.

    escape_speed : callable r [kpc] -> v_esc [km/s]. Chen's reference code uses the point mass sqrt(2 G M / r).

    Returns ic (2N, 6) and arm (2N,) int8 (+1 trailing, -1 leading)."""
    n2 = 2*len(rj)
    p = chen_parameters(rng, n2)
    radius = p[:, 0]*np.repeat(rj, 2)
    phi, theta, alpha, beta = np.radians(p[:, 1:]).T
    arm = np.tile([1., -1.], len(rj))
    speed = np.asarray(escape_speed(radius), float)
    if not np.all(np.isfinite(speed) & (speed > 0)):
        raise ValueError("escape_speed must be finite and positive")
    pos = arm[:, None]*radius[:, None]*np.column_stack((np.cos(theta)*np.cos(phi), np.cos(theta)*np.sin(phi), np.sin(theta)))
    vel = arm[:, None]*speed[:, None]*np.column_stack((np.cos(beta)*np.cos(alpha), np.cos(beta)*np.sin(alpha), np.sin(beta)))
    return _to_host(orbit, R, pos, vel), arm.astype(np.int8)
