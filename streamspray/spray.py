"""Particle-spray stream generator with AGAMA (host potential + moving satellite potential)."""
from __future__ import annotations

import numpy as np

from .release import release_chen, release_fardal, tidal_frame

T_MYR = 977.792221680356            # Myr per AGAMA time unit (kpc / (km/s))


def _agama():
    import agama
    agama.setUnits(mass=1, length=1, velocity=1)
    return agama


def make_stream(host, satellite, xv_today, t_myr, n_release=5000, recipe="chen", seed=1, accuracy=1e-8,
                self_gravity=True, centre_dt_myr=0.05):
    """Particle-spray stream of a satellite observed today.

    Parameters
    ----------
    host : agama.Potential
        Host galaxy potential (static or time-dependent; for the latter t = 0 is the start, t = T today).
    satellite : agama.Potential
        Spherical potential of the satellite, centred at the origin (e.g. type="Plummer"). It sets the mass profile M(<r) used
        for the Jacobi radius, the escape speed of the Chen law, and (self_gravity=True) the force on the released particles.
    xv_today : (6,) array
        Satellite centre today [kpc, km/s], host frame.
    t_myr : float
        Duration of stripping [Myr]; the satellite is integrated back by t_myr and particles are released uniformly in time.
    n_release : int
        Number of release epochs; two particles per epoch (one per arm), so 2 * n_release particles.
    recipe : {"chen", "chen_sat", "fardal"}
        "chen": Chen+2025 with the point-mass escape speed sqrt(2 G M_tot / r) (as their reference code);
        "chen_sat": Chen+2025 with the escape speed of the satellite potential sqrt(-2 Phi_sat(r));
        "fardal": Fardal+2015 with the gala modifications.
    seed : int
        Seed of numpy.random.default_rng (release epochs and offsets).
    accuracy : float
        AGAMA orbit-integration accuracy for the particles.
    self_gravity : bool
        Include the satellite's (fixed, moving) potential in the particle orbits (Gibbons+2014: needed for the stream length).
    centre_dt_myr : float
        Sampling of the tabulated centre orbit that carries the satellite potential [Myr].

    Returns
    -------
    dict with
        xv : (2 n_release, 6) particles today [kpc, km/s]
        arm : (2 n_release,) +1 trailing, -1 leading
        t_release_myr_ago : (2 n_release,) release time before today [Myr]
        rj_kpc : (2 n_release,) Jacobi radius at release
        centre : (6,) satellite today from the forward centre orbit (equals xv_today to the orbit accuracy)
    """
    agama = _agama()
    if recipe not in ("chen", "chen_sat", "fardal"):
        raise ValueError(f"unknown recipe {recipe!r}")
    rng = np.random.default_rng(seed)
    T = t_myr / T_MYR
    _, back = agama.orbit(potential=host, ic=np.asarray(xv_today, float), timestart=T, time=-T, trajsize=2, accuracy=1e-12)
    nt = int(np.ceil(t_myr / centre_dt_myr)) + 1
    tc, orb = agama.orbit(potential=host, ic=back[-1], timestart=0., time=T, trajsize=nt, accuracy=1e-12)
    tr = np.sort(rng.uniform(0, T, n_release))
    orbit_r = np.array([np.interp(tr, tc, orb[:, i]) for i in range(6)]).T
    rj, vj, R = tidal_frame(host, orbit_r, tr, lambda r: satellite.enclosedMass(r))
    if recipe == "fardal":
        ic, arm = release_fardal(orbit_r, rj, vj, R, rng)
    else:
        if recipe == "chen":
            mtot = satellite.totalMass()
            vesc = lambda r: np.sqrt(2*agama.G*mtot/r)
        else:
            vesc = lambda r: np.sqrt(-2*satellite.potential(np.column_stack((r, 0*r, 0*r))))
        ic, arm = release_chen(orbit_r, rj, R, rng, vesc)
    if self_gravity:
        moving = agama.Potential(potential=satellite, center=np.column_stack((tc, orb)))
        total = agama.Potential(host, moving)
    else:
        total = host
    t0 = np.repeat(tr, 2)
    res = agama.orbit(potential=total, ic=ic, timestart=t0, time=T - t0, trajsize=1, accuracy=accuracy, verbose=False)
    xv = np.vstack(res[:, 1])
    return dict(xv=xv, arm=arm, t_release_myr_ago=(T - t0)*T_MYR, rj_kpc=np.repeat(rj, 2), centre=orb[-1])
