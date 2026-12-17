import time
import agama
import csv
import h5py
import numpy as np
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
from pathlib import Path

np.set_printoptions(precision=6, linewidth=999, suppress=True)

# All dimensional quantities in 1 kpc, 1 km/s, 1 Msun
agama.setUnits(length=1, velocity=1, mass=1)

def get_rj_vj_R(pot_host, orbit_sat, mass_sat):
    """
    Compute the Jacobi radius, associated velocity, and rotation matrix
    for generating streams using particle-spray methods.
    """
    N = len(orbit_sat)
    x, y, z, vx, vy, vz = orbit_sat.T
    Lx = y * vz - z * vy
    Ly = z * vx - x * vz
    Lz = x * vy - y * vx
    r = np.sqrt(x * x + y * y + z * z)
    L = np.sqrt(Lx * Lx + Ly * Ly + Lz * Lz)

    R = np.zeros((N, 3, 3))
    R[:, 0, 0] = x / r
    R[:, 0, 1] = y / r
    R[:, 0, 2] = z / r
    R[:, 2, 0] = Lx / L
    R[:, 2, 1] = Ly / L
    R[:, 2, 2] = Lz / L
    R[:, 1, 0] = R[:, 0, 2] * R[:, 2, 1] - R[:, 0, 1] * R[:, 2, 2]
    R[:, 1, 1] = R[:, 0, 0] * R[:, 2, 2] - R[:, 0, 2] * R[:, 2, 0]
    R[:, 1, 2] = R[:, 0, 1] * R[:, 2, 0] - R[:, 0, 0] * R[:, 2, 1]

    der = pot_host.eval(orbit_sat[:, 0:3], der=True)
    d2Phi_dr2 = -(
        x**2 * der[:, 0]
        + y**2 * der[:, 1]
        + z**2 * der[:, 2]
        + 2 * x * y * der[:, 3]
        + 2 * y * z * der[:, 4]
        + 2 * z * x * der[:, 5]
    ) / r**2

    Omega = L / r**2
    denom = np.maximum(Omega**2 - d2Phi_dr2, 1e-6)
    rj = (agama.G * mass_sat / denom) ** (1.0 / 3.0)
    vj = Omega * rj
    return rj, vj, R


def create_ic_particle_spray(orbit_sat, rj, vj, R, gala_modified=True, rng=None):
    """
    Create initial conditions for particles escaping through Lagrange points,
    using the method of Fardal+2015.
    """
    if rng is None:
        rng = np.random.default_rng()

    N = len(rj)
    rj = np.repeat(rj, 2) * np.tile([1.0, -1.0], N)
    vj = np.repeat(vj, 2) * np.tile([1.0, -1.0], N)
    R = np.repeat(R, 2, axis=0)

    mean_x = 2.0
    disp_x = 0.5 if gala_modified else 0.4
    disp_z = 0.5
    mean_vy = 0.3
    disp_vy = 0.5 if gala_modified else 0.4
    disp_vz = 0.5

    rx = rng.normal(size=2 * N) * disp_x + mean_x
    rz = rng.normal(size=2 * N) * disp_z * rj
    rvy = (rng.normal(size=2 * N) * disp_vy + mean_vy) * vj * (rx if gala_modified else 1.0)
    rvz = rng.normal(size=2 * N) * disp_vz * vj
    rx *= rj

    offset_pos = np.column_stack([rx, np.zeros_like(rx), rz])
    offset_vel = np.column_stack([np.zeros_like(rx), rvy, rvz])

    ic_stream = np.tile(orbit_sat, 2).reshape(2 * N, 6)
    ic_stream[:, 0:3] += np.einsum("ni,nij->nj", offset_pos, R)
    ic_stream[:, 3:6] += np.einsum("ni,nij->nj", offset_vel, R)
    return ic_stream


def create_stream_particle_spray(
    time_total, num_particles, pot_host, posvel_sat, mass_sat, gala_modified=True, rng=None
):
    """
    Construct a stream using the particle-spray method.
    """
    N = num_particles // 2

    time_sat, orbit_sat = agama.orbit(
        potential=pot_host, ic=posvel_sat, time=-time_total, trajsize=N + 1
    )
    time_sat = time_sat[1:][::-1]
    orbit_sat = orbit_sat[1:][::-1]

    rj, vj, R = get_rj_vj_R(pot_host, orbit_sat, mass_sat)
    ic_stream = create_ic_particle_spray(orbit_sat, rj, vj, R, gala_modified=gala_modified, rng=rng)
    time_seed = np.repeat(time_sat, 2)

    xv_stream = agama.orbit(
        potential=pot_host,
        ic=ic_stream,
        timestart=time_seed,
        time=-time_seed,
        trajsize=1,
        separateTime=True,
    )[1].reshape(len(ic_stream), 6)

    return xv_stream


def sample_priors(rng):
    """Draw host, stream, and observing parameters for fast stream recognition training."""
    mn_mass = float(rng.uniform(2e10, 1.2e11))
    mn_scale_radius = float(rng.uniform(1.5, 6.0))
    mn_scale_height = float(rng.uniform(0.1, 0.8))
    while mn_scale_height >= mn_scale_radius:
        mn_scale_height = float(rng.uniform(0.1, 0.8))

    nfw_mass = float(rng.uniform(3e11, 3e12))
    nfw_scale_radius = float(rng.uniform(10.0, 40.0))

    # Faster defaults for stream detection while keeping clear stream features
    mass_sat = float(10.0 ** rng.uniform(6.8, 8.7))
    time_total = float(rng.uniform(1.5, 2.0))
    num_particles = 3_000
    r_current = float(rng.uniform(10.0, 40.0))

    host_dist_mpc = float(rng.uniform(15.0, 35.0))
    viewing_angles = (
        float(rng.uniform(0.0, np.pi / 2)),
        float(rng.uniform(0.0, 2 * np.pi)),
    )
    seeing_fwhm_arcsec = tuple(float(x) for x in rng.uniform([1.0, 0.9, 0.8], [1.7, 1.6, 1.5]))
    sky_sigma_grz = tuple(float(x) for x in rng.uniform([0.0025, 0.004, 0.008], [0.006, 0.009, 0.018]))
    stream_mtl_grz = tuple(float(x) for x in rng.uniform([1.5, 1.2, 1.0], [2.6, 2.1, 1.7]))
    host_mtl_grz = tuple(float(x) for x in rng.uniform([2.5, 2.0, 1.6], [4.5, 3.6, 2.9]))
    center_offset_arcsec = tuple(float(x) for x in rng.uniform(-2.5, 2.5, size=2))

    return {
        "mn_mass": mn_mass,
        "mn_scale_radius": mn_scale_radius,
        "mn_scale_height": mn_scale_height,
        "nfw_mass": nfw_mass,
        "nfw_scale_radius": nfw_scale_radius,
        "mass_sat": mass_sat,
        "time_total": time_total,
        "num_particles": num_particles,
        "r_current": r_current,
        "host_dist_mpc": host_dist_mpc,
        "viewing_angles": viewing_angles,
        "seeing_fwhm_arcsec": seeing_fwhm_arcsec,
        "sky_sigma_grz": sky_sigma_grz,
        "stream_mtl_grz": stream_mtl_grz,
        "host_mtl_grz": host_mtl_grz,
        "center_offset_arcsec": center_offset_arcsec,
    }


def _project_particles_to_sky(xyz_kpc, host_dist_mpc, viewing_angles, center_offset_arcsec):
    """Rotate 3D host-centered coordinates (kpc) and project to sky offsets (arcsec)."""
    inc, pa = viewing_angles
    x, y, z = xyz_kpc[:, 0], xyz_kpc[:, 1], xyz_kpc[:, 2]

    y_inc = y * np.cos(inc) - z * np.sin(inc)
    x_sky = x * np.cos(pa) - y_inc * np.sin(pa)
    y_sky = x * np.sin(pa) + y_inc * np.cos(pa)

    dist_kpc = host_dist_mpc * 1000.0
    rad_to_arcsec = 180.0 * 3600.0 / np.pi
    dx_arcsec = (x_sky / dist_kpc) * rad_to_arcsec + center_offset_arcsec[0]
    dy_arcsec = (y_sky / dist_kpc) * rad_to_arcsec + center_offset_arcsec[1]
    return dx_arcsec, dy_arcsec


def _mass_to_nanomaggies(mass_msun, m_sun_band, mtl_band, dist_modulus):
    """Convert stellar particle masses (M_sun) to flux in nanomaggies."""
    lum_solar = mass_msun / mtl_band
    M_abs = m_sun_band - 2.5 * np.log10(lum_solar)
    m_app = M_abs + dist_modulus
    return 10.0 ** ((22.5 - m_app) / 2.5)


def render_decals_cutout(
    xv_stream,
    stream_particle_mass_msun,
    pot_host,
    host_dist_mpc,
    seeing_fwhm_arcsec,
    stream_mtl_grz,
    host_mtl_grz,
    viewing_angles,
    center_offset_arcsec,
    sky_sigma_grz,
    disk_sample=None,
    n_disk_particles=80_000,
    asinh_softening=0.005,
    rng=None,
):
    """
    Project host disk and stream particles into a (3, 512, 512) cube.
    Reuses `disk_sample = (xyz_disk, disk_mass)` when provided to avoid redundant sampling.
    """
    if rng is None:
        rng = np.random.default_rng()

    if disk_sample is None:
        xyz_disk, disk_mass = pot_host[0].sample(n_disk_particles)
    else:
        xyz_disk, disk_mass = disk_sample

    npix = 512
    pix_scale = 0.524
    half_fov_arcsec = 0.5 * npix * pix_scale
    edges = np.linspace(-half_fov_arcsec, half_fov_arcsec, npix + 1)

    dx_disk, dy_disk = _project_particles_to_sky(
        xyz_disk, host_dist_mpc, viewing_angles, center_offset_arcsec
    )

    if len(xv_stream) > 0:
        dx_stream, dy_stream = _project_particles_to_sky(
            xv_stream[:, :3], host_dist_mpc, viewing_angles, center_offset_arcsec
        )
        stream_mass = np.broadcast_to(stream_particle_mass_msun, len(xv_stream))
    else:
        dx_stream, dy_stream, stream_mass = np.array([]), np.array([]), np.array([])

    M_sun_grz = np.array([5.11, 4.65, 4.53])
    dist_modulus = 5.0 * np.log10(host_dist_mpc) + 25.0
    noisy_cube = np.zeros((3, npix, npix), dtype=np.float32)

    for b in range(3):
        flux_stream = _mass_to_nanomaggies(
            stream_mass, M_sun_grz[b], stream_mtl_grz[b], dist_modulus
        )
        flux_disk = _mass_to_nanomaggies(
            disk_mass, M_sun_grz[b], host_mtl_grz[b], dist_modulus
        )

        raw_stream, _, _ = np.histogram2d(
            dy_stream, dx_stream, bins=[edges, edges], weights=flux_stream
        )
        raw_disk, _, _ = np.histogram2d(
            dy_disk, dx_disk, bins=[edges, edges], weights=flux_disk
        )

        raw_total = raw_stream + raw_disk
        psf_sigma_pix = (seeing_fwhm_arcsec[b] / 2.3548) / pix_scale
        convolved = gaussian_filter(raw_total, sigma=psf_sigma_pix, mode="constant", cval=0.0)

        if sky_sigma_grz is not None:
            sky_noise = rng.normal(0.0, sky_sigma_grz[b], size=(npix, npix))
            convolved = convolved + sky_noise

        noisy_cube[b] = convolved.astype(np.float32)

    s0 = np.float32(asinh_softening)
    nn_cube = np.arcsinh(noisy_cube / s0).astype(np.float32)
    return nn_cube, noisy_cube, xyz_disk


def generate_physics_models(params, rng=None):
    """Build host potential and generate 6D stream coordinates."""
    pot_host = agama.Potential(
        dict(
            type="MiyamotoNagai",
            mass=params["mn_mass"],
            scaleRadius=params["mn_scale_radius"],
            scaleHeight=params["mn_scale_height"],
        ),
        dict(
            type="NFW",
            mass=params["nfw_mass"],
            scaleRadius=params["nfw_scale_radius"],
        ),
    )

    r_cur = params["r_current"]
    v_circ = np.sqrt(max(pot_host.force([r_cur, 0.0, 0.0])[0] * -r_cur, 1e-6))
    posvel_sat = np.array([r_cur, 0.0, 0.0, 0.0, v_circ * 0.8, v_circ * 0.3])

    xv_stream = create_stream_particle_spray(
        time_total=params["time_total"],
        num_particles=params["num_particles"],
        pot_host=pot_host,
        posvel_sat=posvel_sat,
        mass_sat=params["mass_sat"],
        gala_modified=True,
        rng=rng,
    )

    stream_particle_mass = params["mass_sat"] / params["num_particles"]
    return pot_host, xv_stream, stream_particle_mass


def generate_sbi_pair(rng, n_disk_particles=120_000):
    """Create paired H0 (host-only) and H1 (host + stream) training cutouts."""
    params = sample_priors(rng)
    pot_host, xv_stream, particle_mass = generate_physics_models(params, rng=rng)

    # Sample host disk once per pair and share across H0 and H1
    disk_sample = pot_host[0].sample(n_disk_particles)

    nn_cube_H0, _, _ = render_decals_cutout(
        xv_stream=np.zeros((0, 6)),
        stream_particle_mass_msun=0.0,
        pot_host=pot_host,
        host_dist_mpc=params["host_dist_mpc"],
        seeing_fwhm_arcsec=params["seeing_fwhm_arcsec"],
        stream_mtl_grz=params["stream_mtl_grz"],
        host_mtl_grz=params["host_mtl_grz"],
        viewing_angles=params["viewing_angles"],
        center_offset_arcsec=params["center_offset_arcsec"],
        sky_sigma_grz=params["sky_sigma_grz"],
        disk_sample=disk_sample,
        n_disk_particles=n_disk_particles,
        rng=rng,
    )

    nn_cube_H1, _, _ = render_decals_cutout(
        xv_stream=xv_stream,
        stream_particle_mass_msun=particle_mass,
        pot_host=pot_host,
        host_dist_mpc=params["host_dist_mpc"],
        seeing_fwhm_arcsec=params["seeing_fwhm_arcsec"],
        stream_mtl_grz=params["stream_mtl_grz"],
        host_mtl_grz=params["host_mtl_grz"],
        viewing_angles=params["viewing_angles"],
        center_offset_arcsec=params["center_offset_arcsec"],
        sky_sigma_grz=params["sky_sigma_grz"],
        disk_sample=disk_sample,
        n_disk_particles=n_disk_particles,
        rng=rng,
    )

    h_meta = np.array(
        [
            np.log10(params["host_dist_mpc"]),
            np.log10(params["mn_mass"]),
            params["mn_scale_radius"] / params["mn_scale_height"],
        ],
        dtype=np.float32,
    )

    return {
        "H0_image": nn_cube_H0,
        "H1_image": nn_cube_H1,
        "h_meta": h_meta,
    }


def build_sbi_dataset(output_path="D:/sbi_stream_dataset2.h5", num_pairs=100, seed=42):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    total_images = num_pairs * 2

    with h5py.File(output_path, "w") as f:
        dset_images = f.create_dataset(
            "images", shape=(total_images, 3, 512, 512), dtype="float16"
        )
        dset_labels = f.create_dataset(
            "labels", shape=(total_images,), dtype="int64"
        )
        dset_meta = f.create_dataset(
            "h_meta", shape=(total_images, 3), dtype="float32"
        )

        for i in tqdm(range(num_pairs), desc="Generating SBI pairs"):
            pair = generate_sbi_pair(rng)

            idx_H0 = 2 * i
            idx_H1 = 2 * i + 1

            dset_images[idx_H0] = pair["H0_image"].astype(np.float16)
            dset_labels[idx_H0] = 0
            dset_meta[idx_H0] = pair["h_meta"]

            dset_images[idx_H1] = pair["H1_image"].astype(np.float16)
            dset_labels[idx_H1] = 1
            dset_meta[idx_H1] = pair["h_meta"]

            if (i + 1) % 100 == 0:
                f.flush()

    elapsed = time.perf_counter() - t0
    print(f"Saved {total_images} images to {output_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    build_sbi_dataset(output_path="D:/sbi_stream_dataset2.h5", num_pairs=100, seed=42)