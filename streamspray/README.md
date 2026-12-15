# streamspray

Particle-spray models of stellar streams with [AGAMA](https://github.com/GalacticDynamics-Oxford/Agama), with two release laws:

- **Chen et al. 2025** (ApJS 276, 32; [doi:10.3847/1538-4365/ad9904](https://doi.org/10.3847/1538-4365/ad9904), [arXiv:2408.01496](https://arxiv.org/abs/2408.01496)): position and velocity offsets
  drawn from a correlated 5-D Gaussian calibrated on N-body simulations; speed = escape speed. Reference code:
  [ybillchen/particle_spray](https://github.com/ybillchen/particle_spray). Chen et al. also added the law to agama, gala,
  galax and galpy themselves; this package is a small, self-contained version.
- **Fardal, Huang & Weinberg 2015** (MNRAS 452, 301; [doi:10.1093/mnras/stv1198](https://doi.org/10.1093/mnras/stv1198), [arXiv:1410.1861](https://arxiv.org/abs/1410.1861)), with the gala
  modifications, as in AGAMA's `tutorial_streams.ipynb`.

Extracted from the omega Cen stream project (V. Belokurov); the release functions are bit-identical to that code.

![Chen stream, 10k particles, 5 Gyr](../docs/stream_chen.png)

## Install

Needs Python >= 3.9, `numpy`, `agama` (any recent version; tested with 1.0.152), `matplotlib` for the example, `pytest` for tests.

```bash
pip install numpy matplotlib pytest
pip install agama            # or build from source: https://github.com/GalacticDynamics-Oxford/Agama
pip install -e .             # from the repository root
```

## Use

```python
import numpy as np, agama
from streamspray import make_stream
agama.setUnits(mass=1, length=1, velocity=1)                 # Msun, kpc, km/s (time unit 977.79 Myr)

host = agama.Potential(type="NFW", mass=1e12, scaleRadius=20.)
sat = agama.Potential(type="Plummer", mass=2e5, scaleRadius=0.01)
s = make_stream(host, sat, xv_today=[15, 0, 5, 0, 150, 40], t_myr=5000., n_release=5000, recipe="chen", seed=1)
s["xv"]      # (10000, 6) particles today [kpc, km/s]
s["arm"]     # +1 trailing, -1 leading
```

`recipe`: `"chen"` (point-mass escape speed sqrt(2GM/r), as Chen's reference code), `"chen_sat"` (escape speed of the
satellite potential), `"fardal"`.

What `make_stream` does:

1. integrates the satellite back by `t_myr` in the host, then forward, tabulating its orbit every `centre_dt_myr` (0.05 Myr);
2. draws `n_release` release times uniformly; at each, solves the Jacobi radius r_J^3 = G M(<r_J) / (Omega^2 - d2Phi/dr2)
   with M(<r) from the satellite potential (`tidal_frame`);
3. places two particles (trailing, leading) with the chosen law (`release_chen`, `release_fardal`);
4. integrates each particle from its release time to today in host + satellite potential (the satellite potential moves
   along the tabulated orbit; `self_gravity=False` drops it). The satellite mass is constant (no mass loss).

## Speed

Example `examples/run_stream.py`: MWPotential2014 host, Plummer 2e5 Msun, 10,000 particles over 5 Gyr, Apple M4 Pro:

| OMP_NUM_THREADS | wall time |
|---|---|
| 1 | 5.2 s |
| 4 | 1.6 s |
| 8 | 0.95 s |

Almost all of the time is the particle integration (AGAMA, OpenMP over particles). Particles released uniformly in time are
integrated for 2.5 Gyr on average. A coarser centre-orbit table is faster but less accurate: `centre_dt_myr=0.5` gives 0.69 s
with particles moved by 2.6 pc (median) / 40 pc (99th percentile) relative to the default.

## Tests

```bash
python -m pytest -q tests/test_streamspray.py
```

Checks: Chen Eq. 4 moments and corr(r, alpha); r_J equals the Hill radius for a point-mass host on a circular orbit; Chen
offsets have |dv| = v_esc(|dx|) and point-symmetric arms; a short stream for each law is finite, two-armed and spread along
the orbit; a fixed seed reproduces bitwise.

## Caveats

- Chen+2025 calibrated their law on King (W = 8) clusters of 1e4-1e6 Msun in MWPotential2014; it is untested for dwarf
  galaxies and for satellites around external galaxies.
- No dynamical friction, no satellite mass loss, no time-dependent host unless the AGAMA potential is time-dependent.
