#!/usr/bin/env python3
"""Example: a 10,000-particle stream over 5 Gyr with the Chen+2025 release law; timing and a plot.

Host MWPotential2014 (shipped with AGAMA); satellite Plummer M = 2e5 Msun, b = 10 pc; satellite today at (15, 0, 5) kpc,
v = (0, 150, 40) km/s; 5000 release epochs uniform over 5 Gyr (2 particles each).
Usage: OMP_NUM_THREADS=8 python examples/run_stream.py [--recipe chen|chen_sat|fardal] [--out stream.png]
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agama  # noqa: E402
from streamspray import make_stream  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--recipe", default="chen"); ap.add_argument("--out", default="stream.png")
ap.add_argument("--n-release", type=int, default=5000); ap.add_argument("--t-myr", type=float, default=5000.); a = ap.parse_args()
agama.setUnits(mass=1, length=1, velocity=1)
host = agama.Potential(str(Path(agama.__file__).parent/"data"/"MWPotential2014.ini"))
sat = agama.Potential(type="Plummer", mass=2e5, scaleRadius=0.010)
today = np.array([15., 0., 5., 0., 150., 40.])

t0 = time.time()
s = make_stream(host, sat, today, a.t_myr, n_release=a.n_release, recipe=a.recipe)
dt = time.time() - t0
print(f"{a.recipe}: {len(s['xv'])} particles, {a.t_myr:.0f} Myr, {dt:.2f} s with OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'all')}; "
      f"median r_J {np.median(s['rj_kpc'])*1e3:.0f} pc")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
x = s["xv"]
fig, ax = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
for k, (i, j) in enumerate(((0, 1), (0, 2))):
    for arm, c, lab in ((1, "C0", "trailing"), (-1, "C3", "leading")):
        m = s["arm"] == arm
        ax[k].scatter(x[m, i], x[m, j], s=1, c=c, alpha=0.4, label=lab)
    ax[k].plot(today[i], today[j], "k*", ms=12, label="satellite")
    ax[k].set(xlabel="xyz"[i] + " [kpc]", ylabel="xyz"[j] + " [kpc]", aspect="equal")
leg = ax[0].legend()
for h in leg.legend_handles[:2]:
    h.set_sizes([30]); h.set_alpha(1)
fig.suptitle(f"{a.recipe} release, {len(x)} particles, {a.t_myr/1e3:.0f} Gyr, {dt:.1f} s")
fig.savefig(a.out, dpi=120)
print("saved", a.out)
