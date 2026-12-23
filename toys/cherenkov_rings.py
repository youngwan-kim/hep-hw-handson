"""Cherenkov rings of a muon and an electron on the wall of a water tank.

Very simple picture: light leaves the track at 41 degrees. The muon goes straight and stops.
The electron makes a shower of many short tracks with a spread of directions.
Run with: cherenkov_rings.py spread_in_degrees
"""
import sys
import numpy as np
from style import *

THETA = np.arccos(1/1.33)


def hits(n, length, spread, wall, rng):
    """Positions in metres at which n photons reach a flat wall at the given distance."""
    s = rng.uniform(0, length, n)                        # point of emission along the axis
    tx, ty = rng.normal(0, spread, (2, n))               # direction of the radiating particle
    d = np.stack([np.tan(tx), np.tan(ty), np.ones(n)]); d /= np.linalg.norm(d, axis=0)
    a = np.cross(d.T, [0.3, 0.5, 0.0]).T; a /= np.linalg.norm(a, axis=0)
    b = np.cross(d.T, a.T).T
    phi = rng.uniform(0, 2*np.pi, n)
    u = np.cos(THETA)*d + np.sin(THETA)*(np.cos(phi)*a + np.sin(phi)*b)
    k = (wall - s)/np.where(u[2] > 0.05, u[2], np.nan)
    return u[0]*k, u[1]*k


def main(spread=7., wall=6., cell=0.7, cover=0.40):
    rng = np.random.default_rng(4)
    fig, axs = plt.subplots(1, 2, figsize=(5.8, 3.15), sharey=True)
    edges = np.arange(-9.1, 9.2, cell); c = (edges[1:] + edges[:-1])/2
    gx, gy = np.meshgrid(c, c, indexing="ij")
    for ax, title, length, sp in ((axs[0], "muon", 2.0, 1.5), (axs[1], "electron", 2.0, spread)):
        x, y = hits(int(3000*cover), length, np.radians(sp), wall, rng)
        h, _, _ = np.histogram2d(x, y, bins=(edges, edges))
        ax.scatter(gx[h == 0], gy[h == 0], s=1.2, color=GRID)
        m = h > 0
        ax.scatter(gx[m], gy[m], s=2 + 3*h[m].clip(max=12), color=BLUE, lw=0)
        ax.set(title=title, xlabel="x [m]", xlim=(-9, 9), ylim=(-9, 9), aspect="equal")
        r = np.hypot(x, y); r = r[np.isfinite(r) & (r < 12)]
        q = np.percentile(r, (16, 50, 84)); print(f"{title}: ring radius {q[1]:.1f} m, spread {(q[2]-q[0])/2:.1f} m, {int(h.sum())} detected photons")
    axs[0].set_ylabel("y [m]")
    save(fig, "cherenkov_rings")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:2]))
