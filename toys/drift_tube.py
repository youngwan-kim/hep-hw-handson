"""Position error of a drift tube against distance from the wire, at two gas pressures.

Clusters are placed at random along the track, each with a few electrons; every electron
drifts straight to the wire at constant speed and diffuses. The clock stops on electron
number NTHR. Parameters are typical of argon mixtures and not those of a real chamber.
"""
import numpy as np
from style import *

R = 14.6          # tube radius [mm]
NP = 2.5          # ionising collisions per mm at 1 bar (argon, PDG)
DIFF = 0.20       # diffusion for 1 cm of drift at 1 bar [mm]
NTHR = 10


def residuals(d, bar, n, rng):
    """Spread [um] of the distance inferred from electron number NTHR, for tracks passing d [mm] from the wire."""
    half = np.sqrt(R**2 - d**2)
    sizes = np.arange(1, 101)
    prob = 1/sizes**2.0
    prob /= prob.sum()
    out = np.empty(n)
    for i in range(n):
        k = rng.poisson(2*half*NP*bar)
        s = np.repeat(rng.uniform(-half, half, k), rng.choice(sizes, k, p=prob))
        r = np.hypot(d, s)
        r = r + rng.normal(0, DIFF/np.sqrt(bar)*np.sqrt(r/10))
        out[i] = np.partition(r, NTHR)[NTHR]
    q = np.quantile(out, (0.16, 0.84))
    return 1e3*(q[1] - q[0])/2


def main():
    rng = np.random.default_rng(2)
    d = np.array([0.2, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 12, 13.5])
    fig, ax = plt.subplots(figsize=SINGLE)
    for bar, c, ls, m in ((1, ORANGE, "--", "s"), (3, BLUE, "-", "o")):
        y = np.array([residuals(x, bar, 4000, rng) for x in d])
        print(f"{bar} bar:", ", ".join(f"{a:g} mm {b:.0f} um" for a, b in zip(d, y)), f"| mean {y.mean():.0f} um")
        ax.plot(d, y, color=c, ls=ls, marker=m, ms=4, label=f"{bar} bar")
    ax.set(xlabel="distance from the wire [mm]", ylabel="position error [µm]", xlim=(0, 14.6), ylim=(0, None))
    ax.legend(loc="upper right")
    save(fig, "drift_tube")


if __name__ == "__main__":
    main()
