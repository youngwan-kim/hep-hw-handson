"""One event in a gas ring-imaging counter: three tracks, their photons and background hits."""
import numpy as np
from style import *
from pid_separation import angle, MPI, MKA


def main(p=20e3, f=1000., npe=25):
    """f: focal length in mm, so radius = f * angle; npe: detected photons for a fast particle."""
    rng = np.random.default_rng(12)
    tmax = np.arccos(1/1.0014)
    fig, ax = plt.subplots(figsize=(3.9, 3.9))
    ax.plot(*rng.uniform(-110, 110, (2, 25)), ".", color=MUTED, ms=4)
    for (x, y), m, c, ls, l in (((-45, 35), MPI, BLUE, "-", r"$\pi$"), ((35, -30), MKA, ORANGE, "--", "$K$")):
        t = float(angle(p, m, 1.0014))
        n = rng.poisson(npe*np.sin(t)**2/np.sin(tmax)**2)
        th = t + rng.normal(0, 1.6e-3, n)
        ph = rng.uniform(0, 2*np.pi, n)
        ax.plot(x + f*th*np.cos(ph), y + f*th*np.sin(ph), "o", color=c, ms=4)
        a = np.linspace(0, 2*np.pi, 200)
        ax.plot(x + f*t*np.cos(a), y + f*t*np.sin(a), color=c, ls=ls, lw=0.9)
        ax.text(x, y, l, ha="center", va="center")
        print(f"mass {m:.0f}: angle {1e3*t:.1f} mrad, radius {f*t:.1f} mm, {n} photons")
    ax.set(xlim=(-110, 110), ylim=(-110, 110), xlabel="$x$ [mm]", ylabel="$y$ [mm]", aspect="equal")
    save(fig, "ring")


if __name__ == "__main__":
    main()
