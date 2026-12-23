"""Position error of a strip detector: yes/no readout against charge sharing with measured charges."""
import numpy as np
from scipy.stats import norm
from style import *


def simulate(pitch, n, rng, spread=0., sigma=6., signal=23000., noise=1000., thr=4000.):
    """Residuals [um]. sigma: diffusion width; spread: extra uniform width from a tilt or a magnetic field [um]."""
    x = rng.uniform(-0.5, 0.5, n)*pitch
    k = np.arange(-2, 3)
    shifts = (np.arange(21) - 10)/21*spread if spread else [0.]
    edge = lambda b: np.mean([norm.cdf((b*pitch - x[:, None] - s)/sigma) for s in shifts], axis=0)
    q = signal*(edge(k + 0.5) - edge(k - 0.5)) + rng.normal(0, noise, (n, 5))
    hit = q > thr
    good = hit.any(axis=1)
    q, hit, x = q[good], hit[good], x[good]
    binary = (hit*k).sum(1)/hit.sum(1)*pitch
    w = q*hit
    cog = (w*k).sum(1)/w.sum(1)*pitch
    return binary - x, cog - x


def main():
    rng = np.random.default_rng(5)
    p = np.array([10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150.])
    b, c, t = [], [], []
    for P in p:
        r1, r2 = simulate(P, 60000, rng)
        b.append(r1.std()); c.append(r2.std())
        t.append(simulate(P, 20000, rng, spread=P)[1].std())
    for P, u, w, z in zip(p, b, c, t):
        print(f"pitch {P:5.0f} um: pitch/sqrt12 {P/12**.5:5.1f}, yes/no {u:5.1f}, centre of charge {w:5.1f} um, tilted {z:5.1f} um")
    fig, ax = plt.subplots(figsize=SINGLE)
    ax.plot(p, p/12**.5, color=INK, lw=1, label=r"pitch$/\sqrt{\mathrm{12}}$")
    ax.plot(p, b, color=ORANGE, ls="--", marker="s", ms=4, label="hit or no hit")
    ax.plot(p, c, color=BLUE, marker="o", ms=4, label="charge, straight track")
    ax.plot(p, t, color=RED, ls="-.", marker="^", ms=4, label="charge, tilted track")
    ax.set(xlabel="strip pitch [µm]", ylabel="position error, rms [µm]", xlim=(0, 155), ylim=(0, 45))
    ax.legend(loc="upper left")
    save(fig, "resolution")


if __name__ == "__main__":
    main()
