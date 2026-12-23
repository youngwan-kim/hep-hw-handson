"""High-voltage scan of a counter: efficiency plateau, knee, working point, and the rising noise rate.

Usage: hv_plateau.py [tracks per point] [random seed]
"""
import sys
import numpy as np
from scipy.optimize import curve_fit
from style import *


def eff(v, emax, slope, v50):
    return emax/(1 + np.exp(-slope*(v - v50)))


def knee(slope, v50):
    """Voltage where the efficiency reaches 95% of its plateau value."""
    return v50 + np.log(19)/slope


def main(n=1000, seed=4, margin=0.12):
    rng = np.random.default_rng(seed)
    true = (0.96, 11.0, 9.0)                       # plateau, slope [1/kV], V50 [kV]
    v = np.arange(8.6, 9.85, 0.1)
    k = rng.binomial(n, eff(v, *true))
    e = k/n
    err = np.sqrt(np.clip(e*(1 - e), 1/n, None)/n)
    p, cov = curve_fit(eff, v, e, p0=(0.95, 10, 9.0), sigma=err)
    kn = knee(p[1], p[2])
    wp = kn + margin
    print(f"fit: plateau {p[0]:.3f}, V50 {p[2]:.3f} kV, knee {kn:.3f} kV (true {knee(*true[1:]):.3f}), working point {wp:.3f} kV")
    print(f"efficiency at the working point: {eff(wp, *p):.3f}")
    fig, axs = plt.subplots(2, 1, figsize=(4.4, 4.2), sharex=True, height_ratios=(1.6, 1))
    x = np.linspace(8.5, 9.9, 300)
    axs[0].plot(x, eff(x, *p), color=BLUE, label="sigmoid fit")
    axs[0].errorbar(v, e, err, fmt="o", ms=4, color=INK, lw=1, label="toy scan")
    for a in axs:
        a.axvline(kn, color=ORANGE, ls="--", lw=1.2)
        a.axvline(wp, color=RED, ls="-.", lw=1.2)
    axs[0].text(kn - 0.02, 0.25, "knee", ha="right")
    axs[0].text(wp + 0.02, 0.25, "working point")
    axs[0].set(ylabel="efficiency", ylim=(0, 1.1))
    axs[0].legend(loc="upper left")
    noise = 0.15*np.exp(1.2*(x - 9)) + 0.15*np.exp(9*(x - 9.55))
    axs[1].plot(x, noise, color=BLUE)
    axs[1].set(yscale="log", ylabel="noise [a.u.]", xlabel="effective voltage [kV]", xlim=(8.5, 9.9), ylim=(0.05, 8))
    save(fig, "hv_plateau")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
