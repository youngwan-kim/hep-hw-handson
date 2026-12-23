"""Threshold scan: S-curves of single channels, and the spread of thresholds before and after trimming.

Run with: scurve.py injections_per_point step_in_electrons
"""
import sys
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import norm
from style import *


def model(q, thr, noise):
    return norm.cdf((q - thr)/noise)


def scan(q, thr, noise, n, rng):
    return rng.binomial(n, model(q, thr, noise))/n


def fit(q, occ, n):
    err = np.sqrt(np.clip(occ*(1 - occ), 1/n, None)/n)
    p, _ = curve_fit(model, q, occ, p0=(q[np.argmax(occ > 0.5)], 100.), sigma=err)
    return p[0], abs(p[1])


def trim(thr, target, bits=4, lsb=100.):
    """Best setting of a small per-channel DAC that moves each threshold towards the target."""
    k = np.clip(np.round((thr - target)/lsb), -2**(bits - 1), 2**(bits - 1) - 1)
    return thr - k*lsb


def main(n=100, step=50.):
    rng = np.random.default_rng(4)
    q = np.arange(0, 3001, step)
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    for thr, noise, c, m, lab in ((1500, 90, BLUE, "o", "healthy"), (1500, 260, RED, "s", "noisy"),
                                  (1150, 35, ORANGE, "^", "disconnected")):
        occ = scan(q, thr, noise, int(n), rng)
        p = fit(q, occ, n)
        x = np.linspace(0, 3000, 600)
        ax.plot(x, model(x, *p), color=c, lw=1)
        ax.plot(q, occ, color=c, marker=m, ms=3, ls="", label=lab)
        print(f"{lab:13s} true {thr}, {noise}; fitted threshold {p[0]:.0f}, noise {p[1]:.0f}")
    ax.set(xlabel="injected charge [electrons]", ylabel="fraction of hits", xlim=(500, 2500), ylim=(0, 1.6), title="three channels")
    ax.legend(loc="upper left", borderaxespad=0.3)
    ax = axs[1]
    raw = 1500 + 300*rng.standard_normal(20000)
    tuned = trim(raw, 1500.) + 15*rng.standard_normal(len(raw))
    b = np.arange(300, 2701, 40)
    ax.hist(raw, b, histtype="step", color=ORANGE, ls="--", lw=1.4, label="before")
    ax.hist(tuned, b, histtype="step", color=BLUE, lw=1.4, label="after trimming")
    ax.set(yscale="log", ylim=(1, 3e5), xlim=(300, 2700), xlabel="threshold [electrons]", ylabel="channels", title="20 000 channels")
    ax.legend(loc="upper left", borderaxespad=0.3)
    save(fig, "scurve")
    print(f"spread before {raw.std():.0f}, after {tuned.std():.0f}; out of reach {np.mean(np.abs(raw - 1500) > 800):.4f}")
    p = np.array([fit(q, scan(q, 1500, 90, int(n), rng), n) for _ in range(300)])
    print(f"fit precision with {n:.0f} injections, {step:.0f} e steps: threshold {p[:, 0].std():.1f}, noise {p[:, 1].std():.1f} (mean {p[:, 1].mean():.1f})")
    for k in (3, 4, 4.5, 5, 6):
        print(f"threshold at {k} sigma: noise occupancy {norm.sf(k):.1e}")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:3]))
