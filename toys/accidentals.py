"""Accidental coincidences: simulation against the formula, and a cosmic-ray telescope.

Run with: accidentals.py rate_per_counter_in_Hz width_in_ns
"""
import sys
import numpy as np
from style import *


def simulate(rate, width, seconds, rng):
    """Rate of chance overlaps of two counters whose pulses have the same width (s)."""
    a = np.sort(rng.uniform(0, seconds, rng.poisson(rate*seconds)))
    b = np.sort(rng.uniform(0, seconds, rng.poisson(rate*seconds)))
    n = np.searchsorted(b, a + width) - np.searchsorted(b, a - width)
    return n.sum()/seconds, np.sqrt(n.sum())/seconds


def telescope(gap, lx=30., ly=15., n=2_000_000, vertical=0.82e-2, seed=1):
    """Muon rate (Hz) through two horizontal paddles lx x ly cm, gap cm apart, for I = I_v cos^2(theta)."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, lx, n), rng.uniform(0, ly, n)
    c = rng.uniform(0, 1, n)**0.25                        # flux through a horizontal plane ~ cos^3 dcos
    p, t = rng.uniform(0, 2*np.pi, n), np.sqrt(1 - c**2)/c
    x2, y2 = x + gap*t*np.cos(p), y + gap*t*np.sin(p)
    ok = (x2 > 0) & (x2 < lx) & (y2 > 0) & (y2 < ly)
    total = vertical*np.pi/2*lx*ly
    return total*ok.mean(), total, np.degrees(np.sqrt(np.mean(np.arctan(t[ok])**2)))


def main(rate=1000., width_ns=40.):
    w, rng = width_ns*1e-9, np.random.default_rng(3)
    r = np.logspace(1, 5.3, 100)
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    ax.plot(r, 2*w*r**2, color=RED, ls="--", label="two counters")
    ax.plot(r, 3*w**2*r**3, color=BLUE, label="three counters")
    for k in (2e3, 1e4, 1e5):
        m, e = simulate(k, w, max(20., 2e9/k**2), rng)
        ax.errorbar(k, m, e, color=INK, marker="o", ms=4, ls="", label="simulation" if k == 2e3 else None)
        print(f"{k:8.0f} Hz: simulated {m:.3g} +- {e:.2g} Hz, formula {2*w*k**2:.3g} Hz")
    muons = telescope(50.)[0]
    ax.axhline(muons, color=MUTED, lw=1, ls=":")
    ax.text(12, muons*1.5, "muons", color=MUTED)
    ax.set(xscale="log", yscale="log", xlim=(10, 2e5), ylim=(1e-7, 1e5), xlabel="rate in each counter [Hz]",
           ylabel="coincidence rate [Hz]")
    ax.legend(loc="upper left", borderaxespad=0.2)
    ax = axs[1]
    g = np.array([2, 5, 10, 20, 30, 50, 75, 100])
    res = [telescope(k, n=400_000) for k in g]
    ax.plot(g, [q[0] for q in res], color=BLUE, marker="o", ms=4)
    ax.set(xlabel="distance between paddles [cm]", ylabel="muon rate [Hz]", ylim=(0, 6), xlim=(0, 104))
    save(fig, "accidentals")
    print(f"paddle alone: {res[0][1]:.2f} Hz")
    for k, q in zip(g, res):
        print(f"gap {k:4d} cm: {q[0]:.3f} Hz, rms zenith angle {q[2]:.0f} deg")
    print(f"your case: {rate:.0f} Hz, {width_ns:.0f} ns: two-fold {2*w*rate**2:.3g} Hz, three-fold {3*w**2*rate**3:.3g} Hz")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:3]))
