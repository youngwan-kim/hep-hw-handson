"""Finding the right sampling moment of a serial link: an eye diagram and an error count against delay.

Run with: link_scan.py edge_jitter_in_ns bandwidth_limited_rise_in_ns
"""
import sys
import numpy as np
from scipy.stats import norm
from style import *

BIT = 6.25                                    # ns per bit, 160 Mb/s


def waveform(bits, t, jitter, rise, rng):
    """Sum of smooth edges, each shifted by its own jitter."""
    y = np.full_like(t, 2*bits[0] - 1., float)
    for k in np.flatnonzero(np.diff(bits)):
        t0 = (k + 1)*BIT + jitter*rng.standard_normal()
        y += 2*(int(bits[k + 1]) - int(bits[k]))*norm.cdf((t - t0)/(rise/2.56))
    return y


def error_rate(phase, jitter):
    """Chance to read the neighbouring bit when sampling `phase` ns after the nominal edge."""
    return 0.5*(norm.sf(phase/jitter) + norm.sf((BIT - phase)/jitter))


def main(jitter=0.35, rise=2.0):
    rng = np.random.default_rng(6)
    bits = rng.integers(0, 2, 260)
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    t = np.arange(0, 250*BIT, 0.05)
    y = waveform(bits, t, jitter, rise, rng) + 0.05*rng.standard_normal(len(t))
    two = round(2*BIT/0.05)
    for k in range(2, 120):
        s = slice(k*two, (k + 1)*two)
        ax.plot(t[:two], y[s], color=BLUE, lw=0.3, alpha=0.5)
    ax.axvline(BIT*1.5, color=RED, ls="--", lw=1)
    ax.text(BIT*1.5, 1.5, "sample here", color=RED, ha="center", bbox=dict(fc="white", ec="none", pad=1))
    ax.set(xlabel="time [ns]", ylabel="signal", xlim=(0, 2*BIT), ylim=(-1.4, 1.9), title="eye diagram")
    ax = axs[1]
    d = np.arange(0, 12.6, 0.5)
    n = 1e8
    err = rng.poisson(n*error_rate(d % BIT, jitter))
    ok = err == 0
    ax.plot(d, np.clip(err, 0.3, None), color=BLUE, marker="o", ms=4, lw=1)
    ax.axhline(1, color=MUTED, lw=0.6, ls=":")
    for k in (0.5, 1.5):
        ax.axvline(k*BIT, color=RED, ls="--", lw=1)
    ax.set(yscale="log", xlabel="delay setting [ns]", xlim=(0, 12.5), ylim=(0.2, 1e9), title="delay scan")
    ax.set_ylabel(r"errors in $\mathrm{10^8}$ bits (0 drawn at 0.3)")
    save(fig, "link_scan")
    print("error-free settings:", d[ok])
    for target in (1e-9, 1e-12):
        bits_needed = 3/target
        print(f"BER < {target:.0e} at 95%: {bits_needed:.1e} bits, {bits_needed/160e6:.0f} s at 160 Mb/s, {bits_needed/1.28e9:.0f} s at 1.28 Gb/s")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:3]))
