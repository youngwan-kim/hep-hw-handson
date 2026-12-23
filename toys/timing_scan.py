"""Timing in. Left: a delay curve of two discriminators. Right: scan of the trigger latency of a pipeline.

Run with: timing_scan.py width_in_ns jitter_in_ns
"""
import sys
import numpy as np
from scipy.stats import norm
from style import *


def overlap(delay, w1, w2, offset, jitter, need=3.0):
    """Probability that pulses of widths w1, w2 overlap by at least `need` ns."""
    d = np.asarray(delay, float) - offset
    lo, hi = -(w1 - need), w2 - need
    return norm.cdf((hi - d)/jitter) - norm.cdf((lo - d)/jitter)


def main(width=20., jitter=1.5):
    d = np.linspace(-60, 80, 600)
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    for w, c, ls in ((width, BLUE, "-"), (5., RED, "-.")):
        ax.plot(d, overlap(d, w, w, 12, jitter), color=c, ls=ls, label=f"pulses {w:.0f} ns wide")
    ax.axvline(12, color=MUTED, lw=0.8, ls=":")
    ax.set(xlabel="added delay [ns]", ylabel="fraction of coincidences", xlim=(-30, 55), ylim=(0, 1.45), title="two counters")
    ax.legend(loc="upper left", borderaxespad=0.3)
    ax = axs[1]
    rng = np.random.default_rng(2)
    lat = np.arange(150, 171)
    true, noise = 160, 0.02
    hits = {0.15: ("phase well chosen", BLUE, "o"), 0.75: ("phase at the edge", ORANGE, "s")}
    for k, (phase, (lab, c, m)) in enumerate(hits.items()):
        walk = rng.exponential(0.25, 20000)                # time walk in clock periods
        cell = true + np.floor(phase + walk).astype(int)
        occ = [np.mean(cell == q)*0.97 + noise for q in lat]
        ax.bar(lat + (k - 0.5)*0.4, occ, width=0.4, color=c, label=lab)
        print(f"phase {phase}: best cell {max(occ) - noise:.2f}, next {sorted(occ)[-2] - noise:.2f}")
    ax.set(xlabel="latency setting [25 ns]", ylabel="events with a hit", xlim=(154.5, 165.5), ylim=(0, 1.45), title="pipeline",
           xticks=range(156, 166, 2))
    ax.legend(loc="upper left", borderaxespad=0.3)
    save(fig, "timing_scan")
    for w in (width, 5.):
        y = overlap(d, w, w, 12, jitter)
        flat = d[y > 0.99]
        print(f"width {w:.0f}: max {y.max():.3f}; above 99% for {np.ptp(flat) if len(flat) else 0:.0f} ns")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:3]))
