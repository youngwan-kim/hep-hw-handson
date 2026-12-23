"""Noise that all channels share. One event of a 128-channel chip, and the effect of subtracting the median.

Run with: common_mode.py own_noise common_noise   (both in ADC counts)
"""
import sys
import numpy as np
from style import *


def events(n, own, common, rng, nch=128, pedestal_spread=8.):
    ped = 100 + pedestal_spread*rng.standard_normal(nch)
    cm = common*rng.standard_normal((n, 1))
    return ped, ped + cm + own*rng.standard_normal((n, nch))


def analyse(raw):
    """Return pedestals, total noise, noise after common-mode correction, and the common mode itself."""
    ped = raw.mean(0)
    sub = raw - ped
    cm = np.median(sub, axis=1, keepdims=True)
    return ped, sub.std(0), (sub - cm).std(0), cm[:, 0]


def main(own=2., common=5.):
    rng = np.random.default_rng(7)
    ped, raw = events(4000, own, common, rng)
    p, tot, cor, cm = analyse(raw)
    k = np.argsort(cm)[-200]                              # an event with a clear upward shift
    ev = raw[k] - p
    ev[61:63] += (18., 9.)
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    ch = np.arange(128)
    ax.step(ch, ev, where="mid", color=BLUE, lw=1)
    ax.axhline(np.median(ev), color=RED, ls="--", label="common mode")
    ax.annotate("signal", (63, ev[61]), (80, ev[61] - 1), va="center", arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set(xlabel="channel", ylabel="ADC counts above pedestal", xlim=(0, 127), ylim=(-5, 42), title="one event")
    ax.legend(loc="upper left", borderaxespad=0.3)
    ax = axs[1]
    ax.plot(ch, tot, color=ORANGE, lw=1.2, label="measured")
    ax.plot(ch, cor, color=BLUE, lw=1.2, label="after correction")
    ax.set(xlabel="channel", ylabel="noise [ADC counts]", xlim=(0, 127), ylim=(0, 9), title="4000 events")
    ax.legend(loc="upper left", borderaxespad=0.3)
    save(fig, "common_mode")
    a = raw - p
    s = a.sum(1).std()
    print(f"own {own}, common {common}: total {tot.mean():.2f} (expect {np.hypot(own, common):.2f}), corrected {cor.mean():.2f}")
    print(f"noise of the sum of 128 channels: {s:.0f}; without common mode {own*np.sqrt(128):.0f}")
    print(f"mean correlation of neighbours: {np.corrcoef(a[:, 10], a[:, 11])[0, 1]:.2f}")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:3]))
