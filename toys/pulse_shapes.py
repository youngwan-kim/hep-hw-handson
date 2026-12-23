"""Pulses from CR-RC^n shapers, and how slow shaping lets pulses pile up."""
import math
import numpy as np
from style import *


def pulse(t, tp, n):
    """CR-RC^n response to a step, peaking at tp with height 1."""
    x = np.clip(t, 0, None)/tp
    return np.where(t > 0, (x*np.exp(1 - x))**n, 0)


def main():
    t = np.linspace(-20, 400, 1500)
    for n in (1, 4):
        y = pulse(t, 50., n); w = t[y > 0.01]; print(f"n={n}: above 1% from {w[0]:.0f} to {w[-1]:.0f} ns")
    for tp in (25., 100.):
        print(f"tp {tp}: fraction left 100 ns after start (n=2) {float(pulse(np.array([100.]), tp, 2)[0]):.2f}")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    for n, c, ls in ((1, BLUE, "-"), (2, ORANGE, "--"), (4, RED, "-.")):
        axs[0].plot(t, pulse(t, 50., n), color=c, ls=ls, label=rf"$n=\mathrm{{{n}}}$")
    axs[0].set(xlabel="time [ns]", ylabel="amplitude", xlim=(-20, 400), ylim=(0, 1.3), title="peaking time 50 ns"); axs[0].legend(loc="upper right")
    hits = [(0, 1.0), (75, 0.5), (200, 0.8)]
    for tp, c, ls in ((20., BLUE, "-"), (80., RED, "-.")):
        y = sum(a*pulse(t - t0, tp, 2) for t0, a in hits); axs[1].plot(t, y, color=c, ls=ls, label=f"peaking at {tp:.0f} ns")
        print(tp, "peak after second hit", round(max(y[(t > 75) & (t < 75+1.6*tp)]), 2))
    for t0, a in hits:
        axs[1].plot([t0, t0], [0, a], color=MUTED, lw=1); axs[1].plot(t0, a, "o", color=MUTED, ms=3)
    axs[1].set(xlabel="time [ns]", ylabel="amplitude", xlim=(-20, 400), ylim=(0, 1.75), title="three particles"); axs[1].legend(loc="upper right")
    save(fig, "pulse_shapes")


if __name__ == "__main__":
    main()
