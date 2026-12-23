"""What an oscilloscope of limited bandwidth, or limited sampling rate, does to a fast pulse.

Run with: scope_bandwidth.py bandwidth_in_MHz
"""
import sys
import numpy as np
from style import *
from reflections import pulse

T = np.arange(-20, 60, 0.01)                         # ns


def scope(y, mhz):
    """Two equal low-pass stages with a combined -3 dB point at mhz."""
    tau = np.sqrt(np.sqrt(2) - 1)/(2*np.pi*mhz*1e-3)   # ns
    k = T - T[0]
    h = k/tau**2*np.exp(-k/tau)
    return np.convolve(y, h/h.sum())[:len(T)]


def shape(y):
    """Height and 10-90% time of the leading edge of a negative pulse."""
    a, i = -y.min(), y.argmin()
    e = -y[:i]/a
    return a, (np.argmax(e > 0.9) - np.argmax(e > 0.1))*0.01


def main(extra=None):
    y = pulse(T, 0.6, 3.0)
    fig, axs = plt.subplots(1, 2, figsize=WIDE, sharey=True)
    ax = axs[0]
    ax.plot(T, y, color=INK, lw=1, label="true pulse")
    for bw, c, ls in ((500, BLUE, "-"), (100, ORANGE, "--"), (20, RED, "-.")):
        ax.plot(T, scope(y, bw), color=c, ls=ls, label=f"{bw} MHz")
    ax.set(xlabel="time [ns]", ylabel="signal", xlim=(-5, 38), ylim=(-1.1, 0.12), title="bandwidth")
    ax.legend(loc="lower right")
    ax = axs[1]
    seen = scope(y, 500)
    ax.plot(T, seen, color=MUTED, lw=1, label="500 MHz scope")
    for step, start, c, m, lab in ((0.2, 0.1, BLUE, "o", "5 samples per ns"), (5, 2.6, RED, "s", "1 sample per 5 ns")):
        k = np.arange(round((-5 + start + 20)/0.01), len(T), round(step/0.01))
        ax.plot(T[k], seen[k], color=c, marker=m, ms=2.5 if step < 1 else 5, ls="" if step < 1 else "--", label=lab)
    ax.set(xlabel="time [ns]", xlim=(-5, 38), title="sampling rate")
    ax.legend(loc="lower right")
    save(fig, "scope_bandwidth")
    print("true pulse: height %.2f, rise %.2f ns" % shape(y))
    for bw in [1000, 500, 350, 200, 100, 20] + ([extra] if extra else []):
        print(f"{bw:5.0f} MHz: height %.2f, rise %.2f ns; 0.35/BW = {350/bw:.2f} ns" % shape(scope(y, bw)))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else None)
