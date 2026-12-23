"""Two traps of sampled signals: aliasing, and the timing error of linear interpolation between samples.

Run with: adc_sampling.py [rise time 10-90% in ns]
"""
import sys
import numpy as np
from scipy.special import erf
from style import *


def edge(t, rise):
    """A rising edge with a Gaussian-integral shape; rise is the 10-90% time."""
    s = rise/2.563
    return 0.5*(1 + erf(t/(np.sqrt(2)*s)))


def cfd_error(rise, dt, n=4000, rng=None):
    """RMS error of the 50% crossing found by linear interpolation, for random sampling phases."""
    rng = rng or np.random.default_rng(0)
    err = []
    for ph in rng.random(n)*dt:
        t = np.arange(-6*rise - dt, 6*rise + dt, dt) + ph
        v = edge(t, rise)
        i = np.argmax(v >= 0.5)
        tc = t[i-1] + (0.5 - v[i-1])/(v[i] - v[i-1])*dt
        err.append(tc)
    err = np.array(err)
    return np.sqrt(np.mean((err - err.mean())**2)), np.ptp(err)


def main(rise=1.0):
    rng = np.random.default_rng(18)
    dts = np.array([0.05, 0.1, 0.2, 1/3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0])
    res = np.array([cfd_error(rise, dt, rng=rng) for dt in dts])
    for dt, (r, p) in zip(dts, res):
        print(f"rise {rise} ns, sample every {dt:4.2f} ns ({rise/dt:4.1f} samples on the 10-90% edge): "
              f"interpolation error RMS {1e3*r:5.1f} ps, full range {1e3*p:5.0f} ps")
    fs, fin = 100., 70.                                   # MHz
    print(f"a {fin:.0f} MHz sine sampled at {fs:.0f} MS/s appears at {abs(fin - fs*round(fin/fs)):.0f} MHz")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    t = np.linspace(0, 100, 4000)
    ts = np.arange(0, 100.01, 1e3/fs)
    ax.plot(t, np.sin(2*np.pi*fin*t*1e-3), color=MUTED, lw=0.8, label=f"true, {fin:.0f} MHz")
    ax.plot(ts, np.sin(2*np.pi*fin*ts*1e-3), "o", color=BLUE, ms=4, label=f"samples, {fs:.0f} MS/s")
    ax.plot(t, np.sin(2*np.pi*(fin - fs)*t*1e-3), color=RED, ls="--", lw=1.2, label=f"what they show: {fs - fin:.0f} MHz")
    ax.set(xlabel="time [ns]", ylabel="amplitude", xlim=(0, 100), ylim=(-1.3, 1.9))
    ax.legend(loc="upper right", fontsize=8.5, ncol=1)
    ax = axs[1]
    n_edge = rise/dts
    ax.plot(n_edge, res[:, 0]*1e3, "o-", color=BLUE, ms=4)
    ax.axvline(3, color=MUTED, ls=":", lw=0.9)
    ax.text(3.2, 45, "three samples\non the edge", color=MUTED, fontsize=8.5)
    ax.set(xscale="log", yscale="log", xlabel="samples on the 10–90% edge", ylabel="interpolation error [ps]",
           xlim=(0.3, 20), ylim=(0.01, 300))
    ax.set_xticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    save(fig, "adc_sampling")


if __name__ == "__main__":
    main(*(float(x) for x in sys.argv[1:2]))
