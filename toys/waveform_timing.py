"""From digitised waveforms to a time: leading edge, constant fraction, and the walk correction.

Pulses of one shape but different heights are sampled every DT with white noise.
Run with: waveform_timing.py [noise in mV] [leading-edge threshold in mV]
"""
import sys
import numpy as np
from style import *

DT, TPEAK, T0 = 0.2, 2.0, 10.0          # ns: sample spacing, peaking time, true arrival
NS = 150                                 # samples per waveform (30 ns)
NPRE = 40                                # samples before the pulse used for the baseline


def shape(t):
    """Unipolar pulse that starts at t=0, peaks with height 1 at TPEAK (an amplifier with two poles)."""
    x = np.clip(t/TPEAK, 0, None)
    return x**2*np.exp(2*(1 - x))


def waveforms(amp, noise, rng, offset=5.0):
    t = np.arange(NS)*DT
    w = amp[:, None]*shape(t[None, :] - T0) + offset
    return t, w + noise*rng.standard_normal(w.shape)


def crossing(t, w, level):
    """First time each waveform rises through its level, by linear interpolation between samples."""
    above = w >= level[:, None]
    i = np.argmax(above, axis=1)
    i = np.clip(i, 1, None)
    r = np.arange(len(w))
    w0, w1 = w[r, i - 1], w[r, i]
    return t[i - 1] + DT*(level - w0)/(w1 - w0)


def features(t, w, thr, frac=0.5):
    base = w[:, :NPRE].mean(axis=1)
    rms = w[:, :NPRE].std(axis=1)
    v = w - base[:, None]
    amp = v.max(axis=1)
    t_le = crossing(t, v, np.full(len(v), thr))
    t_cfd = crossing(t, v, frac*amp)
    return base, rms, amp, t_le, t_cfd


def main(noise=2.0, thr=10.0):
    rng = np.random.default_rng(25)
    n = 20000
    amp = np.exp(rng.uniform(np.log(20), np.log(200), n))      # 20-200 mV, flat in log
    t, w = waveforms(amp, noise, rng)
    base, rms, a, t_le, t_cfd = features(t, w, thr)
    print(f"baseline: {base.mean():.2f} mV (true 5), noise from the baseline RMS: {rms.mean():.2f} mV (true {noise})")
    # walk correction: fit t_le against 1/sqrt(amplitude) with a cubic, the usual empirical form
    k = np.polyfit(1/np.sqrt(a), t_le, 3)
    t_corr = t_le - np.polyval(k, 1/np.sqrt(a)) + np.polyval(k, 1/np.sqrt(100))
    for name, x in (("leading edge", t_le), ("after walk correction", t_corr), ("constant fraction 50%", t_cfd)):
        print(f"  {name:22s}: spread {1e3*np.std(x):5.0f} ps")
    for A in (20, 50, 100, 200):
        sel = abs(np.log(a/A)) < 0.05
        tt = np.linspace(0, TPEAK, 2001)
        ds = np.interp(0.5, shape(tt), np.gradient(shape(tt), tt))*A
        print(f"  A = {A:3d} mV: CFD jitter {1e3*np.std(t_cfd[sel]):4.0f} ps, sigma_n/slope = {1e3*noise/ds:4.0f} ps; "
              f"LE time {np.mean(t_le[sel]) - T0:.2f} ns after start")
    # charge: integrate windows of different length around the peak
    v = w - base[:, None]
    sel = abs(np.log(amp/20)) < 0.02                              # true height near 20 mV
    for L in (2, 5, 10, 20):
        i0 = int((T0 - 0.5)/DT)
        q = v[:, i0:i0 + int(L/DT)].sum(axis=1)*DT
        qs = q[sel]
        print(f"  window {L:2d} ns from 0.5 ns before the start: charge/height {np.mean(q/amp):.2f} ns, "
              f"relative spread at 20 mV {100*qs.std()/qs.mean():.1f}%")

    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    tf = np.linspace(0, 30, 2000)
    for A, c, ls in ((30, ORANGE, "--"), (150, BLUE, "-")):
        wi = A*shape(tf - T0)
        ax.plot(tf - T0, wi, color=c, ls=ls, lw=1.3, label=f"{A} mV")
        ts = np.arange(NS)*DT
        ax.plot(ts[::2] - T0, A*shape(ts[::2] - T0) + noise*rng.standard_normal(NS)[::2], ".", color=c, ms=3)
        tl = np.interp(thr, wi[tf < T0 + TPEAK], tf[tf < T0 + TPEAK]) - T0
        tc = np.interp(A/2, wi[tf < T0 + TPEAK], tf[tf < T0 + TPEAK]) - T0
        ax.plot(tl, thr, "o", mfc="white", color=INK, ms=4.5)
        ax.plot(tc, A/2, "s", color=c, ms=4.5)
    ax.axhline(thr, color=MUTED, lw=0.8, ls=":")
    ax.text(-0.9, thr + 4, "threshold", color=MUTED, fontsize=8.5)
    ax.text(1.0, 70, "squares: 50% of\neach height", color=MUTED, fontsize=8.5)
    ax.set(xlabel="time after the true start [ns]", ylabel="amplitude [mV]", xlim=(-1, 6), ylim=(-8, 170))
    ax.legend(loc="upper right", handlelength=1.6)
    ax = axs[1]
    sel = rng.random(n) < 0.15
    ax.plot(a[sel], (t_le[sel] - T0), ".", color=BLUE, ms=1.6, alpha=0.6, rasterized=True)
    ax.plot(a[sel], (t_cfd[sel] - T0), ".", color=ORANGE, ms=1.6, alpha=0.6, rasterized=True)
    ax.text(21, 0.2, "leading edge", color=BLUE)
    ax.text(200, 1.1, "constant fraction", color=ORANGE, ha="right")
    ax.set(xscale="log", xlabel="pulse height [mV]", ylabel="measured time [ns]", xlim=(18, 220), ylim=(0.1, 1.2))
    ax.set_xticks([20, 50, 100, 200], ["20", "50", "100", "200"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    save(fig, "waveform_timing")


if __name__ == "__main__":
    main(*(float(x) for x in sys.argv[1:3]))
