"""Time resolution of LGADs measured with three devices on a strontium-90 source.

Each device sees a Landau-distributed pulse height, white noise, and a random shift of the pulse
standing for the non-uniform ionisation ("Landau term"), here taken as 25 ps. Times come from a
digital constant fraction on waveforms sampled every 50 ps.
Run with: lgad_timing.py [noise of device 3 in mV]
"""
import sys
import numpy as np
from scipy.stats import landau, norm
from style import *

DT, TPEAK, NS = 0.05, 0.8, 200                 # ns per sample, peaking time, samples
LANDAU_TERM = 0.025                            # ns, assumed intrinsic term of a 50 um LGAD
FRACS = np.arange(0.1, 0.91, 0.05)


def shape(t):
    x = np.clip(t/TPEAK, 0, None)
    return x**2*np.exp(2*(1 - x))


def device(n, noise, rng, mpv=60., t0=3.0):
    amp = np.clip(landau.rvs(loc=mpv + 0.22278*0.12*mpv, scale=0.12*mpv, size=n, random_state=rng), 5, 400)
    shift = rng.normal(0, LANDAU_TERM, n)
    t = np.arange(NS)*DT
    w = amp[:, None]*shape(t[None, :] - t0 - shift[:, None]) + noise*rng.standard_normal((n, NS))
    return t, w, shift


def cfd_times(t, w, fracs, thr=None):
    base = w[:, :30].mean(axis=1)
    v = w - base[:, None]
    imax = v.argmax(axis=1)
    amp = v[np.arange(len(v)), imax]
    out = []
    for f in fracs:
        level = f*amp if thr is None else np.full(len(v), thr)
        above = (v >= level[:, None]) & (np.arange(NS)[None, :] >= 40)     # search after the baseline window
        i = np.clip(np.argmax(above, axis=1), 1, None)
        r = np.arange(len(v))
        out.append(t[i - 1] + DT*(level - v[r, i - 1])/(v[r, i] - v[r, i - 1]))
    return np.array(out), amp


def robust_sigma(x):
    """Gaussian width from a fit to the core, within +-2 sigma of the median, iterated."""
    m, s = np.median(x), 1.4826*np.median(abs(x - np.median(x)))
    for _ in range(5):
        c = x[abs(x - m) < 2*s]
        m, s = norm.fit(c)
        s *= 1.13                                # undo the truncation at +-2 sigma
    return s


def main(noise3=4.0):
    rng = np.random.default_rng(26)
    n = 20000
    noises = (2.0, 2.0, noise3)
    devs = [device(n, nz, rng) for nz in noises]
    times = [cfd_times(t, w, FRACS)[0] for t, w, _ in devs]
    le = [cfd_times(t, w, [0], thr=10.)[0][0] for t, w, _ in devs]
    s12 = np.array([robust_sigma(times[0][k] - times[1][k]) for k in range(len(FRACS))])
    best = int(np.argmin(s12))
    print(f"devices 1 and 2: sigma(t1-t2) at CFD {FRACS[best]:.2f} = {1e3*s12[best]:.1f} ps -> {1e3*s12[best]/np.sqrt(2):.1f} ps each")
    print(f"  leading edge at 10 mV, no walk correction: {1e3*robust_sigma(le[0] - le[1])/np.sqrt(2):.0f} ps each")
    k = best
    s = {(i, j): robust_sigma(times[i][k] - times[j][k]) for i, j in ((0, 1), (0, 2), (1, 2))}
    sig = [np.sqrt((s[(0, 1)]**2 + s[(0, 2)]**2 - s[(1, 2)]**2)/2),
           np.sqrt((s[(0, 1)]**2 + s[(1, 2)]**2 - s[(0, 2)]**2)/2),
           np.sqrt((s[(0, 2)]**2 + s[(1, 2)]**2 - s[(0, 1)]**2)/2)]
    true = [robust_sigma(times[i][k]) for i in range(3)]          # every particle arrives at the same true time
    for i in range(3):
        print(f"  device {i+1} (noise {noises[i]} mV): three-device method {1e3*sig[i]:.1f} ps, true {1e3*true[i]:.1f} ps")
    jit = noises[0]/(np.interp(FRACS[best], shape(np.linspace(0, TPEAK, 500)), np.gradient(shape(np.linspace(0, TPEAK, 500)), np.linspace(0, TPEAK, 500)))*60)
    print(f"  expected for device 1 at the MPV: jitter {1e3*jit:.0f} ps, Landau term {1e3*LANDAU_TERM:.0f} ps, "
          f"sum {1e3*np.hypot(jit, LANDAU_TERM):.0f} ps")

    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    ax.plot(FRACS*100, s12/np.sqrt(2)*1e3, "o-", color=BLUE, ms=4, label="constant fraction")
    ax.axhline(robust_sigma(le[0] - le[1])/np.sqrt(2)*1e3, color=ORANGE, ls="--", label="fixed threshold, 10 mV")
    ax.set(xlabel="fraction of the pulse height [%]", ylabel="resolution of one device [ps]", xlim=(5, 95), ylim=(0, 80))
    ax.legend(loc="upper center")
    ax = axs[1]
    d = (times[0][best] - times[1][best])*1e3
    d = d - np.median(d)
    b = np.linspace(-250, 250, 101)
    h, _ = np.histogram(d, b)
    ax.stairs(h, b, color=BLUE, fill=True, alpha=0.2); ax.stairs(h, b, color=BLUE)
    x = np.linspace(-250, 250, 500)
    ax.plot(x, len(d)*(b[1] - b[0])*norm.pdf(x, 0, s12[best]*1e3), color=INK, lw=1.0,
            label=f"Gaussian, σ = {s12[best]*1e3:.0f} ps")
    ax.set(xlabel=r"$t_1-t_2$ [ps]", ylabel="events per 5 ps", xlim=(-250, 250), ylim=(0, 1350))
    ax.legend(loc="upper left", fontsize=8.5)
    save(fig, "lgad_timing")


if __name__ == "__main__":
    main(*(float(x) for x in sys.argv[1:2]))
