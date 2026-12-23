"""The same noisy trace seen in time and in frequency: hum, a switching supply and random noise.

Run with: noise_spectrum.py
"""
import numpy as np
from style import *


def trace(fs, n, rng, hum=3.0, switcher=2.0, f_sw=130e3, white=1.0):
    t = np.arange(n)/fs
    y = white*rng.standard_normal(n)
    y += hum*np.sin(2*np.pi*50*t) + 0.4*hum*np.sin(2*np.pi*150*t + 1)
    for k, a in ((1, 1.), (2, 0.5), (3, 0.3)):
        y += switcher*a*np.sin(2*np.pi*k*f_sw*t + k)
    return t, y


def spectrum(y, fs, block):
    """Average amplitude spectrum (rms per bin) from blocks with a Hann window."""
    w = np.hanning(block)
    seg = y[:len(y)//block*block].reshape(-1, block)*w
    p = (np.abs(np.fft.rfft(seg))**2).mean(0)*2/(w.sum()**2)
    return np.fft.rfftfreq(block, 1/fs), np.sqrt(p)


def main():
    rng = np.random.default_rng(5)
    fs = 2e6
    t, y = trace(fs, 2**22, rng)
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    k = slice(0, int(0.05*fs), 37)
    ax.plot(1e3*t[k], y[k], color=BLUE, lw=0.4)
    ax.set(xlabel="time [ms]", ylabel="noise [mV]", xlim=(0, 50), ylim=(-13, 13), title="scope trace")
    ax = axs[1]
    f, a = spectrum(y, fs, 2**18)
    ax.plot(f[1:], a[1:], color=BLUE, lw=0.7)
    ax.set(xscale="log", yscale="log", xlim=(10, 1e6), ylim=(1e-3, 30), xlabel="frequency [Hz]", ylabel="amplitude per bin [mV]",
           title="spectrum")
    ax.text(50, 5, "mains", ha="center")
    ax.text(1.2e5, 3.5, "switching\nsupply", ha="center")
    ax.text(3e3, 5e-3, "random", ha="center")
    save(fig, "noise_spectrum")
    print(f"rms: {y.std():.2f} mV; hum {np.sqrt(4.5*(1 + .16)):.2f}, switcher {np.sqrt(2*(1 + .25 + .09)):.2f}, white 1.00")


if __name__ == "__main__":
    main()
