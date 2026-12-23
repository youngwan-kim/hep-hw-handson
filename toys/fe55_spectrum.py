"""Spectrum of an iron-55 source in an argon detector, and the gas gain from the peak position.

Run with: fe55_spectrum.py gain resolution_FWHM_percent
"""
import sys
import numpy as np
from style import *

E_X, E_ESC, W = 5.9, 2.9, 26.0                     # keV, keV, eV per pair in argon


def spectrum(n, fwhm, rng, escape=0.12, background=0.15):
    """Deposited energies in keV, smeared with a width that grows as the square root of the energy."""
    e = np.where(rng.random(n) < escape, E_ESC, E_X)
    e = e + fwhm/2.355*np.sqrt(E_X*e)*rng.standard_normal(n)
    return np.concatenate([e, rng.exponential(2.5, int(background*n))])


def main(gain=1e4, fwhm=20.):
    rng = np.random.default_rng(9)
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    b = np.linspace(0, 10, 101)
    for f, c, ls, lab in ((0.20, BLUE, "-", "healthy"), (0.45, RED, "-.", "poor gas or uneven gain")):
        ax.hist(spectrum(50000, f, rng), b, histtype="step", color=c, ls=ls, label=lab)
    ax.text(5.9, 4150, "5.9 keV", ha="center")
    ax.text(2.5, 1100, "escape peak", ha="center")
    ax.set(xlabel="energy [keV]", ylabel="events", xlim=(0, 10), ylim=(0, 6300))
    ax.legend(loc="upper right", borderaxespad=0.2)
    ax = axs[1]
    v = np.linspace(1300, 1700, 9)
    g = 1e4*np.exp((v - 1500)/72.)*np.exp(0.03*rng.standard_normal(9))
    k = np.polyfit(v, np.log(g), 1)
    ax.plot(v, np.exp(np.polyval(k, v)), color=BLUE)
    ax.plot(v, g, color=BLUE, marker="o", ms=4, ls="")
    ax.set(yscale="log", xlabel="voltage [V]", ylabel="gas gain", xlim=(1280, 1720), ylim=(3e2, 3e5))
    save(fig, "fe55_spectrum")
    n0 = E_X*1e3/W
    print(f"primary electrons: {n0:.0f}; charge at gain {gain:.0f}: {n0*gain*1.602e-19*1e15:.0f} fC")
    print(f"voltage for a factor of two: {np.log(2)/k[0]:.0f} V; 1% more voltage at 1500 V: {100*(np.exp(15*k[0]) - 1):.0f}% more gain")
    print(f"statistics only (Fano 0.2, avalanche 0.6): FWHM {235.5*np.sqrt(0.8/n0):.0f}%;  given {fwhm:.0f}%")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:3]))
