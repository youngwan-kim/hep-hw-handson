"""Charge spectrum of a SiPM looking at a faint light pulser.

Usage: sipm_spectrum.py [mean photons detected] [crosstalk probability]
"""
import sys
import numpy as np
from style import *


def fired(mu, pxt, n, rng):
    """Cells fired per flash: Poisson photons, each cell setting off another with probability pxt."""
    k = rng.poisson(mu, n)
    new = k.copy()
    while new.any():
        new = rng.binomial(new, pxt)
        k = k + new
    return k


def main(mu=2.5, pxt=0.15, n=400_000):
    rng = np.random.default_rng(8)
    k = fired(mu, pxt, n, rng)
    k0 = rng.poisson(mu, n)
    q = k + rng.normal(0, np.sqrt(0.10**2 + k*0.05**2))
    p0 = np.mean(k == 0)
    print(f"true mean {mu}, crosstalk {pxt}: plain mean {k.mean():.3f}, from empty events {-np.log(p0):.3f}")
    print(f"  ratio {k.mean()/-np.log(p0):.3f}, expected 1/(1-p) = {1/(1-pxt):.3f}; variance/mean {k.var()/k.mean():.3f}")
    fig, ax = plt.subplots(figsize=SINGLE)
    bins = np.linspace(-0.6, 9.5, 304)
    h, _ = np.histogram(q, bins)
    ax.stairs(h/1e3, bins, color=BLUE, lw=1.1, fill=True, alpha=0.2)
    ax.stairs(h/1e3, bins, color=BLUE, lw=1.1, label="with crosstalk")
    pk = np.bincount(k0, minlength=10)[:10]
    w = np.sqrt(0.10**2 + np.arange(10)*0.05**2)
    ax.plot(np.arange(10), pk/w/np.sqrt(2*np.pi)*(bins[1] - bins[0])/1e3, "o", color=RED, ms=4, label="Poisson, no crosstalk")
    ax.set(xlabel="charge [cells fired]", ylabel=r"flashes [$\mathrm{10^3}$ per bin]", xlim=(-0.6, 9.5), ylim=(0, None))
    ax.set_xticks(range(0, 10)); ax.minorticks_off()
    ax.legend(loc="upper right")
    save(fig, "sipm_spectrum")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:]))
