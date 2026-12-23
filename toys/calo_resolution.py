"""Resolution against energy: the three calorimeter terms, and calorimeter against tracker."""
import numpy as np
from style import *
from track_fit import fit


def res(E, a, b, c):
    """a stochastic [sqrt(GeV)], b noise [GeV], c constant; fractions."""
    return np.sqrt(a**2/E + (b/E)**2 + c**2)


ECAL = (0.028, 0.12, 0.003)          # CMS barrel crystals in a test beam
SAMP = (0.10, 0.3, 0.004)            # ATLAS lead and liquid argon
HAD = (1.10, 0., 0.09)               # CMS ECAL+HCAL, pions in a test beam


def main():
    E = np.logspace(0, 3, 200)
    for e in (10, 60, 100, 1000):
        print(e, "ECAL %.2f%%  sampling %.2f%%  hadrons %.1f%%  tracker %.2f%%" % tuple(100*x for x in (res(e, *ECAL), res(e, *SAMP), res(e, *HAD), fit(e)[0])))
    i = np.array([fit(e)[0] for e in E])
    print("tracker = hadron calorimeter at", E[np.argmin(abs(i - res(E, *HAD)))], " tracker = ECAL at", E[np.argmin(abs(i-res(E, *ECAL)))])
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    a, b, c = ECAL
    ax.plot(E, 100*res(E, *ECAL), color=INK, label="total")
    ax.plot(E, 100*a/np.sqrt(E), color=BLUE, ls="--", label="stochastic")
    ax.plot(E, 100*b/E, color=ORANGE, ls="-.", label="noise")
    ax.axhline(100*c, color=RED, ls=":", label="constant")
    ax.set(xscale="log", yscale="log", xlim=(1, 1000), ylim=(0.05, 50), xlabel="$E$ [GeV]", ylabel=r"$\sigma(E)/E$ [%]")
    ax.legend(loc="upper right")
    ax = axs[1]
    ax.plot(E, 100*res(E, *HAD), color=ORANGE, ls="-.", label="hadrons")
    ax.plot(E, 100*res(E, *SAMP), color=BLUE, ls="--", label="electrons, sampling")
    ax.plot(E, 100*res(E, *ECAL), color=BLUE, label="electrons, crystals")
    ax.plot(E, 100*i, color=INK, ls=":", label="tracker")
    ax.set(xscale="log", yscale="log", xlim=(1, 1000), ylim=(0.1, 900), xlabel="$E$ or $p$ [GeV]", ylabel="relative resolution [%]")
    ax.legend(loc="upper right", fontsize=8.5)
    save(fig, "calo_resolution")


if __name__ == "__main__":
    main()
