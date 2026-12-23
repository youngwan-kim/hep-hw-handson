"""Energy resolution of the ATLAS and CMS calorimeters, from the formulas listed by the PDG (beam tests).

Run with: two_designs.py photon_energy_GeV hadron_energy_GeV
"""
import sys
import numpy as np
from style import *

# stochastic term, constant term, noise term (GeV), all as fractions
EM = {"CMS": (0.03, 0.005, 0.2), "ATLAS": (0.10, 0.004, 0.3)}
HAD = {"CMS": (0.847, 0.074, 0.0), "ATLAS": (0.52, 0.030, 1.6)}


def res(e, a, b, c):
    return np.sqrt(a**2/e + b**2 + (c/e)**2)


def main(eg=60., eh=100.):
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    for ax, par, title, top in ((axs[0], EM, "photons and electrons", 5), (axs[1], HAD, "single hadrons", 40)):
        e = np.geomspace(8, 1000, 200)
        for (name, p), c, ls in zip(par.items(), (BLUE, RED), ("-", "-.")):
            ax.plot(e, 100*res(e, *p), color=c, ls=ls, label=name)
        ax.set(xscale="log", xlabel="energy [GeV]", xlim=(8, 1000), ylim=(0, top), title=title)
        ax.legend(loc="upper right")
    axs[0].set_ylabel("resolution [%]")
    save(fig, "two_designs")
    for n in EM:
        r = 100*res(eg, *EM[n])
        print(f"{n}: photon {eg:.0f} GeV {r:.2f} %, mass of two such photons {r/np.sqrt(2):.2f} % = {125*r/np.sqrt(2)/100:.2f} GeV at 125; "
              f"hadron {eh:.0f} GeV {100*res(eh, *HAD[n]):.1f} %")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:3]))
