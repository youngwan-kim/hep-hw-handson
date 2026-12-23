"""How far does a B0 meson fly before it decays? Forward at the LHC and at an asymmetric e+e- collider.

Run with: flight_distance.py momentum_GeV boost
"""
import sys
import numpy as np
from style import *

CTAU, M = 455e-6, 5.2797            # metres (1.517 ps), GeV


def main(p=100., bg2=0.284):
    bg1 = p/M
    d1, d2 = bg1*CTAU*1e3, bg2*CTAU*1e3       # mean flight distance in mm
    fig, ax = plt.subplots(figsize=SINGLE)
    x = np.geomspace(1e-3, 300, 400)
    for d, c, ls, lab in ((d2, BLUE, "-", "Belle II, mean boost"), (d1, RED, "-.", f"LHCb, {p:.0f} GeV")):
        ax.plot(x, x/d*np.exp(-x/d), color=c, ls=ls, label=lab)     # decays per unit of ln x
    ax.plot([0.05, 0.05], [0, 0.46], color=MUTED, lw=0.9, ls=":")
    ax.text(0.045, 0.46, "Belle II\nvertex goal", ha="right", va="top", color=MUTED, fontsize=9)
    ax.set(xscale="log", xlabel="distance from the collision [mm]", ylabel="decays per unit of ln(distance)", xlim=(3e-3, 200), ylim=(0, 0.62))
    ax.legend(loc="upper left")
    save(fig, "flight_distance")
    print(f"mean: LHCb {d1:.2f} mm (boost {bg1:.1f}), Belle II {1e3*d2:.0f} um")
    for d, cut, n in ((d1, 1.0, "LHCb beyond 1 mm"), (d2, 0.1, "Belle II beyond 0.1 mm")):
        print(f"{n}: {100*np.exp(-cut/d):.0f} %")
    print(f"Belle II: 50 um is {0.05/(bg2*0.299792458):.2f} ps of decay time")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:3]))
