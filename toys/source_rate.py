"""How many particles from a source reach a sensor: distance, size, collimator, and age.

Run with: source_rate.py [activity in MBq] [electrons per decay]
"""
import sys
import numpy as np
from style import *

HALF = {"$^{55}$Fe": 2.756, "$^{90}$Sr": 28.8, "$^{137}$Cs": 30.02, "$^{60}$Co": 5.27, "$^{241}$Am": 432.6}  # years


def disk_fraction(d, r):
    """Fraction of isotropic emission from a point at distance d hitting a disk of radius r on axis."""
    return 0.5*(1 - d/np.sqrt(d**2 + r**2))


def main(activity=3.7, per_decay=2.0):
    side = 1.0                                  # cm, square sensor
    r = side/np.sqrt(np.pi)                     # disk of the same area
    d = np.logspace(np.log10(0.2), np.log10(30), 300)
    rate = activity*1e6*per_decay*disk_fraction(d, r)
    approx = activity*1e6*per_decay*side**2/(4*np.pi*d**2)
    for dd in (0.5, 1, 2, 5, 10, 20):
        f = disk_fraction(dd, r)
        print(f"d = {dd:4.1f} cm: fraction {f:.2e}, rate {activity*1e6*per_decay*f:.3g}/s, inverse square {side**2/(4*np.pi*dd**2):.2e}")
    # collimator: a hole of diameter a and length L in front of the source limits the spot
    for a, L in ((1.0, 5.0), (0.5, 5.0)):
        half_angle = np.arctan(a/2/L)            # source at the centre of the back of the hole
        frac = 0.5*(1 - np.cos(half_angle))
        print(f"collimator {a} mm hole, {L} mm long: passes {frac:.1e} of the decays, "
              f"spot at 5 mm behind it about {a*(L + 5)/L:.1f} mm wide")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    ax.plot(d, rate, color=BLUE, label="exact, on axis")
    ax.plot(d, approx, color=ORANGE, ls="--", label=r"$A/4\pi d^2$")
    ax.set(xscale="log", yscale="log", xlabel="distance source to sensor [cm]", ylabel="electrons per second on 1 cm$^2$",
           xlim=(0.2, 30), ylim=(1e3, 1e7))
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20], ["0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc="upper right")
    ax = axs[1]
    t = np.linspace(0, 20, 400)
    for (k, h), c, ls in zip(HALF.items(), (RED, BLUE, ORANGE, INK, MUTED), ("-", "-", "--", "-.", ":")):
        ax.plot(t, 0.5**(t/h), color=c, ls=ls, label=f"{k} ({h:g} y)")
    ax.set(xlabel="age of the source [years]", ylabel="activity left", xlim=(0, 20), ylim=(0, 1.05))
    ax.legend(loc="center right", bbox_to_anchor=(1.01, 0.45), fontsize=8, borderaxespad=0.3)
    save(fig, "source_rate")


if __name__ == "__main__":
    main(*(float(x) for x in sys.argv[1:3]))
