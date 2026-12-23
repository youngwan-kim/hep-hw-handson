"""Dew point of air or gas, from the Magnus formula. Run with: dewpoint.py temperature_C humidity_percent"""
import sys
import numpy as np
from style import *

A, B = 17.62, 243.12                           # over water, valid from -45 to 60 C
AI, BI = 22.46, 272.62                         # over ice, below 0 C


def pressure(t):
    """Saturation vapour pressure over water in Pa; t in Celsius."""
    return 611.2*np.exp(A*t/(B + t))


def dew_point(t, rh):
    """Dew point; below zero, the frost point. rh in percent."""
    x = np.log(rh/100*pressure(t)/611.2)
    return np.where(x > 0, B*x/(A - x), BI*x/(AI - x))


def humidity(t, dew):
    """Relative humidity at temperature t for a given dew (or frost) point."""
    p = np.where(dew > 0, pressure(dew), 611.2*np.exp(AI*dew/(BI + dew)))
    return 100*p/pressure(t)


def main(t=21., rh=45.):
    r = np.logspace(-2, 2, 300)
    fig, ax = plt.subplots(figsize=SINGLE)
    for k, c, ls in ((25, RED, "-."), (20, BLUE, "-"), (15, ORANGE, "--")):
        ax.plot(r, dew_point(k, r), color=c, ls=ls, label=f"air at {k} °C")
    ax.axhline(-20, color=MUTED, lw=0.8, ls=":")
    ax.text(0.012, -18, "sensor at −20 °C", color=MUTED)
    ax.set(xscale="log", xlabel="relative humidity [%]", ylabel="dew point [°C]", xlim=(0.01, 100), ylim=(-70, 30))
    ax.legend(loc="lower right")
    save(fig, "dewpoint")
    print(f"air at {t} C and {rh} %: dew point {dew_point(t, rh):.1f} C")
    for d in (13, 0, -20, -30, -40, -60):
        print(f"dew point {d:4d} C is {float(humidity(20., d)):.3f} % at 20 C")
    for k in (45, 10, 5, 1):
        print(f"20 C, {k} %: {float(dew_point(20., k)):.1f} C")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:3]))
