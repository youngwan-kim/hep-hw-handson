"""Flushing a gas volume, and testing it for leaks by watching the overpressure fall.

Run with: gas_purge.py volume_litre flow_litre_per_hour leak_litre_per_hour
"""
import sys
import numpy as np
from style import *


def air_left(volumes):
    """Fraction of the first gas left after a number of volume changes, with perfect mixing."""
    return np.exp(-np.asarray(volumes, float))


def leak_rate(volume, p_mbar, tau_h, p_atm=1013.):
    """Leak in litres per hour at overpressure p from the decay time of the pressure."""
    return volume*p_mbar/p_atm/tau_h


def main(volume=2.5, flow=2.5, leak=0.025):
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    n = np.linspace(0, 14, 200)
    for l, c, ls, lab in ((0, BLUE, "-", "no air entering"), (1e-3, ORANGE, "--", "air at 0.1% of flow"), (1e-2, RED, "-.", "air at 1% of flow")):
        ax.plot(n, 1e6*0.21*(air_left(n)*(1 - l) + l), color=c, ls=ls, label=lab)
    ax.set(yscale="log", xlabel="volume changes", ylabel="oxygen [parts per million]", xlim=(0, 14), ylim=(0.1, 2e6), title="flushing")
    ax.legend(loc="lower left")
    ax = axs[1]
    t = np.linspace(0, 60, 61)
    for tau, c, m, lab in ((21.6, BLUE, "o", "tight"), (3.04, ORANGE, "s", "just accepted"), (0.5, RED, "^", "leaking")):
        ax.plot(t, 25*np.exp(-t/60/tau), color=c, lw=1.5)
        ax.plot(t[::10], 25*np.exp(-t[::10]/60/tau), color=c, marker=m, ms=4, ls="", label=lab)
        print(f"tau {tau} h: 25 mbar falls to {25*np.exp(-1/tau):.1f} mbar in 1 h")
    ax.set(xlabel="time [minutes]", ylabel="overpressure [mbar]", xlim=(0, 62), ylim=(0, 36), title="leak test")
    ax.legend(loc="upper right", borderaxespad=0.2, ncols=1, fontsize=8.5)
    save(fig, "gas_purge")
    for k in (3, 5, 10):
        print(f"{k} volume changes: {1e6*0.21*air_left(k):.0f} ppm oxygen")
    print(f"for 100 ppm: {np.log(0.21/1e-4):.1f} changes = {np.log(0.21/1e-4)*volume/flow:.1f} h")
    print(f"your chamber: leak gives {1e6*0.21*leak/(flow):.0f} ppm of oxygen if air enters at that rate")
    print(f"decay time for that leak at 25 mbar: {volume*25/1013/leak:.2f} h")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:4]))
