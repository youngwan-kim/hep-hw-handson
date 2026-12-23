"""Pulses on a coaxial cable with right and wrong terminations.

A short current pulse (for example from a photomultiplier anode) enters a cable.
At each end the voltage wave is reflected with rho = (R - Z0)/(R + Z0).
The cable is taken as loss-free. Run with: reflections.py length_in_metres
"""
import sys
import numpy as np
from style import *

Z0, V = 50.0, 0.2                 # impedance in ohm, speed in m/ns (66% of c)


def rho(r):
    return (r - Z0)/(r + Z0) if np.isfinite(r) else 1.0


def pulse(t, rise=2.0, fall=5.0):
    """Unit-height negative pulse, as from a photomultiplier; t in ns."""
    t = np.asarray(t, float)
    tp = rise*fall/(fall - rise)*np.log(fall/rise)
    norm = np.exp(-tp/fall) - np.exp(-tp/rise)
    x = np.clip(t, 0, None)
    return -np.where(t > 0, np.exp(-x/fall) - np.exp(-x/rise), 0)/norm


def at_scope(t, length, r_source, r_scope, n=60):
    """Voltage at the far end. Amplitude 1 means: both ends matched at the scope, source open."""
    delay, g0, g1 = length/V, rho(r_source), rho(r_scope)
    launch = 1.0 if not np.isfinite(r_source) else r_source/(r_source + Z0)
    out = np.zeros_like(t, float)
    for k in range(n):
        out += launch*(g0*g1)**k*(1 + g1)*pulse(t - 2*k*delay)
    return out


def main(length=5.0):
    t = np.linspace(-20, 260, 2801)
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    ax.plot(t, at_scope(t, length, np.inf, 50), color=BLUE, label=r"scope at $\mathrm{50\ \Omega}$")
    ax.plot(t, at_scope(t, length, np.inf, 1e6), color=RED, ls="-.", label=r"scope at $\mathrm{1\ M\Omega}$")
    ax.set(xlabel="time [ns]", ylabel="signal at the scope", xlim=(-20, 250), ylim=(-2.3, 1.2), title="open source")
    ax.legend(loc="upper right", borderaxespad=0.2)
    ax = axs[1]
    for r, c, ls, lab in ((50, BLUE, "-", r"$\mathrm{50\ \Omega}$"), (25, ORANGE, "--", r"$\mathrm{25\ \Omega}$ (two in parallel)"),
                          (93, RED, "-.", r"$\mathrm{93\ \Omega}$")):
        ax.plot(t, at_scope(t, length, np.inf, r), color=c, ls=ls, label=lab)
    ax.set(xlabel="time [ns]", xlim=(-20, 250), ylim=(-1.5, 1.1), title="slightly wrong termination")
    ax.legend(loc="upper right", borderaxespad=0.2)
    save(fig, "reflections")
    print(f"round trip in {length} m: {2*length/V:.0f} ns")
    for r in (0, 25, 50, 75, 93, 1e6):
        print(f"R = {r:9.0f} ohm: rho = {rho(r):+.3f}, first pulse height {-(at_scope(t, length, np.inf, r)[t < 40]).min():.2f}")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 5.0)
