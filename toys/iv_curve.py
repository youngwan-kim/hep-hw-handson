"""Current-voltage curves of a silicon sensor: a healthy one, two faulty ones, and the effect of temperature.

Simple model: bulk current grows with the depleted width (square root of V) until full
depletion, then stays flat; breakdown adds a steep exponential; a dirty or damp
surface adds an ohmic path. The numbers are illustrative.
"""
import sys
import numpy as np
from style import *

KB, EA = 8.617333e-5, 1.2           # eV/K; activation energy used by the PDG


def temperature_factor(t_c, ref_c=20.0):
    """Bulk current at t_c relative to ref_c, I ~ T^2 exp(-Ea/2kT)."""
    t, r = t_c + 273.15, ref_c + 273.15
    return (t/r)**2*np.exp(-EA/(2*KB)*(1/t - 1/r))


def sensor(v, i_bulk=50.0, v_fd=80.0, v_bd=900.0, r_surface=np.inf):
    """Current in nA. v in volts, r_surface in gigaohm."""
    v = np.asarray(v, float)
    bulk = i_bulk*np.sqrt(np.clip(v/v_fd, 0, 1))*(1 + 0.0002*np.clip(v - v_fd, 0, None))
    return bulk + np.exp(np.clip((v - v_bd)/12, None, 50)) + v/r_surface


def main(t_c=20.0):
    v = np.linspace(0, 700, 701)
    k = temperature_factor(t_c)
    fig, axs = plt.subplots(1, 2, figsize=WIDE, sharey=True)
    ax = axs[0]
    for kw, lab, c, ls in (({}, "healthy", BLUE, "-"),
                           ({"v_bd": 300}, "early breakdown", RED, "-."),
                           ({"r_surface": 1.2}, "surface leakage", ORANGE, "--")):
        ax.plot(v, np.minimum(k*sensor(v, **kw), 2000), color=c, ls=ls, label=lab)
    ax.axhline(2000, color=MUTED, lw=0.8)
    ax.text(690, 2500, "current limit", ha="right", color=MUTED)
    ax.set(yscale="log", ylim=(1, 1e5), xlim=(0, 700), xlabel="reverse bias [V]", ylabel="current [nA]",
           title="same temperature")
    ax.legend(loc="upper left", borderaxespad=0.2)
    ax = axs[1]
    for t, c, ls in ((30, RED, "-."), (20, BLUE, "-"), (0, ORANGE, "--")):
        ax.plot(v, temperature_factor(t)*sensor(v), color=c, ls=ls, label=rf"$\mathrm{{{t}}}$ °C")
    ax.set(xlabel="reverse bias [V]", xlim=(0, 700), title="healthy sensor")
    ax.legend(loc="upper left", borderaxespad=0.2)
    save(fig, "iv_curve")
    for t in (30, 27, 10, 0, -20):
        print(f"current at {t:4d} C relative to 20 C: {temperature_factor(t):.4f}")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 20.0)
