"""Depleting a silicon diode: electric field through the sensor and capacitance against voltage.

Usage: depletion.py [thickness um] [resistivity kOhm cm]   (n-type bulk)
"""
import sys
import numpy as np
from style import *

Q, EPS = 1.602e-19, 11.9*8.854e-14        # C, F/cm
MU_E = 1450.                              # cm^2/Vs


def doping(rho_k):
    """Effective doping [1/cm^3] of n-type silicon from its resistivity [kOhm cm]."""
    return 1/(Q*MU_E*rho_k*1e3)


def vfd(d_um, rho_k):
    """Full-depletion voltage, neglecting the built-in voltage."""
    return Q*doping(rho_k)*(d_um*1e-4)**2/(2*EPS)


def width(v, d_um, rho_k):
    return np.minimum(d_um*np.sqrt(v/vfd(d_um, rho_k)), d_um)


def main(d=300., rho=4.):
    V = vfd(d, rho)
    print(f"{d:.0f} um, {rho:g} kOhm cm: doping {doping(rho):.2e}/cm3, full depletion at {V:.0f} V, C = {EPS/(d*1e-4)*1e12:.0f} pF/cm2")
    for x in (50, 100, 150, 300):
        print(f"  {x} um: {vfd(x, rho):.1f} V")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    x = np.linspace(0, d, 400)
    for k, c, ls in ((0.5, ORANGE, "--"), (1, BLUE, "-"), (2, RED, "-.")):
        v = k*V
        w = width(v, d, rho)
        E = 2*min(v, V)/(w*1e-4)*np.clip(1 - x/w, 0, None) + max(v - V, 0)/(d*1e-4)
        axs[0].plot(x, E/1e3, color=c, ls=ls, label={0.5: "half depleted", 1: "just depleted", 2: "over-depleted"}[k])
    axs[0].set(xlabel="depth from the junction [µm]", ylabel="electric field [kV/cm]", xlim=(0, d), ylim=(0, 14))
    axs[0].legend(loc="upper right")
    v = np.linspace(1, 250, 500)
    axs[1].plot(v, (EPS/(width(v, d, rho)*1e-4)*1e12)**-2*1e3, color=BLUE)
    axs[1].axvline(V, color=MUTED, lw=0.8)
    axs[1].text(V + 5, 0.15, "full depletion", color=MUTED)
    axs[1].set(xlabel="reverse bias [V]", ylabel=r"$\mathrm{1}/C^\mathrm{2}$ [$\mathrm{10^{-3}}$ (pF/cm$^\mathrm{2}$)$^\mathrm{-2}$]", xlim=(0, 250), ylim=(0, 1.0))
    save(fig, "depletion")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:]))
