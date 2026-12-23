"""Electrons from a strontium-90 source: the two beta spectra, and which electrons reach a trigger behind a sensor.

Allowed beta shapes with a non-relativistic Fermi function. Both decays are in fact first-forbidden
unique, so the true shapes differ somewhat and the fractions are estimates. Ranges from the Katz-Penfold formula.
Run with: sr90_spectrum.py [material between source and trigger, g/cm2]
"""
import sys
import numpy as np
from style import *

ME, ALPHA = 0.51099895, 1/137.036
DECAYS = {"$^{90}$Sr": (0.546, 39), "$^{90}$Y": (2.280, 40)}     # end point in MeV, Z of the daughter


def beta_spectrum(T, Q, Z):
    E = T + ME
    p = np.sqrt(E**2 - ME**2)
    eta = Z*ALPHA*E/np.maximum(p, 1e-9)
    F = 2*np.pi*eta/(1 - np.exp(-2*np.pi*eta))
    return np.where(T < Q, F*p*E*(Q - T)**2, 0.0)


def katz_penfold(T):
    """Practical range of electrons in g/cm2 (T in MeV), for light materials."""
    T = np.asarray(T, float)
    return np.where(T < 2.5, 0.412*T**(1.265 - 0.0954*np.log(T)), 0.530*T - 0.106)


def main(material=0.17):
    T = np.linspace(1e-3, 2.4, 4000)
    dT = T[1] - T[0]
    spec = {k: beta_spectrum(T, *v) for k, v in DECAYS.items()}
    spec = {k: s/(s.sum()*dT) for k, s in spec.items()}             # one electron per decay each
    total = sum(spec.values())
    R = katz_penfold(T)
    passed = total*(R > material)
    tmin = T[np.argmax(R > material)]
    print(f"material {material} g/cm2 ({material/2.329*1e4:.0f} um of silicon equivalent): electrons need T > {tmin:.2f} MeV")
    for k, s in spec.items():
        print(f"  {k:12s}: mean T {np.sum(T*s)*dT:.3f} MeV, fraction reaching the trigger {np.sum(s*(R > material))*dT:.3f}")
    frac = passed.sum()*dT/2
    print(f"  of all electrons: {frac:.3f} reach it; of those, {np.sum(spec['$^{90}$Y']*(R > material))*dT/2/frac:.2f} come from Y-90")
    print(f"  mean kinetic energy of the triggering electrons {np.sum(T*passed)/passed.sum():.2f} MeV, "
          f"share above 1 MeV {passed[T > 1].sum()/passed.sum():.2f}")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    for (k, s), c, ls in zip(spec.items(), (ORANGE, BLUE), ("--", "-.")):
        ax.plot(T, s, color=c, ls=ls, label=k)
    ax.plot(T, total, color=INK, label="sum")
    ax.fill_between(T, 0, passed, color=BLUE, alpha=0.18, lw=0, label="reaches the trigger")
    ax.set(xlabel="kinetic energy [MeV]", ylabel="electrons per decay and MeV", xlim=(0, 2.4), ylim=(0, 4.2))
    ax.legend(loc="upper right")
    ax = axs[1]
    mats = np.linspace(0, 1.0, 200)
    for (k, s), c, ls in zip(spec.items(), (ORANGE, BLUE), ("--", "-.")):
        ax.plot(mats/2.329*10, [np.sum(s*(R > m))*dT for m in mats], color=c, ls=ls, label=k)
    ax.axvline(material/2.329*10, color=MUTED, lw=0.9, ls=":")
    ax.set(xlabel="material before the trigger [mm Si]", ylabel="fraction reaching the trigger",
           xlim=(0, 4.3), ylim=(0, 1.05))
    ax.legend(loc="upper right")
    save(fig, "sr90_spectrum")


if __name__ == "__main__":
    main(*(float(x) for x in sys.argv[1:2]))
