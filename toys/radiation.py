"""Silicon under irradiation: leakage current, and an illustrative full-depletion voltage."""
import numpy as np
from style import *
ALPHA = 4e-17            # A/cm at 20 C, after the standard annealing (PDG 2024)
EA, KB = 1.2, 8.617e-5


def scale(T, T0=293.15):
    return (T/T0)**2*np.exp(-EA/(2*KB)*(1/T - 1/T0))


def leak(phi, vol, TC=20.):
    """Amperes for fluence [cm^-2] and volume [cm^3]."""
    return ALPHA*phi*vol*scale(TC + 273.15)


def vdep(phi, N0, d=0.03, beta=0.02, c=4e-14):
    """N0 > 0 for n-type (donors removed by radiation), N0 < 0 for p-type. beta and c are illustrative."""
    N = (N0*np.exp(-c*phi) if N0 > 0 else N0) - beta*phi
    return abs(N)*1.602e-19*d**2/(2*1.05e-12)


def main():
    v = 1*0.03
    for T in (20, 0, -10, -20):
        print(f"1 cm2 x 300 um after 1e15 at {T} C: {1e3*leak(1e15, v, T):.3f} mA, power at 600 V {1e3*600*leak(1e15, v, T):.0f} mW")
    print("100x150 um pixel, 285 um, 1e15, -10 C: %.1f nA" % (1e9*leak(1e15, 100e-4*150e-4*285e-4, -10)), " factor 20->0: %.1f, 20->-20: %.0f" % (1/scale(273.15), 1/scale(253.15)))
    phi = np.logspace(11, 16, 400)
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    for T, c, ls in ((20, RED, "-."), (0, ORANGE, "--"), (-20, BLUE, "-")):
        axs[0].plot(phi, 1e6*leak(phi, v, T), color=c, ls=ls, label=f"{T} °C".replace("-", "−"))
    axs[0].set(xscale="log", yscale="log", xlim=(1e12, 1e16), ylim=(0.01, 3e4), xlabel=r"fluence [$\mathrm{n_{eq}/cm^2}$]", ylabel=r"leakage current [µA/cm$^\mathrm{2}$]"); axs[0].legend(loc="upper left")
    axs[1].plot(phi, vdep(phi, 1.0e12), color=BLUE, label="n-type"); axs[1].plot(phi, vdep(phi, -2e12), color=ORANGE, ls="--", label="p-type")
    axs[1].axhline(800, color=MUTED, lw=0.9, ls=":"); axs[1].text(1.4e11, 950, "supply limit", fontsize=8.5, color=MUTED)
    axs[1].set(xscale="log", yscale="log", xlim=(1e11, 1e16), ylim=(1, 1e5), xlabel=r"fluence [$\mathrm{n_{eq}/cm^2}$]", ylabel="full-depletion voltage [V]"); axs[1].legend(loc="upper left")
    i = np.argmin(vdep(phi, 1e12)); print("type inversion at %.1e; p-type reaches 800 V at %.1e" % (phi[i], phi[np.argmax(vdep(phi, -2e12) > 800)]))
    save(fig, "radiation")


if __name__ == "__main__":
    main()
