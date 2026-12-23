"""Mean energy loss from the Bethe equation, for three materials and several particles."""
import numpy as np
from style import *
from materials import *


def delta(bg, sh):
    """Sternheimer density-effect correction."""
    a, k, x0, x1, C, d0 = sh
    x = np.log10(bg)
    hi = 2*np.log(10)*x - C
    out = np.where(x >= x1, hi, hi + a*np.clip(x1 - x, 0, None)**k)
    return np.where(x < x0, d0*10**(2*(x - x0)), out)


def wmax(bg, M):
    g = np.sqrt(1 + bg**2)
    return 2*ME*bg**2/(1 + 2*g*ME/M + (ME/M)**2)


def dedx(bg, mat, M=MMU, density=True):
    """Mean mass stopping power in MeV cm2/g for charge 1."""
    m = MAT[mat]
    b2 = bg**2/(1 + bg**2)
    d = delta(bg, m["sh"]) if density else 0.0
    L = 0.5*np.log(2*ME*bg**2*wmax(bg, M)/(m["I"]*1e-6)**2) - b2 - d/2
    return K*m["ZA"]/b2*L


def main():
    bg = np.logspace(-0.8, 3, 600)
    fig, ax = plt.subplots(figsize=SINGLE)
    for mat, lab, c, ls in (("Ar", "argon gas", RED, "-."), ("Si", "silicon", BLUE, "-"),
                            ("Pb", "lead", ORANGE, "--")):
        y = dedx(bg, mat)
        ax.plot(bg, y, color=c, ls=ls, label=lab)
        i = y.argmin()
        print(f"{mat}: minimum {y[i]:.3f} MeV cm2/g at beta*gamma = {bg[i]:.2f}")
    ax.axvspan(3, 4, color=GRID, lw=0, alpha=0.8)
    ax.text(3.46, 0.82, "minimum", ha="center", va="bottom", color=MUTED)
    ax.text(0.8, 5, r"falls roughly as $\mathrm{1}/\beta^\mathrm{2}$", color=MUTED)
    ax.text(90, 2.75, "relativistic rise", color=MUTED, ha="center")
    ax.legend(loc="upper right")
    ax.set(xscale="log", yscale="log", xlim=(0.3, 1000), ylim=(0.75, 15),
           xlabel=r"$\beta\gamma = p/Mc$", ylabel=r"mean $-dE/dx$  [MeV cm$^\mathrm{2}$/g]")
    ax.set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.yaxis.minorticks_off()
    save(fig, "bethe")


if __name__ == "__main__":
    main()
