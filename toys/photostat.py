"""How the number of detected photons limits energy resolution and the efficiency of a counter."""
import numpy as np
from scipy.stats import poisson
from style import *


def main():
    n = np.logspace(0, 4, 300)
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    for F, c, ls in ((1.0, BLUE, "-"), (1.3, ORANGE, "--"), (2.0, RED, "-.")):
        ax.plot(n, 100*np.sqrt(F/n), color=c, ls=ls, label=rf"$f_N = \mathrm{{{F}}}$")
    ax.set(xscale="log", yscale="log", xlim=(1, 1e4), ylim=(0.7, 200), xlabel="photoelectrons", ylabel="relative spread [%]")
    ax.legend(loc="upper right")
    m = np.linspace(1, 30, 200)
    ax = axs[1]
    for k, c, ls in ((1, BLUE, "-"), (3, ORANGE, "--"), (5, RED, "-.")):
        ax.plot(m, poisson.cdf(k - 1, m), color=c, ls=ls, label=rf"at least {k}")
        print(f"threshold {k}: 99% efficient for mean above {m[np.argmax(poisson.sf(k-1, m) > 0.99)]:.1f}")
    ax.set(yscale="log", xlim=(0, 30), ylim=(1e-5, 2), xlabel="mean photoelectrons", ylabel="inefficiency")
    ax.legend(loc="upper right")
    save(fig, "photostat")


if __name__ == "__main__":
    main()
