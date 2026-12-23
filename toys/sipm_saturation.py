"""Response of a SiPM with a finite number of cells to a short light flash."""
import numpy as np
from style import *


def response(n, cells):
    return cells*(1 - np.exp(-n/cells))


def main():
    n = np.logspace(1, 5, 300)
    fig, ax = plt.subplots(figsize=SINGLE)
    ax.plot(n, n, color=MUTED, lw=0.9, label="ideal")
    for c, col, ls in ((1000, RED, "-."), (10000, BLUE, "-")):
        ax.plot(n, response(n, c), color=col, ls=ls, label=f"{c//1000} 000 cells")
        x = np.logspace(0, 5, 100001)
        print(f"{c} cells: 5% low at {x[np.argmax(response(x, c) < 0.95*x)]:.0f} photons")
    ax.set(xscale="log", yscale="log", xlim=(10, 1e5), ylim=(10, 1e5), xlabel="photons that would be detected", ylabel="cells fired")
    ax.legend(loc="upper left")
    save(fig, "sipm_saturation")


if __name__ == "__main__":
    main()
