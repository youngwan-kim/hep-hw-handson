"""Muon energy loss in iron: ionisation against radiative losses, from PDG tables."""
import numpy as np
from style import *


def table(name):
    rows = []
    for line in open(DATA/f"muE_{name}.txt"):
        f = line.split()
        if len(f) == 12:
            try:
                rows.append([float(v) for v in f])
            except ValueError:
                pass
    return np.array(rows)   # T p ion brems pair nuc rad total range delta beta restricted


def main():
    t = table("iron_Fe")
    t = t[(t[:, 0] > 3e2) & (t[:, 0] < 2e7)]
    E = t[:, 0]/1e3
    fig, ax = plt.subplots(figsize=SINGLE)
    ax.plot(E, t[:, 7], color=INK, lw=2.0, label="total")
    ax.plot(E, t[:, 2], color=BLUE, lw=1.4, label="ionisation")
    ax.plot(E, t[:, 6], color=ORANGE, ls="--", lw=1.4, label="radiative")
    ec = np.exp(np.interp(0, np.log(t[:, 6]/t[:, 2]), np.log(E)))
    print(f"muon critical energy in iron: {ec:.0f} GeV")
    for e0 in (10, 100, 1000):
        print(f"  {e0} GeV: total {np.interp(e0, E, t[:, 7]):.3f} MeV cm2/g")
    ax.axvline(ec, color=MUTED, lw=0.8)
    ax.text(ec*1.12, 0.14, f"critical energy\n{ec:.0f} GeV", color=INK)
    ax.set(xscale="log", yscale="log", xlim=(1, 1e4), ylim=(0.1, 100),
           xlabel="muon kinetic energy [GeV]", ylabel=r"mean $-dE/dx$ in iron [MeV cm$^\mathrm{2}$/g]")
    ax.legend(loc="upper left")
    save(fig, "muon_loss")


if __name__ == "__main__":
    main()
