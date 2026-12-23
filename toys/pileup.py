"""Pile-up: vertices that merge, and energy added to a jet."""
import numpy as np
from style import *
RHO = 0.5          # GeV per unit area and interaction (CMS, arXiv:1607.03663), as is the 4 cm spread along the beam


def merged(mu, sz=40., dz=0.5, n=4000, rng=None):
    """Chance that the interesting collision has another one within dz [mm]; sz = spread along the beam [mm]."""
    rng = rng or np.random.default_rng(3)
    z0 = rng.normal(0, sz, n); k = rng.poisson(mu, n)
    return np.mean([np.any(abs(rng.normal(0, sz, m) - z) < dz) for z, m in zip(z0, k)])


def main():
    for mu in (34, 56, 200):
        print(f"mu {mu}: peak density {mu/(np.sqrt(2*np.pi)*40):.2f}/mm, merged {100*merged(mu, n=40000):.0f}%, jet offset R=0.4: {RHO*mu*np.pi*.16:.0f} GeV")
    mu = np.array([5, 10, 20, 34, 56, 80, 120, 160, 200])
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    axs[0].plot(mu, [100*merged(m, n=20000) for m in mu], color=RED, marker="s", ms=4, ls="--", label="position only")
    # with time: another vertex must also lie within 2 sqrt(2) x 30 ps = 85 ps, spread 180 ps, taken as independent of z
    rng = np.random.default_rng(4)
    def both(m, n=20000):
        out = 0
        for k in rng.poisson(m, n):
            z0, t0 = rng.normal(0, 40), rng.normal(0, 180)
            out += np.any((abs(rng.normal(0, 40, k) - z0) < .5) & (abs(rng.normal(0, 180, k) - t0) < 85))
        return 100*out/n
    y = [both(m) for m in mu]; print("with time at 200: %.0f%%" % y[-1])
    axs[0].plot(mu, y, color=BLUE, marker="o", ms=4, label="position and time")
    axs[0].set(xlabel="collisions per crossing", ylabel="vertex shared with another [%]", xlim=(0, 210), ylim=(0, 100)); axs[0].legend(loc="upper left")
    pt = np.logspace(1, 3, 100)
    for m, c, ls in ((34, BLUE, "-"), (56, ORANGE, "--"), (200, RED, "-.")):
        axs[1].plot(pt, 100*RHO*m*np.pi*.16/pt, color=c, ls=ls, label=f"{m} collisions")
    axs[1].set(xscale="log", yscale="log", xlim=(10, 1000), ylim=(0.3, 2000), xlabel=r"jet $p_\mathrm{T}$ [GeV]", ylabel="energy added by pile-up [%]"); axs[1].legend(loc="upper right")
    save(fig, "pileup")


if __name__ == "__main__":
    main()
