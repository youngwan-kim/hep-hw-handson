"""Two weapons of a liquid-xenon detector: self-shielding, and the ratio of charge to light.

Left: gamma rays that reach a given depth without any interaction (attenuation from XCOM).
Right: invented bands for electron and nuclear recoils, tuned to the published rejection of 99.7 % at 50 % acceptance.
Run with: xenon_background.py depth_cm
"""
import sys
import numpy as np
from scipy.stats import norm
from style import *

RHO, MU = 2.953, {"0.5 MeV": 0.09699, "1 MeV": 0.05785, "2 MeV": 0.04078}     # g/cm3, cm2/g


def main(depth=15.):
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]; x = np.linspace(0, 40, 200)
    for (n, mu), c, ls in zip(MU.items(), (BLUE, ORANGE, RED), ("-", "--", "-.")):
        ax.plot(x, np.exp(-mu*RHO*x), color=c, ls=ls, label=n)
        print(f"{n}: mean free path {1/(mu*RHO):.1f} cm, fraction beyond {depth:.0f} cm {np.exp(-mu*RHO*depth):.1e}")
    ax.set(yscale="log", xlabel="depth in xenon [cm]", ylabel="fraction without a collision", xlim=(0, 40), ylim=(1e-4, 1.5), title="self-shielding")
    ax.legend(loc="lower left")
    ax = axs[1]; rng = np.random.default_rng(2)
    sep = norm.isf(0.003)                                # bands 2.75 sigma apart: 99.7 % rejection at the median
    s1 = rng.uniform(5, 80, 2000); w = 0.12
    er = 2.75 - 0.25*np.log10(s1/5) + w*rng.standard_normal(s1.size)
    nr = 2.75 - 0.25*np.log10(s1/5) - sep*w + w*rng.standard_normal(s1.size)
    ax.plot(s1[:1500], er[:1500], ".", ms=2.2, color=BLUE, label="electrons, gammas")
    ax.plot(s1[1500:], nr[1500:], "^", ms=2.6, color=RED, label="neutrons, WIMPs")
    g = np.linspace(5, 80, 50); ax.plot(g, 2.75 - 0.25*np.log10(g/5) - sep*w, color=INK, lw=1)
    ax.set(xlabel="light S1 [photons]", ylabel=r"$\mathrm{log}_{\mathrm{10}}$(S2/S1)", xlim=(0, 85), ylim=(1.7, 3.75), title="charge over light")
    ax.legend(loc="upper right", markerscale=2.5, handletextpad=0.1)
    save(fig, "xenon_background")
    cut = 2.75 - 0.25*np.log10(s1/5) - sep*w
    print(f"separation {sep:.2f} sigma; below the line: {100*np.mean(er < cut):.2f} % of electron recoils, {100*np.mean(nr < cut):.0f} % of nuclear recoils")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:2]))
