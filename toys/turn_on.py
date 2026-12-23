"""Trigger turn-on: a threshold on a coarse online energy, seen against the better offline energy."""
import sys
import numpy as np
from scipy.stats import norm
from style import *


def eff(pt, thr, res):
    return norm.cdf((pt - thr)/(res*pt))


def main(thr=40., res=0.2, power=5.):
    pt = np.linspace(5, 120, 4000)
    e = eff(pt, thr, res)
    print("95%% at %.0f, 99%% at %.0f GeV" % (pt[np.argmax(e > .95)], pt[np.argmax(e > .99)]))
    f = pt**-power
    acc = f*e
    print("share of accepted events truly below threshold: %.0f%%" % (100*acc[pt < thr].sum()/acc.sum()))
    print("rate relative to a perfect trigger: %.2f" % (acc.sum()/f[pt >= thr].sum()))
    e2 = eff(pt, thr, res/2); print("half the resolution: %.2f" % ((f*e2).sum()/f[pt >= thr].sum()))
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    ax.plot(pt, e, color=BLUE, label=f"resolution {100*res:.0f}%"); ax.plot(pt, e2, color=ORANGE, ls="--", label=f"resolution {50*res:.0f}%")
    ax.axvline(thr, color=MUTED, lw=0.9); ax.text(thr - 2, 1.05, "threshold", color=MUTED, fontsize=8.5, ha="right")
    ax.set(xlabel=r"offline $p_\mathrm{T}$ [GeV]", ylabel="trigger efficiency", xlim=(10, 110), ylim=(0, 1.15)); ax.legend(loc="lower right", fontsize=8.5)
    ax = axs[1]; s = f/f[np.argmin(abs(pt - 20))]
    ax.plot(pt, s, color=INK, label="all jets"); ax.plot(pt, s*e, color=BLUE, label="accepted"); ax.fill_between(pt, 1e-9, s*e, where=pt < thr, color=RED, alpha=0.25, lw=0, label="below threshold")
    ax.axvline(thr, color=MUTED, lw=0.9)
    ax.set(yscale="log", xlabel=r"offline $p_\mathrm{T}$ [GeV]", ylabel="rate [arbitrary units]", xlim=(20, 110), ylim=(1e-4, 5)); ax.legend(loc="upper right")
    save(fig, "turn_on")


if __name__ == "__main__":
    main(*[float(x) for x in sys.argv[1:]])
