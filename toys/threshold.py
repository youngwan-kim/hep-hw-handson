"""Efficiency and noise occupancy of a thin silicon detector as a function of threshold.

Usage: threshold.py [noise in electrons] [fraction of the charge seen by one channel]
"""
import sys
import numpy as np
from scipy.stats import norm
from style import *
from landau import layer, simulate


def main(noise=1000., share=1.0):
    rng = np.random.default_rng(3)
    q = simulate(layer(300.), 400_000, rng)*1e6/3.65*share
    thr = np.linspace(0, 25000, 251)
    edges = np.sort(q)
    eff = np.array([norm.sf((t - edges[::40])/noise).mean() for t in thr])
    occ = norm.sf(thr/noise)
    ok = thr[(eff > 0.99) & (occ < 1e-4)]
    print(f"noise {noise:.0f} e, share {share}: median signal {np.median(q):.0f} e")
    for k in (3, 4, 5):
        i = np.argmin(abs(thr - k*noise))
        print(f"  threshold {thr[i]:.0f} e ({k} sigma): efficiency {eff[i]:.5f}, noise occupancy {occ[i]:.1e}")
    print(f"  window with eff > 99% and occupancy < 1e-4: {ok.min() if ok.size else None} to {ok.max() if ok.size else None} e")
    fig, ax = plt.subplots(figsize=SINGLE)
    ax.plot(thr/1e3, 1 - eff, color=BLUE, label="inefficiency")
    ax.plot(thr/1e3, occ, color=RED, ls="-.", label="noise occupancy")
    if ok.size:
        ax.axvspan(ok.min()/1e3, ok.max()/1e3, color=ORANGE, alpha=0.18, lw=0)
        ax.text((ok.min() + ok.max())/2e3, 0.3, "safe window", ha="center")
    ax.set(yscale="log", ylim=(1e-6, 3), xlim=(0, 20), xlabel=r"threshold [$\mathrm{10^3}$ electrons]", ylabel="probability")
    ax.legend(loc="center", bbox_to_anchor=(0.52, 0.5))
    save(fig, "threshold")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:]))
