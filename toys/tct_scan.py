"""Laser tests of a strip sensor: how deep light of each colour goes, and a scan across two strips.

Absorption lengths in silicon at 300 K from Green (2008), interpolated where needed.
Run with: tct_scan.py [laser spot sigma in um]
"""
import sys
import numpy as np
from scipy.stats import norm
from style import *

ABS_UM = {"405 nm": 0.12, "660 nm": 3.9, "1064 nm": 1050.}      # absorption length in um
D, PITCH, METAL = 300., 80., 20.                                 # um: thickness, strip pitch, aluminium width


def main(spot=8.0):
    for k, L in ABS_UM.items():
        print(f"{k:8s}: absorption length {L:g} um; fraction absorbed in {D:.0f} um: {1 - np.exp(-D/L):.3f}")
    x = np.linspace(-60, 140, 2001)                       # laser position; strips centred at 0 and 80 um
    fine = np.linspace(-300, 400, 7001)
    dx = fine[1] - fine[0]
    open_ = np.ones_like(fine)
    for c in (0, PITCH):
        open_[np.abs(fine - c) < METAL/2] = 0.0             # the metal on top reflects the light
    # light that enters at position u is shared between the strips; sharing width from diffusion
    share_sigma = 6.0
    to_a = norm.cdf((PITCH/2 - fine)/share_sigma)        # fraction collected on strip at 0
    qa, qb = [], []
    for xi in x:
        w = norm.pdf(fine, xi, spot)*open_*dx
        qa.append(np.sum(w*to_a)); qb.append(np.sum(w*(1 - to_a)))
    qa, qb = np.array(qa), np.array(qb)
    s = qa + qb
    print(f"spot sigma {spot} um: sum at the strip centre {s[np.argmin(abs(x))]:.2f}, between strips {s[np.argmin(abs(x - 40))]:.2f}")
    i = np.argmin(abs(qa/np.maximum(s, 1e-9) - 0.5) + 10*(x < 0))
    print(f"  equal sharing at {x[i]:.1f} um; 10-90% width of the sharing {np.ptp(x[(qa/s > 0.1) & (qa/s < 0.9) & (x > 0) & (x < 80)]):.1f} um")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    z = np.logspace(-2, np.log10(300), 1000)
    for (k, L), c, ls in zip(ABS_UM.items(), (BLUE, RED, INK), ("-", "--", "-.")):
        ax.plot(z, 1 - np.exp(-z/L), color=c, ls=ls, label=k)
    ax.set(xscale="log", xlabel="depth in silicon [µm]", ylabel="fraction of light absorbed", xlim=(0.01, 300), ylim=(0, 1.05))
    ax.legend(loc="center right")
    ax = axs[1]
    ax.plot(x, qa, color=BLUE, label="strip 1")
    ax.plot(x, qb, color=ORANGE, ls="--", label="strip 2")
    ax.plot(x, s, color=INK, lw=1.0, label="sum")
    for c in (0, PITCH):
        ax.axvspan(c - METAL/2, c + METAL/2, color=GRID, lw=0)
    ax.text(0, 1.12, "metal", ha="center", color=MUTED, fontsize=8.5)
    ax.set(xlabel="laser position [µm]", ylabel="collected charge [arb. units]", xlim=(-60, 140), ylim=(0, 1.25))
    ax.legend(loc="center right", fontsize=8.5)
    save(fig, "tct_scan")


if __name__ == "__main__":
    main(*(float(x) for x in sys.argv[1:2]))
