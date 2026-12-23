"""Energy-loss fluctuations in a thin silicon layer, built up collision by collision.

Collisions above TCUT are sampled one by one from the 1/T^2 spectrum; the many
softer ones are replaced by their mean plus a small Gaussian spread. This ignores
atomic binding, so real thin sensors have a somewhat wider peak.
"""
import sys
import numpy as np
from style import *
from materials import *
from bethe import dedx, delta, wmax

TCUT = 0.5e-3   # MeV


def layer(thick_um, p=10e3, M=MMU, mat="Si"):
    m = MAT[mat]
    bg = p/M
    b2 = bg**2/(1 + bg**2)
    x = thick_um*1e-4*m["rho"]
    xi = K/2*m["ZA"]*x/b2
    W = wmax(bg, M)
    I = m["I"]*1e-6
    mpv = xi*(np.log(2*ME*bg**2/I) + np.log(xi/I) + 0.2 - b2 - delta(bg, m["sh"]))
    return dict(x=x, xi=xi, W=W, b2=b2, mean=float(dedx(bg, mat, M)*x), mpv=float(mpv))


def simulate(L, n, rng):
    xi, W, b2 = L["xi"], L["W"], L["b2"]
    nhard = xi*(1/TCUT - 1/W)                       # before the spin factor
    mean_hard = xi*(np.log(W/TCUT) - b2*(1 - TCUT/W))
    soft = L["mean"] - mean_hard                    # keeps the total equal to Bethe
    k = rng.poisson(nhard, n)
    u = rng.random(k.sum())
    T = 1/(1/TCUT - u*(1/TCUT - 1/W))
    T *= rng.random(T.size) < 1 - b2*T/W            # spin-0 factor, by rejection
    E = np.bincount(np.repeat(np.arange(n), k), weights=T, minlength=n)
    return E + rng.normal(soft, np.sqrt(xi*TCUT), n)


def main(thick=300.0):
    rng = np.random.default_rng(1)
    L = layer(thick)
    E = simulate(L, 1_000_000, rng)*1e3             # keV
    h, e = np.histogram(E, bins=np.arange(0, 400, 1.0))
    c = 0.5*(e[1:] + e[:-1])
    i = h.argmax()
    sel = slice(max(i-6, 0), i+7)
    q = np.polyfit(c[sel], h[sel], 2)
    peak = -q[1]/2/q[0]
    above = c[h > h.max()/2]
    print(f"{thick:.0f} um Si, 10 GeV muon: xi = {L['xi']*1e3:.2f} keV, Bethe mean = {L['mean']*1e3:.1f} keV")
    print(f"  most probable: toy {peak:.1f} keV, formula {L['mpv']*1e3:.1f} keV; "
          f"FWHM toy {above[-1]-above[0]+1:.0f} keV, 4 xi = {4e3*L['xi']:.1f} keV")
    print(f"  fraction of muons above the Bethe mean: {np.mean(E > L['mean']*1e3):.3f}")
    means = E.reshape(-1, 100).mean(axis=1)
    lo, med, hi = np.quantile(means, (0.05, 0.5, 0.95))
    print(f"  mean of 100 muons: median {med:.0f} keV, 90% of samples in {lo:.0f}-{hi:.0f} keV")
    fig, ax = plt.subplots(figsize=SINGLE)
    y = h/h.max()
    ax.stairs(y, e, fill=True, color=BLUE, alpha=0.18, lw=0)
    ax.stairs(y, e, color=BLUE, lw=1.3)
    ax.axvline(peak, color=INK, lw=1.2, label=f"most probable: {peak:.0f} keV")
    ax.axvline(L["mean"]*1e3, color=ORANGE, ls="--", label=f"Bethe mean: {L['mean']*1e3:.0f} keV")
    ax.text(310, 0.13, r"long tail from rare $\delta$ rays", color=MUTED, ha="right")
    ax.legend(loc="upper right")
    ax.set(xlim=(40, 320), ylim=(0, 1.15), xlabel="energy lost in the layer [keV]",
           ylabel="muons (peak = 1)")
    save(fig, "landau")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 300.0)
