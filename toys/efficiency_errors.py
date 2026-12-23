"""How often does an efficiency interval contain the truth? Wald, Wilson and Clopper-Pearson.

Coverage is computed exactly by summing binomial probabilities.
Run with: efficiency_errors.py [number of trials n]
"""
import sys
import numpy as np
from scipy.stats import beta, binom, norm
from style import *

Z = norm.ppf(0.8413)     # one standard deviation, 68.3% central interval
CL = 0.6827


def wald(k, n):
    e = k/n
    s = np.sqrt(e*(1 - e)/n)
    return e - Z*s, e + Z*s


def wilson(k, n):
    e = k/n
    c = (e + Z**2/(2*n))/(1 + Z**2/n)
    h = Z/(1 + Z**2/n)*np.sqrt(e*(1 - e)/n + Z**2/(4*n**2))
    return c - h, c + h


def clopper_pearson(k, n, cl=CL):
    a = (1 - cl)/2
    lo = np.where(k > 0, beta.ppf(a, k, n - k + 1), 0.0)
    hi = np.where(k < n, beta.ppf(1 - a, k + 1, n - k), 1.0)
    return lo, hi


def coverage(method, n, eps):
    k = np.arange(n + 1)
    lo, hi = method(k, n)
    p = binom.pmf(k[None, :], n, eps[:, None])
    inside = (lo[None, :] <= eps[:, None]) & (eps[:, None] <= hi[None, :])
    return (p*inside).sum(axis=1)


def main(n=50):
    n = int(n)
    eps = np.linspace(0.5, 0.999, 1500)
    res = {m.__name__: coverage(m, n, eps) for m in (wald, wilson, clopper_pearson)}
    hi = eps > 0.9
    for k, v in res.items():
        print(f"n={n}, {k:16s}: coverage for eps 0.90-0.999 averages {v[hi].mean():.3f}, minimum {v[hi].min():.3f}")
    for k in (48, 50):
        print(f"k={k} of {n}: Wald {np.round(wald(k, n), 3)}, Wilson {np.round(wilson(k, n), 3)}, "
              f"CP {np.round(clopper_pearson(np.array(k), n), 3)}")
    for nn in (50, 100, 300, 1000):
        lo95 = (0.05)**(1/nn)           # one-sided 95% CP lower limit for k = n
        print(f"all {nn} passed: 95% lower limit {lo95:.4f}; rule of three 1-3/n = {1 - 3/nn:.4f}")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    for (k, v), c, ls, lab in zip(res.items(), (RED, BLUE, ORANGE), ("-", "-", "-"),
                                  ("simple formula", "Wilson", "Clopper–Pearson")):
        ax.plot(eps, v, color=c, ls=ls, lw=0.7, label=lab)
    ax.axhline(CL, color=INK, lw=0.8, ls=":")
    ax.text(0.52, 0.6, "68.3%", fontsize=8.5)
    ax.set(xlabel="true efficiency", ylabel=f"coverage, n = {n}", xlim=(0.5, 1), ylim=(0.2, 1.02))
    ax.legend(loc="lower left")
    ax = axs[1]
    rng = np.random.default_rng(3)
    true = 0.97
    k = rng.binomial(n, true, 25)
    i = np.arange(25)
    lw, hw = wald(k, n)
    lc, hc = clopper_pearson(k, n)
    ax.errorbar(i - 0.15, k/n, yerr=[k/n - lw, hw - k/n], fmt="o", ms=3, color=RED, lw=0.9, label="simple formula")
    ax.errorbar(i + 0.15, k/n, yerr=[k/n - lc, hc - k/n], fmt="s", ms=3, color=ORANGE, lw=0.9, label="Clopper–Pearson")
    ax.axhline(true, color=INK, lw=0.8, ls=":")
    ax.set(xlabel="repeated measurement", ylabel=f"efficiency, n = {n}", xlim=(-1, 25), ylim=(0.84, 1.03))
    ax.legend(loc="lower left")
    print(f"right panel: {np.sum((lw > true) | (hw < true))} of 25 simple intervals miss {true}, "
          f"{np.sum((lc > true) | (hc < true))} Clopper-Pearson intervals miss; {np.sum(k == n)} show 100%")
    save(fig, "efficiency_errors")


if __name__ == "__main__":
    main(*(float(x) for x in sys.argv[1:2]))
