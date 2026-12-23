"""Fitting bench spectra: a SiPM finger spectrum, a MIP spectrum in silicon, and why the chi-square choice matters.

The SiPM events come from sipm_spectrum.py, the energy losses from landau.py.
All fits are binned Poisson likelihoods unless stated otherwise.
Run with: spectrum_fit.py [start of the MIP fit in thousands of electrons]
"""
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.stats import landau as landau_dist, norm
from style import *
from sipm_spectrum import fired
from landau import layer, simulate

W_SI = 3.6e-3      # keV per electron-hole pair in silicon


def poisson_nll(mu, n):
    mu = np.clip(mu, 1e-12, None)
    return np.sum(mu - n*np.log(mu))


# ---------------------------------------------------------------- SiPM fingers
def finger_model(p, c, width, kmax):
    ped, g, s0, s1 = p[:4]
    nk = np.exp(p[4:])
    k = np.arange(kmax + 1)
    s = np.sqrt(s0**2 + k*s1**2)
    return width*np.sum(nk[:, None]*norm.pdf(c[None, :], ped + k[:, None]*g, s[:, None]), axis=0)


def sipm(rng, n=100_000, mu=2.5, pxt=0.15, ped=50., gain=40., s0=4., s1=2., kmax=11):
    k = fired(mu, pxt, n, rng)
    q = ped + gain*k + rng.normal(0, np.sqrt(s0**2 + k*s1**2))
    e = np.arange(20, ped + gain*(kmax + 0.5), 2.0)
    h, _ = np.histogram(q, e)
    c = 0.5*(e[1:] + e[:-1])
    guess = np.r_[ped + 2, gain*0.95, 5., 1.5, np.log(np.bincount(k, minlength=kmax + 1)[:kmax + 1]*1.1 + 1)]
    f = lambda p: poisson_nll(finger_model(p, c, 2.0, kmax), h)
    r = minimize(f, guess, method="Powell", options=dict(maxiter=40000, xtol=1e-6, ftol=1e-9))
    r = minimize(f, r.x, method="Nelder-Mead", options=dict(maxiter=40000, xatol=1e-6, fatol=1e-9))
    p = r.x
    nk = np.exp(p[4:])
    mu_fit = -np.log(nk[0]/nk.sum())
    mean_fit = np.sum(np.arange(kmax + 1)*nk)/nk.sum()
    print(f"SiPM: gain fit {p[1]:.2f} (true {gain}), pedestal {p[0]:.2f} (true {ped})")
    print(f"  mean photons from empty flashes {mu_fit:.3f} (true {mu}); mean cells {mean_fit:.3f}; "
          f"crosstalk 1 - mu/mean = {1 - mu_fit/mean_fit:.3f} (true {pxt})")
    naive = (q.mean() - ped)/gain
    print(f"  mean charge / gain = {naive:.3f} cells: using it as the photon number overestimates by {100*(naive/mu - 1):.0f}%")
    return e, h, c, p, kmax


# ---------------------------------------------------------------- MIP in silicon
def langau(x, mpv, xi, sigma):
    """Landau with most probable value mpv and width xi, convolved with a Gaussian, on any grid x."""
    loc = mpv + 0.22278*xi
    d = 0.25*min(xi, sigma)
    g = np.arange(x.min() - 8*sigma, x.max() + 8*sigma, d)
    L = landau_dist.pdf(g, loc, xi)
    k = norm.pdf(np.arange(-8*sigma, 8*sigma + d, d), 0, sigma)*d
    conv = np.convolve(L, k, mode="same")
    return np.interp(x, g, conv)


def mip(rng, thick=300., enc=1500., n=20000, start=12.):
    L = layer(thick)
    e = simulate(L, n, rng)*1e3/W_SI                 # electrons
    clean = simulate(L, 2_000_000, rng)*1e3/W_SI
    hc, ec = np.histogram(clean, np.arange(0, 60000, 100))
    cc = 0.5*(ec[1:] + ec[:-1])
    i = hc.argmax()
    qf = np.polyfit(cc[i-8:i+9], hc[i-8:i+9], 2)          # parabola through the top, as in landau.py
    true_mpv = -qf[1]/2/qf[0]
    q = (e + rng.normal(0, enc, n))/1e3               # thousands of electrons
    edges = np.arange(0, 60.5, 0.5)
    h, _ = np.histogram(q, edges)
    c = 0.5*(edges[1:] + edges[:-1])
    sel = c > start
    f = lambda p: poisson_nll(p[3]*0.5*langau(c[sel], *p[:3]), h[sel])
    r = minimize(f, [22., 1.5, 1.5, n], method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-5, fatol=1e-7))
    mpv, xi, sg, A = r.x
    pk = (c > 18) & (c < 27)
    gfit = np.polyfit(c[pk], np.log(np.clip(h[pk], 1, None)), 2)
    gpeak = -gfit[1]/2/gfit[0]
    print(f"MIP in {thick:.0f} um Si with ENC {enc:.0f} e: true most probable deposit {true_mpv/1e3:.2f} ke")
    print(f"  Landau*Gauss fit: MPV {mpv:.2f} ke, width {xi:.2f} ke, Gauss {sg:.2f} ke (true noise {enc/1e3:.2f})")
    print(f"  peak of the measured histogram (parabola in log): {gpeak:.2f} ke; mean {q.mean():.2f} ke; "
          f"mean of lowest 80% {np.sort(q)[:int(0.8*n)].mean():.2f} ke")
    return edges, h, c, r.x


# ---------------------------------------------------------------- chi2 choices
def chi2_bias(rng, ntot=300, nbins=30, trials=3000):
    e = np.linspace(-3, 3, nbins + 1)
    c = 0.5*(e[1:] + e[:-1]); w = e[1] - e[0]
    model = lambda p: p[0]*w*norm.pdf(c, p[1], p[2])
    out = {"Neyman chi2": [], "Pearson chi2": [], "Poisson likelihood": []}
    for _ in range(trials):
        h = np.histogram(rng.normal(0, 1, rng.poisson(ntot)), e)[0]
        start = [h.sum(), 0., 1.]
        fs = {"Neyman chi2": lambda p: np.sum((h - model(p))**2/np.clip(h, 1, None)),
              "Pearson chi2": lambda p: np.sum((h - model(p))**2/np.clip(model(p), 1e-9, None)),
              "Poisson likelihood": lambda p: poisson_nll(model(p), h)}
        for k, f in fs.items():
            out[k].append(minimize(f, start, method="Nelder-Mead").x[0])
    print(f"Fitting a Gaussian peak of {ntot} events in {nbins} bins, {trials} times: mean fitted number of events")
    for k, v in out.items():
        print(f"  {k:19s}: {np.mean(v):6.1f}  ({100*(np.mean(v)/ntot - 1):+.1f}%)")


def main(start=12.):
    rng = np.random.default_rng(250)
    e1, h1, c1, p1, kmax = sipm(rng)
    e2, h2, c2, p2 = mip(rng, start=start)
    chi2_bias(rng)

    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    ax.stairs(h1/1e3, e1, color=BLUE, lw=1.0, fill=True, alpha=0.2)
    ax.stairs(h1/1e3, e1, color=BLUE, lw=1.0, label="simulated")
    xf = np.linspace(e1[0], e1[-1], 3000)
    ax.plot(xf, finger_model(p1, xf, 2.0, kmax)/1e3, color=INK, lw=0.9, label="fit")
    for k in range(0, 7):
        x0 = p1[0] + k*p1[1]
        ax.text(x0, finger_model(p1, np.array([x0]), 2.0, kmax)[0]/1e3 + 0.08, str(k), ha="center",
                fontsize=8.5, color=MUTED)
    ax.text(265, 2.7, "cells fired", color=MUTED, fontsize=8.5)
    ax.set(xlabel="charge [ADC counts]", ylabel=r"flashes [$\mathrm{10^3}$ per bin]", xlim=(20, 400), ylim=(0, 3.9))
    ax.legend(loc="upper right")
    ax = axs[1]
    ax.stairs(h2, e2, color=BLUE, lw=1.0, fill=True, alpha=0.2)
    ax.stairs(h2, e2, color=BLUE, lw=1.0, label="simulated")
    xf = np.linspace(start, 60, 1000)
    ax.plot(xf, p2[3]*0.5*langau(xf, *p2[:3]), color=INK, lw=1.1, label="Landau ⊗ Gauss fit")
    ax.axvline(p2[0], color=ORANGE, ls="--", lw=1.1, label=f"most probable {p2[0]:.1f}")
    ax.axvspan(0, start, color=GRID, lw=0)
    ax.text(start/2, 60, "not\nfitted", ha="center", color=MUTED, fontsize=8.5)
    ax.set(xlabel=r"charge [$\mathrm{10^3}$ electrons]", ylabel="events per bin", xlim=(0, 50), ylim=(0, 1500))
    ax.legend(loc="upper right")
    save(fig, "spectrum_fit")


if __name__ == "__main__":
    main(*(float(x) for x in sys.argv[1:2]))
