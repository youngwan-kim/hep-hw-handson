"""Expected precision of a fitted track: momentum and impact parameter, from hit errors and multiple scattering.

Transverse plane, high-momentum approximation: y(r) = d0 + phi r + kappa r^2/2, with kappa = 0.3 B/pT.
"""
import numpy as np
from style import *

# radius [m], hit error [m], thickness [X0]; a simplified all-silicon tracker
PIPE = [(0.022, None, 0.003)]
PIXEL = [(r, 10e-6, 0.015) for r in (0.029, 0.068, 0.109, 0.160)]
STRIP = [(r, 30e-6, 0.025) for r in np.linspace(0.25, 1.08, 10)]
TRACKER = PIPE + PIXEL + STRIP


def fit(pt, layers=TRACKER, B=3.8, hits=True, scatter=True):
    """Return (sigma_pt/pt, sigma_d0 [m]) for a pion at 90 degrees; pt in GeV."""
    r = np.array([l[0] for l in layers]); t = np.array([l[2] for l in layers])
    m = np.array([l[1] is not None for l in layers])
    s = np.array([l[1] or 0. for l in layers])
    bp = pt**2/np.hypot(pt, 0.13957)
    th = 0.0136/bp*np.sqrt(t)*(1 + 0.038*np.log(t)) if scatter else np.zeros_like(t)
    lever = np.clip(r[:, None] - r[None, :], 0, None)           # hit i, scatterer k
    V = (lever*th**2) @ lever.T + np.diag(s**2 if hits else np.full_like(s, 1e-14))
    V = V[np.ix_(m, m)]
    H = np.stack([np.ones(m.sum()), r[m], r[m]**2/2], 1)
    C = np.linalg.inv(H.T @ np.linalg.solve(V, H))
    return np.sqrt(C[2, 2])*pt/(0.3*B), np.sqrt(C[0, 0])


def main():
    # check against the Gluckstern formula: N equal layers, no material
    N, L = 14, 1.0
    eq = [(x, 30e-6, 1e-9) for x in np.linspace(0, L, N)]
    print("fit %.4f  Gluckstern %.4f at 100 GeV" % (fit(100, eq, scatter=False)[0], 30e-6/L**2*np.sqrt(720/(N + 4))*100/(0.3*3.8)))
    pt = np.logspace(-0.3, 3, 200)
    full = np.array([fit(p) for p in pt]); h = np.array([fit(p, scatter=False) for p in pt])
    for p in (1, 10, 100, 1000):
        print(f"pT {p}: {100*fit(p)[0]:.2f}%, hits only {100*fit(p, scatter=False)[0]:.2f}%, d0 {1e6*fit(p)[1]:.1f} um")
    noin = [l for l in TRACKER if l[0] != 0.029]
    d1 = np.array([fit(p, noin)[1] for p in pt])
    for p in (1, 10, 100):
        print(f"without first layer, pT {p}: {1e6*fit(p, noin)[1]:.1f} um")
    for lab, kw in (("half field", dict(B=1.9)), ("double material", dict(layers=[(a, b, 2*c) for a, b, c in TRACKER]))):
        print(lab, [round(100*fit(p, **kw)[0], 2) for p in (1, 10, 100)])
    ms = np.sqrt(np.maximum(full[:, 0]**2 - h[:, 0]**2, 0))
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    ax.plot(pt, 100*full[:, 0], color=INK, label="total")
    ax.plot(pt, 100*h[:, 0], color=BLUE, ls="--", label="hit precision")
    ax.plot(pt, 100*ms, color=ORANGE, ls="-.", label="scattering")
    ax.set(xscale="log", yscale="log", xlim=(0.5, 1000), ylim=(0.05, 50), xlabel=r"$p_\mathrm{T}$ [GeV]", ylabel=r"$\sigma(p_\mathrm{T})/p_\mathrm{T}$ [%]")
    ax.legend(loc="upper left")
    ax = axs[1]
    ax.plot(pt, 1e6*full[:, 1], color=INK, label="all layers")
    ax.plot(pt, 1e6*d1, color=RED, ls="--", label="first layer dead")
    ax.set(xscale="log", yscale="log", xlim=(0.5, 1000), ylim=(5, 600), xlabel=r"$p_\mathrm{T}$ [GeV]", ylabel=r"$\sigma(d_0)$ [µm]")
    ax.legend(loc="upper right")
    save(fig, "track_fit")


if __name__ == "__main__":
    main()
