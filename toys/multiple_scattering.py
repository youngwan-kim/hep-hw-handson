"""Multiple scattering built from many single screened-Rutherford scatters (Moliere screening)."""
import sys
import numpy as np
from style import *
from materials import *


def theta0(p, beta, t):
    """PDG Gaussian width [rad]; p in MeV, t = x/X0, unit charge."""
    return 13.6/(beta*p)*np.sqrt(t)*(1 + 0.038*np.log(t/beta**2))


def simulate(p, M, Z, A, x, n, rng):
    """Projected angles [rad] after x g/cm2 of element (Z, A)."""
    beta = p/np.hypot(p, M)
    chi_c2 = 0.157*Z*(Z + 1)/A*x/(p*beta)**2
    chi_tf = 197.327/(0.885*52917.7*Z**(-1/3)*p)
    chi_a2 = chi_tf**2*(1.13 + 3.76*(Z/137.036/beta)**2)
    nmean = chi_c2/chi_a2
    out = np.empty(n)
    step = 5000
    for s in range(0, n, step):
        m = min(step, n - s)
        k = rng.poisson(nmean, m)
        u = rng.random(k.sum())
        th = np.sqrt(chi_a2*u/(1 - u))*np.cos(2*np.pi*rng.random(u.size))
        out[s:s+m] = np.bincount(np.repeat(np.arange(m), k), weights=th, minlength=m)
    return out, nmean


def main(p=1000.0, thick_um=300.0):
    rng = np.random.default_rng(2)
    m = MAT["Si"]
    x = thick_um*1e-4*m["rho"]
    beta = p/np.hypot(p, MPI)
    th, nmean = simulate(p, MPI, 14, 28.0855, x, 200_000, rng)
    t0 = theta0(p, beta, x/m["X0"])
    th, t0 = th*1e3, t0*1e3     # mrad
    core = np.quantile(np.abs(th), 0.6827)
    print(f"{p/1e3:g} GeV pion, {thick_um:g} um Si (x/X0 = {x/m['X0']:.4f}), {nmean:.0f} scatters on average")
    print(f"  theta0: PDG formula {t0:.3f} mrad, toy (half-width of central 68%) {core:.3f} mrad")
    for k in (3, 5):
        print(f"  beyond {k} theta0: toy {np.mean(np.abs(th) > k*t0):.2e}")
    fig, ax = plt.subplots(figsize=SINGLE)
    b = np.linspace(-8, 8, 81)
    h, e = np.histogram(th/t0, bins=b)
    d = h/th.size/np.diff(e)
    ax.stairs(np.where(d > 0, d, 1e-9), e, color=BLUE, lw=1.4, label="toy: sum of single scatters")
    g = np.linspace(-8, 8, 400)
    ax.plot(g, np.exp(-g*g/2)/np.sqrt(2*np.pi), color=ORANGE, ls="--", label=r"Gaussian of width $\theta_\mathrm{0}$")
    ax.set(yscale="log", ylim=(1e-5, 4), xlim=(-8, 8), xlabel=r"projected angle $\theta_\mathrm{plane}/\theta_\mathrm{0}$",
           ylabel="probability density")
    ax.legend(loc="upper right")
    save(fig, "multiple_scattering")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:]))
