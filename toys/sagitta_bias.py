"""What misalignment does to Z -> mu mu: random errors widen the peak, a coherent curvature bias hides in the average."""
import numpy as np
from style import *
MZ, GZ, RES = 91.19, 2.50, 0.012


def events(n, rng):
    """Z at rest in the transverse plane, muons at 90 degrees to the beam: pT = m/2, back to back."""
    m = rng.standard_cauchy(n)*GZ/2 + MZ
    phi = rng.uniform(-np.pi, np.pi, n)
    return m, phi


def measured(m, phi, rng, delta=lambda p: 0*p, extra=0.):
    """delta(phi) is a curvature bias in 1/GeV: 1/pT -> 1/pT + q delta."""
    k = 2/m
    s = np.hypot(RES, extra)
    kp = k*(1 + s*rng.standard_normal(len(m))) + delta(phi)
    km = k*(1 + s*rng.standard_normal(len(m))) - delta(phi + np.pi)
    return 2/np.sqrt(kp*km)


def main():
    rng = np.random.default_rng(8)
    m, phi = events(400000, rng)
    ok = abs(m - MZ) < 25; m, phi = m[ok], phi[ok]
    d = 4e-4                                        # 0.4 per TeV
    cases = (("perfect", measured(m, phi, rng), INK, "-"),
             ("random errors", measured(m, phi, rng, extra=0.025), ORANGE, "--"),
             ("coherent bias", measured(m, phi, rng, delta=lambda p: d*np.cos(p)), RED, "-."))
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    bins = np.linspace(80, 102, 56); pb = np.linspace(-np.pi, np.pi, 13)
    for lab, x, c, ls in cases:
        w = abs(x - MZ) < 8
        axs[0].hist(x, bins, histtype="step", color=c, ls=ls, label=lab, density=True, lw=1.4)
        prof = [np.median(x[w & (phi >= a) & (phi < b)]) for a, b in zip(pb[:-1], pb[1:])]
        axs[1].plot((pb[1:] + pb[:-1])/2, prof, color=c, ls=ls, marker="o", ms=3.5)
        q = np.percentile(x[w], [16, 50, 84])
        print(f"{lab}: median {q[1]:.2f}, half-width {(q[2]-q[0])/2:.2f}, profile range {min(prof):.2f} to {max(prof):.2f}")
    print(f"bias at 45.6 GeV: {100*d*45.6:.1f}%, at 1 TeV {100*d*1000:.0f}%")
    axs[0].set(xlabel=r"$m_{\mu\mu}$ [GeV]", ylabel="events (normalised)", xlim=(80, 102), ylim=(0, 0.32))
    axs[0].legend(loc="upper left", fontsize=8.5)
    axs[1].set(xlabel=r"$\phi$ of the positive muon", ylabel=r"median $m_{\mu\mu}$ [GeV]", xlim=(-np.pi, np.pi), ylim=(88.4, 94))
    save(fig, "sagitta_bias")


if __name__ == "__main__":
    main()
