"""Muon momentum: inner tracker, standalone in iron, standalone in air, and the combination; plus hadrons that imitate muons."""
import numpy as np
from style import *
from track_fit import fit


def iron(p, L=1.2, B=1.8, layers=4, s=100e-6, arm=3.0):
    """Magnetised iron. Scattering gives a floor that does not depend on momentum."""
    x = L/0.01757
    floor = 0.0136*np.sqrt(x)*(1 + 0.038*np.log(x))/(0.3*B*L)
    return np.hypot(floor, s*np.sqrt(2)/(arm/3)*p/(0.3*B*L))


def air(p):
    """Design resolution of the ATLAS spectrometer: about 3% at 100 GeV and 10% at 1 TeV."""
    return np.hypot(0.0284, 0.0959*p/1000)


def decay(p, m, ctau, L=1.1):
    return 1 - np.exp(-L*m/(p*ctau))


def main():
    p = np.logspace(0.7, 3.3, 200)
    t = np.array([fit(x)[0] for x in p])
    comb = 1/np.sqrt(1/t**2 + 1/air(p)**2)
    print("iron floor %.1f%%" % (100*iron(10.)), "iron 1 TeV %.0f%%" % (100*iron(1000.)))
    for x in (100, 1000):
        a, b = fit(x)[0], air(x); print(x, "tracker %.1f air %.1f comb %.1f %%" % (100*a, 100*b, 100/np.sqrt(1/a**2 + 1/b**2)))
    for x in (5, 10, 50):
        print(x, "GeV decay: pi %.2f%% K %.2f%%" % (100*decay(x, .13957, 7.80), 100*decay(x, .49368, 3.711)))
    for n in (7, 10, 12):
        print(f"depth {n}: {np.exp(-n):.1e}")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    ax.plot(p, 100*iron(p), color=ORANGE, ls="-.", label="iron, alone")
    ax.plot(p, 100*air(p), color=RED, ls="--", label="air, alone")
    ax.plot(p, 100*t, color=BLUE, ls=":", label="inner tracker", lw=2)
    ax.plot(p, 100*comb, color=INK, label="tracker and air")
    ax.set(xscale="log", yscale="log", xlim=(5, 2000), ylim=(0.3, 900), xlabel=r"$p_\mathrm{T}$ [GeV]", ylabel=r"$\sigma(p_\mathrm{T})/p_\mathrm{T}$ [%]")
    ax.legend(loc="upper left", fontsize=8.5)
    ax = axs[1]
    ax.plot(p, 100*decay(p, .49368, 3.711), color=ORANGE, label="$K$ decays in 1.1 m")
    ax.plot(p, 100*decay(p, .13957, 7.80), color=BLUE, ls="--", label=r"$\pi$ decays in 1.1 m")
    ax.axhline(100*np.exp(-7), color=RED, ls=":", label=r"crosses $\mathrm{7}\,\lambda_I$")
    ax.set(xscale="log", yscale="log", xlim=(2, 200), ylim=(0.005, 100), xlabel="$p$ [GeV]", ylabel="probability [%]")
    q = np.logspace(0.3, 2.3, 50)
    ax.lines[0].set_data(q, 100*decay(q, .49368, 3.711)); ax.lines[1].set_data(q, 100*decay(q, .13957, 7.80))
    ax.legend(loc="upper right", fontsize=8.5)
    save(fig, "muon_momentum")


if __name__ == "__main__":
    main()
