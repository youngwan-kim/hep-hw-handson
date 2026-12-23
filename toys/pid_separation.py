"""Pion-kaon separation against momentum for time of flight, energy loss in a gas, and two Cherenkov radiators."""
import numpy as np
from style import *
from materials import *

MPI, MKA = 139.57, 493.68


def beta(p, m):
    return p/np.hypot(p, m)


def tof(p, L=3.7, st=80.):
    """p in MeV, L in m, st in ps."""
    return L/0.299792458*1e3*(1/beta(p, MKA) - 1/beta(p, MPI))/st


def angle(p, m, n):
    c = 1/(n*beta(p, m))
    return np.where(c < 1, np.arccos(np.minimum(c, 1)), np.nan)


def rich(p, n, s):
    """Separation from the ring angle; needs the kaon above threshold. s = angle error per track [rad]."""
    return (angle(p, MPI, n) - angle(p, MKA, n))/s


def main():
    p = np.logspace(np.log10(300), 5, 600)
    for x in (1000, 2000, 2500, 3000):
        print(f"TOF at {x} MeV: {float(tof(x)):.1f} sigma, dt {float(tof(x))*80:.0f} ps")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    for m, c, ls, l in ((105.66, MUTED, ":", r"$\mu$"), (MPI, BLUE, "-", r"$\pi$"), (MKA, ORANGE, "--", "$K$"), (938.27, RED, "-.", "$p$")):
        ax.plot(p/1e3, 1e3*angle(p, m, 1.0014), color=c, ls=ls, label=l)
    ax.set(xscale="log", xlim=(1, 100), ylim=(0, 62), xlabel="momentum [GeV/$c$]", ylabel="Cherenkov angle [mrad]", title=r"gas, $n=\mathrm{1.0014}$")
    ax.legend(loc="lower right")
    ax = axs[1]
    curves = (("time of flight", tof(p), BLUE, "-"), (r"quartz ring", rich(p, 1.47, 2.5e-3), ORANGE, "--"),
              ("gas ring", rich(p, 1.0014, 0.5e-3), RED, "-."))
    for l, y, c, ls in curves:
        ax.plot(p/1e3, y, color=c, ls=ls, label=l)
        ok = p[np.nan_to_num(y) > 3]
        print(f"{l}: 3 sigma from {ok.min()/1e3:.2f} to {ok.max()/1e3:.1f} GeV")
    ax.axhline(3, color=MUTED, lw=0.8)
    ax.text(0.33, 3.25, r"$\mathrm{3}\sigma$", color=MUTED)
    ax.set(xscale="log", yscale="log", xlim=(0.3, 100), ylim=(1, 5000), xlabel="momentum [GeV/$c$]", ylabel=r"$\pi$-$K$ separation [$\sigma$]", title="ranges")
    ax.legend(loc="upper right")
    save(fig, "pid_separation")


if __name__ == "__main__":
    main()
