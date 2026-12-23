"""Equivalent noise charge against shaping time (PDG 2024, Eq. 35.37) for a CR-RC shaper."""
import numpy as np
from style import *


def enc(tau, I, C, gm, W, L):
    """tau [ns], I [nA], C [fF], gm [mS], W and L [um]; returns shot, 1/f and thermal parts in electrons."""
    c2 = (C/100.)**2
    return np.sqrt(11*I*tau), np.sqrt(740/(W*L)*c2)*np.ones_like(tau*1.), np.sqrt(4000/gm*c2/tau)


CASES = {"pixel": (1., 200., 0.5, 20., 0.5), "strip": (1000., 20e3, 5., 2000., 0.4), "new strip": (1., 20e3, 5., 2000., 0.4)}


def main():
    for k, v in CASES.items():
        for t in (25., 50.):
            e = enc(t, *v); print(k, t, "ns:", [round(float(x)) for x in e], "total", round(float(np.sqrt(sum(x**2 for x in e)))))
        tau = np.logspace(0, 5, 4000); tot = np.sqrt(sum(x**2 for x in enc(tau, *v)))
        print("   best shaping time %.0f ns, noise %.0f" % (tau[tot.argmin()], tot.min()))
    t = np.logspace(0, 4, 300)
    fig, axs = plt.subplots(1, 2, figsize=WIDE, sharey=True)
    ax = axs[0]
    s, f, th = enc(t, *CASES["strip"])
    ax.plot(t, np.sqrt(s**2 + f**2 + th**2), color=INK, label="total")
    ax.plot(t, s, color=RED, ls="-.", label="shot"); ax.plot(t, th, color=BLUE, ls="--", label="thermal"); ax.plot(t, f, color=ORANGE, ls=":", label="1/f", lw=2)
    ax.set(xscale="log", yscale="log", xlim=(1, 1e4), ylim=(10, 3e5), xlabel="shaping time [ns]", ylabel="noise [electrons]", title="irradiated strip")
    ax.legend(loc="upper center", ncol=2, fontsize=8.5)
    ax = axs[1]
    for k, c, ls, lab in (("strip", INK, "-", "strip, irradiated"), ("new strip", BLUE, "--", "strip, new"), ("pixel", ORANGE, "-.", "pixel")):
        ax.plot(t, np.sqrt(sum(x**2 for x in enc(t, *CASES[k]))), color=c, ls=ls, label=lab)
    ax.axvline(25, color=MUTED, lw=0.8); ax.text(29, 18, "25 ns", fontsize=8.5, color=MUTED)
    ax.set(xscale="log", xlim=(1, 1e4), xlabel="shaping time [ns]", title="comparison")
    ax.legend(loc="upper right", fontsize=8.5)
    save(fig, "noise_shaping")


if __name__ == "__main__":
    main()
