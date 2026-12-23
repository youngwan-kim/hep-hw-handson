"""Why unequal response to the two parts of a hadronic shower bends the energy scale and limits the resolution."""
import sys
import numpy as np
from style import *
K, E0 = 0.82, 1.0          # power law for the hadronic fraction: 1 - f_em = (E/E0)^(K-1)


def fem(E):
    return 1 - (E/E0)**(K - 1)


def response(E, he):
    """Mean pion signal per GeV relative to an electron."""
    return fem(E) + he*(1 - fem(E))


def shower(E, he, n, rng, spread=0.12):
    """Visible energy per event: f_em varies from shower to shower, plus 50%/sqrt(E) from sampling and nuclear effects."""
    f = np.clip(fem(E) + spread*rng.standard_normal(n), 0, 1)
    return E*(f + he*(1 - f))*(1 + 0.5/np.sqrt(E)*rng.standard_normal(n))


def main(he=0.5):
    rng = np.random.default_rng(9)
    E = np.logspace(0.7, 3, 100)
    for e in (10, 100, 1000):
        print(f"E {e}: f_em {fem(e):.2f}, pi/e {response(e, he):.2f}")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    for r, c, ls in ((1.0, INK, "-"), (0.7, BLUE, "--"), (he, RED, "-.")):
        lab = rf"$h/e = \mathrm{{{r}}}$"
        axs[0].plot(E, response(E, r), color=c, ls=ls, label=lab)
        e = np.logspace(0.7, 3, 14)
        s = [np.std(x := shower(v, r, 200000, rng))/np.mean(x) for v in e]
        axs[1].plot(e, 100*np.array(s), color=c, ls=ls)
        print(f"h/e {r}: resolution at 10, 1000 GeV:", [round(100*np.std(x := shower(v, r, 400000, rng))/np.mean(x), 1) for v in (10, 100, 1000)])
    axs[0].set(xscale="log", xlim=(5, 1000), ylim=(0.5, 1.22), xlabel="pion energy [GeV]", ylabel="signal relative to an electron")
    axs[0].legend(loc="upper left", ncol=2, fontsize=8.5, columnspacing=1.0)
    axs[1].set(xscale="log", yscale="log", xlim=(5, 1000), ylim=(1, 40), xlabel="pion energy [GeV]", ylabel="resolution [%]")
    save(fig, "hadron_response")


if __name__ == "__main__":
    main(*[float(x) for x in sys.argv[1:]])
