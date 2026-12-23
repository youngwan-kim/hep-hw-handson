"""Photon interaction probabilities in carbon and lead, from NIST XCOM tables."""
import numpy as np
from style import *

fig, axs = plt.subplots(1, 2, figsize=WIDE, sharey=True)
for ax, name, Z in ((axs[0], "carbon", 6), (axs[1], "lead", 82)):
    E, coh, inc, pe, pn, pel, tot, _ = np.loadtxt(DATA/f"xcom_{name}.txt").T
    pair = pn + pel
    ax.plot(E, tot, color=INK, lw=2.0, label="total")
    ax.plot(E, pe, color=BLUE, ls="-", lw=1.3, label="photoelectric")
    ax.plot(E, inc, color=ORANGE, ls="--", lw=1.3, label="Compton")
    ax.plot(E[pair > 0], pair[pair > 0], color=RED, ls="-.", lw=1.3, label="pair production")
    ax.set(xscale="log", yscale="log", xlim=(1e-3, 1e5), ylim=(1e-4, 1e4),
           xlabel="photon energy [MeV]", title=rf"{name} ($Z=\mathrm{{{Z}}}$)")
    ax.set_xticks([1e-3, 1e-1, 1e1, 1e3, 1e5])
    lo = E[(inc > pe)].min(); hi = E[(pair > inc)].min()
    print(f"{name}: Compton largest from {lo:.3g} to {hi:.3g} MeV; total at 1e4 MeV {tot[np.abs(E-1e4).argmin()]:.4g}")
axs[0].set_ylabel(r"mass attenuation coefficient [cm$^\mathrm{2}$/g]")
axs[0].legend(loc="upper right")
save(fig, "photon_xsec")
