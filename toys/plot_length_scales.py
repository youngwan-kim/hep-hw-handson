"""Radiation length against nuclear interaction length for common detector materials."""
from style import *
from materials import MAT

names = [("Be", "beryllium"), ("C", "graphite"), ("PS", "polystyrene"), ("H2O", "water"), ("Si", "silicon"),
         ("LAr", "liquid argon"), ("LXe", "liquid xenon"), ("Fe", "iron"), ("Cu", "copper"),
         ("PbWO4", "lead tungstate"), ("Pb", "lead"), ("W", "tungsten")]
rows = sorted(((MAT[k]["lam"]/MAT[k]["X0"], MAT[k]["X0"]/MAT[k]["rho"], MAT[k]["lam"]/MAT[k]["rho"], n)
               for k, n in names))
fig, ax = plt.subplots(figsize=SINGLE)
for i, (r, x, l, n) in enumerate(rows):
    ax.plot([x, l], [i, i], color="#bdbdbd", lw=1.2, zorder=1)
    ax.plot(x, i, "o", ms=6, color=BLUE, label=r"radiation length $X_\mathrm{0}$" if i == 0 else None)
    ax.plot(l, i, "s", ms=5.5, color=ORANGE, label=r"interaction length $\lambda_I$" if i == 0 else None)
    ax.text(260, i, f"{r:.1f}", va="center", ha="right")
ax.text(260, len(rows) - 0.3, r"$\lambda_I/X_\mathrm{0}$", ha="right", va="bottom")
ax.set_yticks(range(len(rows)), [r[3] for r in rows])
ax.set(xscale="log", xlim=(0.25, 320), ylim=(-0.6, len(rows) + 0.9), xlabel="length [cm]")
ax.set_xticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
ax.xaxis.minorticks_off()
ax.tick_params(axis="y", which="both", left=False, right=False)
ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncols=2)
save(fig, "length_scales")
