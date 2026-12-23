"""Crystals lose transparency during runs and recover between them. A laser corrects this; here is the effect on a Z peak."""
import numpy as np
from style import *


def transparency(days, dose=0.012, tau=8., run=10., gap=4., floor=0.002):
    """Response of one crystal. While running, damage builds up; a part heals with time constant tau [days]."""
    d, heal, perm, out = days[1] - days[0], 0., 0., []
    for t in days:
        on = (t % (run + gap)) < run
        heal += (dose*on - heal/tau)*d; perm += floor*on*d/10
        out.append(1 - heal - perm)
    return np.array(out)


def main():
    rng = np.random.default_rng(12)
    t = np.linspace(0, 70, 1401); R = transparency(t); run = (t % 14) < 10
    n = 60000
    i = rng.choice(np.flatnonzero(run), n); m = rng.standard_cauchy(n)*1.25 + 91.19
    s = lambda: 1 + 0.013*rng.standard_normal(n)
    raw = m*np.sqrt(s()*s())*R[i]; cor = raw/(R[i]*(1 + 0.002*rng.standard_normal(n)))
    for lab, x in (("raw", raw), ("corrected", cor)):
        w = abs(x - np.median(x)) < 8; q = np.percentile(x[w], [16, 50, 84]); print(f"{lab}: median {q[1]:.2f}, half-width {(q[2]-q[0])/2:.2f}")
    print("lowest response %.3f" % R.min())
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    axs[0].plot(t, R, color=BLUE)
    for k in range(5): axs[0].axvspan(14*k + 10, 14*k + 14, color="0.9", lw=0)
    axs[0].text(12, 1.004, "beam off", ha="center", fontsize=8.5, color=MUTED)
    axs[0].set(xlabel="time [days]", ylabel="relative response", xlim=(0, 70), ylim=(0.9, 1.01))
    b = np.linspace(74, 104, 61)
    axs[1].hist(raw, b, histtype="step", color=RED, ls="--", label="raw", lw=1.4); axs[1].hist(cor, b, histtype="step", color=BLUE, label="corrected", lw=1.4)
    axs[1].set(xlabel=r"$m_{ee}$ [GeV]", ylabel="events", xlim=(74, 104)); axs[1].legend(loc="upper left")
    save(fig, "laser_correction")


if __name__ == "__main__":
    main()
