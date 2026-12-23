"""Current seen by the supply while ramping: charging current C dV/dt plus sensor leakage.

Usage: hv_ramp.py [ramp rate V/s] [capacitance nF]
"""
import sys
import numpy as np
from style import *
from iv_curve import sensor


def ramp(rate, cap_nF, target=500.0, step=100.0, hold=20.0, dt=0.05):
    """Stepwise ramp; returns time [s], voltage [V], current [nA]."""
    t, v, i, now, u = [], [], [], 0.0, 0.0
    while u < target - 1e-9:
        goal = min(u + step, target)
        while u < goal - 1e-9:
            u = min(u + rate*dt, goal); now += dt
            t.append(now); v.append(u); i.append(sensor(u) + cap_nF*rate)
        for _ in range(int(hold/dt)):
            now += dt
            t.append(now); v.append(u); i.append(sensor(u))
    return np.array(t), np.array(v), np.array(i)


def main(rate=10.0, cap=11.0):
    fig, axs = plt.subplots(2, 1, figsize=(4.4, 3.9), sharex=True)
    for r, c, ls in ((rate, BLUE, "-"), (5*rate, RED, "-.")):
        t, v, i = ramp(r, cap)
        axs[0].plot(t, v, color=c, ls=ls, label=f"{r:.0f} V/s")
        axs[1].plot(t, i, color=c, ls=ls)
        print(f"{r:.0f} V/s into {cap:g} nF: charging current {cap*r:.0f} nA, peak {i.max():.0f} nA")
    axs[1].axhline(400, color=INK, ls="--", lw=1)
    axs[1].text(148, 425, "current limit", ha="right", va="bottom")
    axs[0].set(ylabel="voltage [V]", ylim=(0, 580))
    axs[1].set(ylabel="current [nA]", xlabel="time [s]", ylim=(0, 720), xlim=(0, 150))
    axs[0].legend(loc="lower right")
    save(fig, "hv_ramp")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:]))
