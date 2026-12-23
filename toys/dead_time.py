"""Dead time: simple counters, and how a small buffer in front of a slow readout absorbs random fluctuations."""
import numpy as np
from style import *


def buffered_loss(load, depth, n=200000, seed=1):
    """Random triggers, fixed readout time 1, at most `depth` events held (including the one being read). Returns lost fraction."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.exponential(1/load, n)); end = []; lost = 0; last = 0.
    from collections import deque
    q = deque()
    for x in t:
        while q and q[0] <= x: q.popleft()
        if len(q) >= depth: lost += 1; continue
        last = max(last, x) + 1; q.append(last)
    return lost/n


def main():
    for d in (1, 2, 4, 8):
        print(f"depth {d}: loss at load 0.5 {100*buffered_loss(.5, d):.2f}%, at 0.8 {100*buffered_loss(.8, d):.2f}%, expected depth 1: {100*.5/1.5:.1f}, {100*.8/1.8:.1f}")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    r = np.linspace(0, 5, 250)
    ax = axs[0]
    ax.plot(r, r, color=MUTED, lw=0.9, label="no dead time")
    ax.plot(r, r/(1 + r), color=BLUE, label="fixed dead time"); ax.plot(r, r*np.exp(-r), color=RED, ls="-.", label="extended by new hits")
    ax.set(xlabel=r"true rate $\times$ dead time", ylabel=r"recorded rate $\times$ dead time", xlim=(0, 5), ylim=(0, 1.4)); ax.legend(loc="upper right", fontsize=8.5)
    ax = axs[1]
    L = np.linspace(0.1, 1.2, 12)
    for d, c, ls in ((1, RED, "-."), (2, ORANGE, "--"), (4, BLUE, "-"), (8, INK, ":")):
        ax.plot(L, [100*max(buffered_loss(x, d, 60000), 1e-5) for x in L], color=c, ls=ls, label=f"{d} event" + "s"*(d > 1))
    ax.set(yscale="log", xlabel=r"trigger rate $\times$ readout time", ylabel="events lost [%]", xlim=(0.1, 1.2), ylim=(0.01, 100)); ax.legend(loc="lower right", title="buffer holds", fontsize=8.5, title_fontsize=8.5)
    save(fig, "dead_time")


if __name__ == "__main__":
    main()
