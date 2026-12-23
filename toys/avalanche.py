"""Gas amplification: one electron gives a very uncertain charge, many electrons give a good average.

Each avalanche grows by random doubling: in every small step an electron ionises with
probability alpha dx. This gives an exponential distribution of the final size.
"""
import numpy as np
from style import *


def avalanche(n, gain, rng, steps=400):
    """Final size of n avalanches started by one electron each."""
    p = np.exp(np.log(gain)/steps) - 1
    size = np.ones(n, dtype=np.int64)
    for _ in range(steps):
        size += rng.binomial(size, p)
    return size


def main(gain=2000., n0=100):
    rng = np.random.default_rng(6)
    one = avalanche(200_000, gain, rng)/gain
    many = rng.choice(one, (40_000, n0)).sum(1)/n0
    print(f"one electron: mean {one.mean():.3f}, relative rms {one.std():.3f}")
    print(f"{n0} electrons: relative rms {many.std():.3f}; below 10% of the mean: one electron {np.mean(one < 0.1):.3f}")
    fig, ax = plt.subplots(figsize=SINGLE)
    bins = np.linspace(0, 4, 81)
    for y, c, l, ls in ((one, ORANGE, "1 primary electron", "--"), (many, BLUE, f"{n0} primary electrons", "-")):
        h, _ = np.histogram(y, bins, density=True)
        ax.stairs(h, bins, color=c, lw=1.4, ls=ls, label=l)
    ax.set(xlabel="charge / average charge", ylabel="probability density", xlim=(0, 4), ylim=(0, None))
    ax.legend(loc="upper right")
    save(fig, "avalanche")


if __name__ == "__main__":
    main()
