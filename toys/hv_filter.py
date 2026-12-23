"""How much supply ripple passes one or two RC filter stages."""
import numpy as np
from style import *


def gain(f, R, C, stages=1):
    """Voltage transfer of identical RC low-pass stages, including loading of one by the next."""
    s = 2j*np.pi*np.asarray(f)*R*C
    return np.abs(1/(1 + s)) if stages == 1 else np.abs(1/(1 + 3*s + s*s))


def main(R=100e3, C=10e-9):
    f = np.logspace(0, 6, 400)
    print(f"RC = {R*C*1e3:g} ms, corner frequency {1/(2*np.pi*R*C):.0f} Hz")
    for x in (50, 20e3):
        print(f"  at {x:g} Hz: one stage 1/{1/gain(x, R, C):.1f}, two stages 1/{1/gain(x, R, C, 2):.0f}")
    fig, ax = plt.subplots(figsize=SINGLE)
    ax.plot(f, gain(f, R, C), color=BLUE, label="one RC stage")
    ax.plot(f, gain(f, R, C, 2), color=ORANGE, ls="--", label="two RC stages")
    for x, t in ((50, "mains"), (20e3, "converter")):
        ax.axvline(x, color=MUTED, lw=0.8)
        ax.text(x/1.2, 2e-6, t, color=MUTED, ha="right")
    ax.set(xscale="log", yscale="log", xlim=(1, 1e6), ylim=(1e-6, 30), xlabel="ripple frequency [Hz]",
           ylabel="output ripple / input ripple")
    ax.legend(loc="upper right")
    save(fig, "hv_filter")


if __name__ == "__main__":
    main()
