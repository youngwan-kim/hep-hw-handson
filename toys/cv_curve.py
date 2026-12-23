"""A CV measurement as an LCR meter sees it: stray capacitance, noise, and the two-line fit for full depletion.

A small test diode is measured through cables that add a stray capacitance in parallel.
Run with: cv_curve.py [diode area in mm2] [stray capacitance in pF]
"""
import sys
import numpy as np
from style import *
from depletion import EPS, vfd, width

D, RHO = 300., 4.                     # um, kOhm cm, as in depletion.py


def diode_c(v, area_mm2):
    """Capacitance [pF] of the depleted layer, with a small built-in voltage so that C stays finite at 0 V."""
    w = width(v + 0.6, D, RHO)*1e-4                      # cm
    return EPS*area_mm2*1e-2/w*1e12


def kink(v, inv_c2, vmax):
    """Full depletion from two straight lines: the rise below and the plateau above."""
    best = None
    for vk in v[(v > 0.2*vmax) & (v < 0.9*vmax)]:
        lo, hi = v <= vk, v >= vk
        if lo.sum() < 4 or hi.sum() < 4:
            continue
        a = np.polyfit(v[lo], inv_c2[lo], 1)
        b = np.polyfit(v[hi], inv_c2[hi], 1)
        r = np.sum((np.polyval(a, v[lo]) - inv_c2[lo])**2) + np.sum((np.polyval(b, v[hi]) - inv_c2[hi])**2)
        if best is None or r < best[0]:
            best = (r, (b[1] - a[1])/(a[0] - b[0]), a, b)
    return best[1:]


def main(area=25., stray=3.0):
    rng = np.random.default_rng(19)
    v = np.arange(0, 201, 5.0)
    true = diode_c(v, area)
    meas = true + stray
    meas = meas*(1 + 0.002*rng.standard_normal(v.size))          # 0.2% reading noise
    corr = meas - stray*(1 + 0.02*rng.standard_normal())         # open correction, known to 2%
    Vfd = vfd(D, RHO)
    print(f"{area:.0f} mm2 diode, {D:.0f} um: full depletion {Vfd:.0f} V, C at full depletion {true[-1]:.2f} pF, stray {stray} pF")
    res = {}
    for name, c in (("without open correction", meas), ("with open correction", corr)):
        vk, a, b = kink(v, 1/c**2, v.max())
        res[name] = (c, vk, a, b)
        print(f"  {name:24s}: kink at {vk:5.1f} V, plateau {c[-1]:.2f} pF -> thickness {EPS*area*1e-2/(c[-1]*1e-12)*1e4:.0f} um")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    ax.plot(v, meas, "o", ms=3.5, color=RED, label="as measured")
    ax.plot(v, corr, "s", ms=3.5, color=BLUE, label="open corrected")
    ax.plot(v, true, color=INK, lw=0.9, label="diode alone")
    ax.set(xlabel="bias voltage [V]", ylabel="capacitance [pF]", xlim=(0, 200), ylim=(0, 60))
    ax.legend(loc="upper right")
    ax = axs[1]
    for (name, (c, vk, a, b)), col, mk in zip(res.items(), (RED, BLUE), ("o", "s")):
        y = 1/c**2*1e3
        ax.plot(v, y, mk, ms=3.5, color=col)
        xx = np.linspace(0, 200, 50)
        ax.plot(xx[xx <= vk + 8], np.polyval(a, xx[xx <= vk + 8])*1e3, color=col, lw=0.9)
        ax.plot(xx[xx >= vk - 20], np.polyval(b, xx[xx >= vk - 20])*1e3, color=col, lw=0.9)
        ax.text(vk + 8, np.polyval(b, vk)*1e3 - 1.3, f"kink at {vk:.0f} V", color=col, fontsize=9)
    ax.axvline(Vfd, color=MUTED, ls=":", lw=0.9)
    ax.text(Vfd - 3, 1.5, f"true {Vfd:.0f} V", color=MUTED, ha="right", fontsize=8.5)
    ax.set(xlabel="bias voltage [V]", ylabel=r"$1/C^2$ [$\mathrm{10^{-3}\,pF^{-2}}$]", xlim=(0, 200), ylim=(0, 15))
    save(fig, "cv_curve")


if __name__ == "__main__":
    main(*(float(x) for x in sys.argv[1:3]))
