"""Pointing precision of a beam telescope at the device under test, and the residuals one measures.

Straight tracks, 2 x n planes around the device, scattering in each plane and in the device.
Run with: beam_telescope.py beam_GeV spacing_mm
"""
import sys
import numpy as np
from style import *


def theta0(x, p):
    """PDG formula for multiple scattering in x radiation lengths, p in GeV (electrons or pions, beta = 1)."""
    return 13.6e-3/p*np.sqrt(x)*(1 + 0.038*np.log(x))


def pointing(p, spacing=20., gap=20., sigma=3.24e-3, x_plane=7.5e-4, x_dut=1e-3, n=3):
    """Error in mm of the track at the device. Each arm extrapolates; scattering acts between planes."""
    z = gap + spacing*np.arange(n)                      # distance of the planes of one arm from the device
    th = theta0(x_plane, p)
    cov = np.diag(np.full(n, sigma**2)).astype(float)
    for k in range(n):                                  # scatter in plane k moves all planes further away
        lever = np.clip(z - z[k], 0, None)
        cov += th**2*np.outer(lever, lever)
    a = np.vstack([np.ones(n), z]).T                    # position and slope at the device
    w = np.linalg.inv(cov)
    arm = np.linalg.inv(a.T @ w @ a)                    # errors of one arm alone
    # both arms share position and slope, except for the scatter in the device
    flip = np.diag([1., -1.])
    other = flip @ arm @ flip + np.diag([0., theta0(x_dut, p)**2])
    return np.sqrt(np.linalg.inv(np.linalg.inv(arm) + np.linalg.inv(other))[0, 0])


def main(beam=5., spacing=20.):
    p = np.logspace(0, 2.1, 100)
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    for s, c, ls in ((20, BLUE, "-"), (150, RED, "-.")):
        ax.plot(p, [1e3*pointing(q, s, s) for q in p], color=c, ls=ls, label=f"planes {s} mm apart")
    ax.set(xscale="log", yscale="log", xlabel="beam momentum [GeV]", ylabel="track error at the device [µm]", xlim=(1, 120), ylim=(1, 100))
    ax.legend(loc="upper right", borderaxespad=0.2)
    ax = axs[1]
    rng = np.random.default_rng(8)
    pitch, n = 50., 200000
    x = rng.uniform(0, pitch, n)                          # true position inside one strip
    for s, e, c, ls in ((20, 5., BLUE, "-"), (150, 1.5, RED, "-.")):
        tel = 1e3*pointing(e, s, s)
        res = pitch/2 - x + tel*rng.standard_normal(n)
        ax.hist(res, np.arange(-100, 101, 2), histtype="step", color=c, ls=ls, density=True, label=f"track error {tel:.0f} µm")
        print(f"strip of {pitch:.0f} um: telescope {tel:.1f} um, residual rms {res.std():.1f} um, sqrt(sum) {np.hypot(pitch/np.sqrt(12), tel):.1f}")
    ax.set(xlabel="residual [µm]", ylabel="fraction per µm", xlim=(-100, 100), ylim=(0, 0.033))
    ax.legend(loc="upper left", borderaxespad=0.3)
    save(fig, "beam_telescope")
    for q in (1, 2, 5, 6, 100):
        print(f"{q:4d} GeV: {1e3*pointing(q):.2f} um at 20 mm, {1e3*pointing(q, 150, 150):.2f} um at 150 mm")
    print(f"your telescope: {1e3*pointing(beam, spacing, spacing):.2f} um")


if __name__ == "__main__":
    main(*(float(a) for a in sys.argv[1:3]))
