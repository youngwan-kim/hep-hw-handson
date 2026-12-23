"""Signal currents in a silicon pad sensor, and how the weighting potential changes for small electrodes.

Left: electrons and holes drifting in the linear field of an over-depleted diode.
Right: weighting potential under the centre of a long strip of width w in a sensor of thickness d.
"""
import numpy as np
from style import *

Q = 1.602e-19
MU_E, MU_H = 1450., 500.          # cm^2/Vs, low field (PDG)
VSAT = 1.0e7                      # cm/s


def speed(E, mu):
    """Drift velocity [cm/s] with a simple saturation law; E in V/cm."""
    return mu*E/(1 + mu*E/VSAT)


def pad_currents(d=0.03, vfd=80., v=200., pairs=23000, n=600, dt=0.02e-9, tmax=25e-9):
    """Currents [A] from a track crossing a p-in-n pad of thickness d [cm]. x = 0 is the junction (holes go there)."""
    field = lambda x: (v - vfd)/d + 2*vfd/d*(1 - x/d)
    x0 = (np.arange(n) + 0.5)/n*d
    q = pairs*Q/n
    t = np.arange(0, tmax, dt)
    out = []
    for mu, sign in ((MU_E, +1), (MU_H, -1)):
        x, alive, cur = x0.copy(), np.ones(n, bool), []
        for _ in t:
            vel = np.where(alive, speed(field(x), mu), 0)
            cur.append(q*vel.sum()/d)                # Ramo: weighting field 1/d
            x = x + sign*vel*dt
            alive &= (x > 0) & (x < d)
        out.append(np.array(cur))
    return t, *out


def strip_potential(z, w, d):
    """Weighting potential a distance z below the centre of a strip of width w (other surfaces grounded)."""
    z = np.asarray(z, float)
    s = np.sin(np.pi*z/(2*d))
    c = np.cos(np.pi*z/(2*d))
    return 2/np.pi*np.arctan2(np.tanh(np.pi*w/(4*d))*c, s)


def main():
    t, ie, ih = pad_currents()
    dt = t[1] - t[0]
    tot = (ie + ih).sum()*dt/Q
    print(f"pad: collected {tot:.0f} electrons; electron share {ie.sum()/(ie+ih).sum():.2f}")
    print(f"  last electron {t[ie > 0][-1]*1e9:.1f} ns, last hole {t[ih > 0][-1]*1e9:.1f} ns, peak {1e6*(ie+ih).max():.2f} uA")
    fig, axs = plt.subplots(1, 2, figsize=WIDE)
    ax = axs[0]
    ax.plot(t*1e9, ie*1e6, color=BLUE, label="electrons")
    ax.plot(t*1e9, ih*1e6, color=ORANGE, ls="--", label="holes")
    ax.plot(t*1e9, (ie + ih)*1e6, color=INK, lw=1, label="sum")
    ax.set(xlabel="time [ns]", ylabel="induced current [µA]", xlim=(0, 16), ylim=(0, None))
    ax.legend(loc="upper right")
    z = np.linspace(0, 1, 400)
    ax = axs[1]
    for w, c, ls, l in ((None, INK, "-", "pad"), (0.5, BLUE, "-", "w/d = 0.5"), (0.1, RED, "-.", "w/d = 0.1")):
        y = 1 - z if w is None else strip_potential(z, w, 1.0)
        ax.plot(z, y, color=c, ls=ls, label=l if w is None else rf"$w/d = \mathrm{{{w}}}$")
        if w:
            print(f"strip w/d={w}: half of the signal within z/d = {z[np.argmin(abs(y-0.5))]:.2f}")
    ax.set(xlabel="distance from electrode / thickness", ylabel="weighting potential", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="upper right")
    save(fig, "induced_current")


if __name__ == "__main__":
    main()
