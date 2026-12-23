"""Electromagnetic cascade in lead, followed in depth only.

Electrons lose Ec per X0 to ionisation and radiate photons with the high-energy
bremsstrahlung spectrum. Photons travel with the measured attenuation length (NIST
XCOM) and then convert, Compton scatter or are absorbed. Angles are ignored, so
everything moves straight ahead.
"""
import sys
import numpy as np
from scipy.stats import gamma
from style import *
from materials import *

DT, TMAX = 0.05, 40.0        # step and depth in X0
KCUT, ECUT = 0.3, 1.0        # MeV: photons / electrons below this stop on the spot
EC, X0 = MAT["Pb"]["Ec"], MAT["Pb"]["X0"]

_E, _, _inc, _pe, _pn, _pel, _, _tot = np.loadtxt(DATA/"xcom_lead.txt").T
_keep = np.append(np.diff(_E) > 0, True)
_lE = np.log(_E[_keep])
_mu, _pair, _compt = (a[_keep]*X0 for a in (_tot, _pn + _pel, _inc))     # per X0


def brems_y(ymin, rng):
    """Photon energy fraction from (4/3 - 4y/3 + y^2)/y above ymin, by rejection."""
    y = np.zeros(ymin.size)
    todo = np.arange(ymin.size)
    while todo.size:
        s = ymin[todo]**rng.random(todo.size)
        ok = rng.random(todo.size) < 1 - s + 0.75*s*s
        y[todo[ok]] = s[ok]
        todo = todo[~ok]
    return y


def shower(E0, rng, photon=False):
    """Energy deposited in each depth step [MeV]."""
    e = np.empty(0) if photon else np.array([float(E0)])
    g = np.array([float(E0)]) if photon else np.empty(0)
    dep = np.zeros(int(TMAX/DT))
    for i in range(dep.size):
        # photons
        lg = np.log(np.maximum(g, 1e-3))
        mu = np.interp(lg, _lE, _mu)
        hit = rng.random(g.size) < 1 - np.exp(-mu*DT)
        k, lk, mk = g[hit], lg[hit], mu[hit]
        g = g[~hit]
        u = rng.random(k.size)*mk
        pp = np.interp(lk, _lE, _pair)
        cc = np.interp(lk, _lE, _compt)
        isp, isc = u < pp, (u >= pp) & (u < pp + cc)
        f = rng.random(isp.sum())                       # energy sharing, taken as flat
        pairE = np.maximum(k[isp] - 2*ME, 0)
        dep[i] += 2*ME*isp.sum()
        kc = k[isc]
        Tc = kc*rng.random(kc.size)*(2*kc/ME)/(1 + 2*kc/ME)   # Compton electron, flat spectrum
        new_e = np.concatenate([pairE*f, pairE*(1 - f), Tc, k[~isp & ~isc]])
        g = np.concatenate([g, kc - Tc])
        # electrons: ionisation, then bremsstrahlung
        loss = np.minimum(e, EC*DT)
        dep[i] += loss.sum()
        e = e - loss
        ymin = np.clip(KCUT/np.maximum(e, 1e-9), 1e-9, 1)
        rate = 4/3*np.log(1/ymin) - 4/3*(1 - ymin) + 0.5*(1 - ymin**2)
        idx = np.flatnonzero(rng.random(e.size) < rate*DT)
        y = brems_y(ymin[idx], rng)
        g = np.concatenate([g, y*e[idx]])
        e[idx] *= 1 - y
        e = np.concatenate([e, new_e])
        dep[i] += e[e < ECUT].sum() + g[g < KCUT].sum()
        e, g = e[e >= ECUT], g[g >= KCUT]
        if not e.size and not g.size:
            break
    return dep


def pdg_profile(t, E0, Ec=EC, photon=False, b=0.5):
    tmax = np.log(E0/Ec) + (0.5 if photon else -0.5)
    return gamma.pdf(t, b*tmax + 1, scale=1/b), tmax


def main(E0=10e3, n=200):
    rng = np.random.default_rng(3)
    P = np.array([shower(E0, rng) for _ in range(n)])/E0/DT
    w = 10                                              # rebin to 0.5 X0
    P = P.reshape(n, -1, w).mean(axis=2)
    t = (np.arange(P.shape[1]) + 0.5)*w*DT
    ref, tmax = pdg_profile(t, E0)
    m = P.mean(axis=0)
    i = m.argmax()
    q = np.polyfit(t[i-2:i+3], m[i-2:i+3], 2)
    print(f"{E0/1e3:g} GeV electron in lead: {m.sum()*w*DT:.4f} of E0 deposited within {TMAX:g} X0")
    print(f"  shower maximum: toy {-q[1]/2/q[0]:.2f} X0, parametrisation {tmax:.2f} X0")
    print(f"  mean depth: toy {(m*t).sum()/m.sum():.2f} X0, parametrisation {(ref*t).sum()/ref.sum():.2f} X0")
    back = P[:, t > 20].sum(axis=1)*w*DT
    print(f"  energy beyond 20 X0: toy {back.mean():.4f} +- {back.std():.4f} (spread), "
          f"parametrisation {ref[t > 20].sum()*w*DT:.4f}")
    fig, ax = plt.subplots(figsize=SINGLE)
    for j in range(12):
        ax.plot(t, P[j], color=BLUE, alpha=0.3, lw=0.7, label="single toy showers" if j == 0 else None)
    ax.plot(t, m, color=BLUE, lw=2.0, label="toy average")
    ax.plot(t, ref, color=ORANGE, ls="--", label="parametrisation")
    ax.set(xlim=(0, 25), ylim=(0, None), xlabel=r"depth $t = x/X_\mathrm{0}$", ylabel=r"$(\mathrm{1}/E_\mathrm{0})\,dE/dt$")
    ax.legend()
    save(fig, "em_shower")


if __name__ == "__main__":
    main(float(sys.argv[1])*1e3 if len(sys.argv) > 1 else 10e3)
