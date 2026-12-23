"""Jet energy resolution: everything from the calorimeters, against tracks + photons + neutral hadrons (no confusion)."""
import numpy as np
from style import *
from calo_resolution import res, ECAL, HAD
from track_fit import fit


def jets(E, n, rng):
    """Split each jet into particles; each is a charged hadron (60%), photon (30%) or neutral hadron (10%) on average."""
    calo, flow = np.zeros(n), np.zeros(n)
    k = max(6, int(6*np.log(E/5)))                       # number of particles grows slowly
    x = rng.dirichlet(np.full(k, 0.6), n)*E
    kind = rng.choice(3, size=x.shape, p=(0.6, 0.3, 0.1))
    x = np.maximum(x, 0.05)
    had, em = res(x, *HAD), res(x, *ECAL)
    grid = np.logspace(-1, 3.5, 60); trk = np.interp(x, grid, [fit(max(g, 0.2))[0] for g in grid])
    g = rng.standard_normal(x.shape)
    calo = (x*(1 + np.where(kind == 1, em, had)*g)).sum(1)
    flow = (x*(1 + np.where(kind == 0, np.minimum(trk, had), np.where(kind == 1, em, had))*g)).sum(1)
    t = x.sum(1)
    return calo/t, flow/t


def main():
    rng = np.random.default_rng(10)
    E = np.logspace(np.log10(20), 3, 12)
    out = []
    for e in E:
        a, b = jets(e, 20000, rng); out.append((a.std(), b.std()))
    out = 100*np.array(out)
    for e in (30, 100, 1000):
        a, b = jets(e, 40000, rng); print(f"jet {e} GeV: calorimeters {100*a.std():.1f}%, particle flow {100*b.std():.1f}%")
    ideal = np.sqrt(0.3*0.15**2 + 0.1*0.55**2); print(f"PDG ideal case {100*ideal:.1f}%/sqrt(E)")
    fig, ax = plt.subplots(figsize=SINGLE)
    ax.plot(E, out[:, 0], color=ORANGE, ls="--", marker="s", ms=4, label="calorimeters only")
    ax.plot(E, out[:, 1], color=BLUE, marker="o", ms=4, label="ideal particle flow")
    ax.set(xscale="log", xlim=(18, 1100), ylim=(0, 42), xlabel="jet energy [GeV]", ylabel="jet energy resolution [%]")
    ax.legend(loc="upper right")
    save(fig, "particle_flow")


if __name__ == "__main__":
    main()
