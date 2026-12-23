"""Constants from the PDG 'Atomic and Nuclear Properties of Materials' (2024).

ZA: Z/A, rho: g/cm3, I: eV, X0 and lam (nuclear interaction length): g/cm2,
Ec: electron critical energy in MeV (Rossi definition), RM: Moliere radius in cm,
sh: Sternheimer density-effect parameters (a, k, x0, x1, Cbar, delta0).
"""
ME = 0.51099895      # electron mass, MeV
MMU = 105.6583755    # muon mass, MeV
MPI = 139.57039      # charged-pion mass, MeV
MP = 938.27209       # proton mass, MeV
K = 0.307075         # MeV cm2 / mol

MAT = {
    "Be":    dict(ZA=4/9.0121831, rho=1.848, I=63.7, X0=65.19, lam=77.8, Ec=113.70, RM=6.579),
    "C":     dict(ZA=6/12.0107, rho=2.210, I=78.0, X0=42.70, lam=85.8, Ec=81.74, RM=5.012),
    "Si":    dict(ZA=14/28.0855, rho=2.329, I=173.0, X0=21.82, lam=108.4, Ec=40.19, RM=4.944,
                  sh=(0.1492, 3.2546, 0.2015, 2.8716, 4.4355, 0.14)),
    "LAr":   dict(ZA=18/39.948, rho=1.396, I=188.0, X0=19.55, lam=119.7, Ec=32.84, RM=9.043,
                  sh=(0.1956, 3.0000, 0.2000, 3.0000, 5.2146, 0.0)),
    "Ar":    dict(ZA=18/39.948, rho=1.662e-3, I=188.0, X0=19.55, lam=119.7, Ec=38.03, RM=6559.,
                  sh=(0.1971, 2.9618, 1.7635, 4.4855, 11.9480, 0.0)),
    "Fe":    dict(ZA=26/55.845, rho=7.874, I=286.0, X0=13.84, lam=132.1, Ec=21.68, RM=1.719,
                  sh=(0.1468, 2.9632, -0.0012, 3.1531, 4.2911, 0.12)),
    "Cu":    dict(ZA=29/63.546, rho=8.960, I=322.0, X0=12.86, lam=137.3, Ec=19.42, RM=1.568,
                  sh=(0.1434, 2.9044, -0.0254, 3.2792, 4.4190, 0.08)),
    "LXe":   dict(ZA=54/131.293, rho=2.953, I=482.0, X0=8.48, lam=172.1, Ec=11.66, RM=5.224),
    "W":     dict(ZA=74/183.84, rho=19.30, I=727.0, X0=6.76, lam=191.9, Ec=7.97, RM=0.9327),
    "Pb":    dict(ZA=82/207.2, rho=11.35, I=823.0, X0=6.37, lam=199.6, Ec=7.43, RM=1.602,
                  sh=(0.0936, 3.1608, 0.3776, 3.8073, 6.2018, 0.14)),
    "PbWO4": dict(ZA=0.41315, rho=8.300, I=600.7, X0=7.39, lam=168.3, Ec=9.64, RM=1.959),
    "H2O":   dict(ZA=0.55509, rho=1.000, I=79.7, X0=36.08, lam=83.3, Ec=78.33, RM=9.768),
    "PS":    dict(ZA=0.53768, rho=1.060, I=68.7, X0=43.79, lam=81.7, Ec=93.11, RM=9.409),
}
