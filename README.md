# Particle Detectors in Practice

An introduction to detectors and hardware for HEP analysts.

- `make` builds the plots and `main.pdf` (needs TeX Live and Python 3).
- `make figures` rebuilds only plots whose script changed.
- `make clean` removes everything generated.

Run a toy on its own from `toys/`, for example `../.venv/bin/python landau.py 150` for a 150 µm sensor.

Text is in `chapters/` and `appendices/`, diagrams in `figures/tikz/`, plotting and simulation code in `toys/`.
Tabulated inputs in `toys/data/` come from NIST XCOM and the PDG muon tables.
