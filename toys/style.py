"""Shared look for every plot in the book, plus a helper to save figures."""
from pathlib import Path
import logging
import subprocess
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import mplhep as hep
from matplotlib import font_manager

BLUE, ORANGE, RED = "#5790fc", "#f89c20", "#e42536"     # first three CMS colours
INK, MUTED, GRID = "#000000", "#555555", "#e3e3e3"
SINGLE, WIDE = (4.4, 3.25), (5.8, 3.3)      # figure sizes in inches
OUT = Path(__file__).resolve().parent.parent / "figures" / "generated"
DATA = Path(__file__).resolve().parent / "data"


def _use_book_font():
    """Use the book's typeface when TeX Live is present; otherwise keep the default."""
    found = []
    for face in ("regular", "italic", "bold"):
        try:
            p = subprocess.run(["kpsewhich", f"texgyrepagella-{face}.otf"],
                               capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            p = ""
        if p:
            font_manager.fontManager.addfont(p)
            found.append(p)
    if len(found) == 3:
        plt.rcParams.update({"font.family": "TeX Gyre Pagella", "mathtext.fontset": "custom",
                             "mathtext.rm": "TeX Gyre Pagella",
                             "mathtext.it": "TeX Gyre Pagella:italic",
                             "mathtext.bf": "TeX Gyre Pagella:bold"})


logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
plt.style.use(hep.style.CMS)
_use_book_font()
# mplhep's CMS style is drawn for a 10 x 10 inch canvas; scale it to the book page.
# No experiment label is added: these are textbook plots, not CMS results.
plt.rcParams.update({
    "font.size": 10.5, "axes.labelsize": 10.5, "axes.titlesize": 10.5,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
    "axes.linewidth": 0.8, "lines.linewidth": 1.5,
    "xtick.major.size": 5, "ytick.major.size": 5, "xtick.minor.size": 2.5, "ytick.minor.size": 2.5,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
    "xtick.major.pad": 4, "ytick.major.pad": 4, "legend.handlelength": 1.9,
    "mathtext.default": "it",            # variables in italics, as in the text
    "axes.unicode_minus": True, "axes.axisbelow": True,
    "figure.constrained_layout.use": True, "pdf.fonttype": 42,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"wrote figures/generated/{name}.pdf")
