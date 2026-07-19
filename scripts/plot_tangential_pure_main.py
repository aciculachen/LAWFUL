"""Figure 3 (tangential_pure): alpha in [-2, 2], unpatched f, C-dagger
(9-component), complement V\\C-dagger, and physics reference g, on the pure
tangential mode (sparse 9-alpha for phys).

Source:
    data/e11_tangential.json
    data/phys_pure_modes_test_9alpha.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 9,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "lines.linewidth": 1.2,
    "lines.markersize": 1.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.7",
    "legend.borderpad": 0.3,
    "legend.handletextpad": 0.4,
    "legend.handlelength": 1.6,
    "legend.columnspacing": 0.8,
})

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = json.loads((DATA / "e11_tangential.json").read_text())["results"]
PHYS = json.loads((DATA / "phys_pure_modes_test_9alpha.json").read_text())["results"]

ALPHAS_DENSE = [round(x, 2) for x in np.arange(-2.0, 2.05, 0.1)]
ALPHAS_PHYS  = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]

COLOR_F     = "#922b21"
COLOR_CDAG  = "#e74c3c"
COLOR_COMPL = "#3a7d6a"
COLOR_PHYS  = "#444444"


def get_curve(R, key, alphas):
    out = []
    for a in alphas:
        v = R[key].get(str(a))
        if v is None:
            v = R[key].get(f"{a:.1f}", np.nan)
        out.append(v)
    return np.array(out, dtype=float)


def main():
    fig, ax = plt.subplots(figsize=(2.25, 1.9))

    A_dense = np.array(ALPHAS_DENSE)
    A_phys = np.array(ALPHAS_PHYS)

    phys = get_curve(PHYS, "phys (tangential_pure)", ALPHAS_PHYS)
    ax.plot(A_phys, phys, ":", color=COLOR_PHYS, linewidth=1.2,
            alpha=0.85, label=r"$g$")

    f_t = get_curve(MODEL, "unpatched (tangential_pure)", ALPHAS_DENSE)
    ax.plot(A_dense, f_t, "-", color=COLOR_F, label=r"$f$")

    cdag_t = get_curve(MODEL, "C* (tangential_pure)", ALPHAS_DENSE)
    ax.plot(A_dense, cdag_t, "-", color=COLOR_CDAG, label=r"$C^\dagger$")

    compl_t = get_curve(MODEL, "complement (tangential_pure)", ALPHAS_DENSE)
    ax.plot(A_dense, compl_t, "--", color=COLOR_COMPL,
            label=r"$V \backslash C^\dagger$")

    ax.axhline(0, color="black", linewidth=0.4, alpha=0.4)
    ax.axvline(0, color="black", linewidth=0.4, alpha=0.4)

    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-0.2, 1.05)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_minor_locator(MultipleLocator(0.25))
    ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\hat{m}(\alpha)$")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.55), handlelength=1.4)
    ax.grid(alpha=0.15, which="both", linewidth=0.4)

    fig.tight_layout(pad=0.3)
    out_pdf = OUT_DIR / "tangential_pure_main.pdf"
    out_png = OUT_DIR / "tangential_pure_main.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_pdf}, {out_png}")


if __name__ == "__main__":
    main()
