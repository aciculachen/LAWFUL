"""Figure 2 (radial): alpha in [-2, 2], unpatched f, C-dagger (9-component),
complement V\\C-dagger, and physics reference g, on the radial mode.

Source:
    data/e11_tangential.json   (subjects = unpatched, C*, complement)
    data/phys_neg2to2_radtan.json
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
PHYS = json.loads((DATA / "phys_neg2to2_radtan.json").read_text())["results"]

ALPHAS = [round(x, 2) for x in np.arange(-2.0, 2.05, 0.1)]

COLOR_F     = "#1f4e79"
COLOR_CDAG  = "#3498db"
COLOR_COMPL = "#d97a4a"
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
    A = np.array(ALPHAS)

    phys = get_curve(PHYS, "phys (radial)", ALPHAS)
    ax.plot(A, phys, ":", color=COLOR_PHYS, linewidth=1.2, alpha=0.8,
            label=r"$g$")

    f_rad = get_curve(MODEL, "unpatched (radial)", ALPHAS)
    ax.plot(A, f_rad, "-", color=COLOR_F, label=r"$f$")

    cdag_rad = get_curve(MODEL, "C* (radial)", ALPHAS)
    ax.plot(A, cdag_rad, "-", color=COLOR_CDAG, label=r"$C^\dagger$")

    compl_rad = get_curve(MODEL, "complement (radial)", ALPHAS)
    ax.plot(A, compl_rad, "--", color=COLOR_COMPL,
            label=r"$V \backslash C^\dagger$")

    ax.axhline(0, color="black", linewidth=0.4, alpha=0.4)
    ax.axvline(0, color="black", linewidth=0.4, alpha=0.4)

    ax.axvspan(-1.16, 1.16, color="#2ca02c", alpha=0.07, zorder=0)
    ax.axvline(-1.16, color="#2ca02c", linestyle="--", linewidth=0.7, alpha=0.7)
    ax.axvline( 1.16, color="#2ca02c", linestyle="--", linewidth=0.7, alpha=0.7)
    ax.text(0, 1.25, "radar-resolvable",
            color="#1a6b3a", fontsize=5.5,
            ha="center", va="center")

    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-1.7, 1.7)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-1.5, -0.75, 0, 0.75, 1.5])
    ax.xaxis.set_minor_locator(MultipleLocator(0.25))
    ax.yaxis.set_minor_locator(MultipleLocator(0.25))
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\hat{m}(\alpha)$")
    ax.legend(loc="lower right", handlelength=1.4)
    ax.grid(alpha=0.15, which="both", linewidth=0.4)

    fig.tight_layout(pad=0.3)
    out_pdf = OUT_DIR / "radial_main.pdf"
    out_png = OUT_DIR / "radial_main.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_pdf}, {out_png}")


if __name__ == "__main__":
    main()
