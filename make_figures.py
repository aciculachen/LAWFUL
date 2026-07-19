"""Entry point: reproduce all figures and the tau-table from the precomputed
artifacts in data/. Writes outputs into figures/.
"""
from __future__ import annotations

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"


def main():
    for name in [
        "make_tau_table.py",
        "plot_radial_main.py",
        "plot_tangential_pure_main.py",
    ]:
        path = SCRIPTS / name
        print(f"\n=== running {path.name} ===")
        runpy.run_path(str(path), run_name="__main__")
    print("\nAll outputs written to figures/")


if __name__ == "__main__":
    main()
