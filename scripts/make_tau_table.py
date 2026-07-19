"""Reproduce the paper's tau-physical-consistency-circuit table from the
circuit_discovery search artifacts.

Source data (under ../data/):
    circuit_discovery_results.json
        Output of scripts/cpt/circuit_discovery/run_search.py. Holds
        M_0[mag], single-component Delta_suf, and per-(family,tau) entries
        for kinds: primary, negative_control, source_randomized,
        component_randomized.
    circuit_discovery_complement.json
        Output of compute_complement.py. For each tau primary C(tau), reports
        Delta_complement = M_0 - patched_M(V\\C, "suf") with the REAL
        (matched) source cache. This is Delta_nec for the real circuit.
    circuit_discovery_source_randomized.json
        Output of compute_paper_source_randomized.py (10 seeds). For each
        tau primary C(tau): Delta_rand_suf and Delta_rand_nec mean +- std,
        with random-source cache cache_alpha[j, alpha], j != i.

Reproduction parameters (matching the paper run, all defaults of
run_search.py + compute_paper_source_randomized.py):
    family             = mag (only)
    tau-grid           = {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}
    random-source-seeds = 0..9 (10 seeds, gives +- std)
    n_prune_trials     = 8
    prune_seed         = 0
    n_random_subset_trials = 100
    random_subset_seed = 0
    ckpt_path          = baseline_mean_pool_agg_20260202-210609/best-88-0.4425.ckpt

The script emits the table into ../figures/ as both LaTeX and Markdown,
exactly matching the paper layout (taus collapsed when the primary
circuit is identical across them).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TAU_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def label_component(tag: str) -> tuple[str, str]:
    """('mlp_t' -> ('T', 'MLP')), ('h_t_3' -> ('T', 'h3')), etc."""
    if tag == "mlp_t":
        return ("T", "MLP")
    if tag == "mlp_s":
        return ("S", "MLP")
    if tag.startswith("h_t_"):
        return ("T", f"h{tag.split('_')[-1]}")
    if tag.startswith("h_s_"):
        return ("S", f"h{tag.split('_')[-1]}")
    raise ValueError(f"unknown component tag: {tag}")


def _component_key(label: str) -> tuple[int, int]:
    """Sort key inside a side: MLP first (0), then heads by index."""
    if label == "MLP":
        return (0, -1)
    return (1, int(label[1:]))


def format_circuit(C: list[str], *, latex: bool = False) -> str:
    """Render a list of component tags as 'T:{MLP, h6, h7}, S:{MLP, h4}'.

    If latex=True, braces are escaped (\\{ \\}) for LaTeX output.
    """
    by_side: dict[str, list[str]] = {"T": [], "S": []}
    for tag in C:
        side, lab = label_component(tag)
        by_side[side].append(lab)
    open_b, close_b = (r"\{", r"\}") if latex else ("{", "}")
    parts = []
    for side in ("T", "S"):
        if not by_side[side]:
            continue
        labs = sorted(by_side[side], key=_component_key)
        parts.append(f"{side}:{open_b}{', '.join(labs)}{close_b}")
    return ", ".join(parts)


def collapse_rows(per_tau_rows: list[dict]) -> list[dict]:
    """Merge consecutive taus that share the same primary circuit."""
    out: list[dict] = []
    for row in per_tau_rows:
        if out and out[-1]["circuit_tags"] == row["circuit_tags"]:
            out[-1]["tau_set"].append(row["tau"])
        else:
            r = dict(row)
            r["tau_set"] = [row["tau"]]
            out.append(r)
    return out


def fmt_tau_range(taus: list[float]) -> str:
    if len(taus) == 1:
        return f"{taus[0]:.1f}"
    return f"{taus[0]:.1f}--{taus[-1]:.1f}"


def emit_latex(rows: list[dict], M0: float) -> str:
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Reported \(\tau\)-physical consistency circuits "
        f"($M_0 = {M0:.3f}$). Component notation: T / S denote temporal / "
        r"spatial transformer branches; h\(k\) the \(k\)-th attention head; "
        r"MLP the feed-forward block. Source-randomized controls "
        r"\(\Delta^{\mathrm{rand}}_{\mathrm{suf}}\) and "
        r"\(\Delta^{\mathrm{rand}}_{\mathrm{nec}}\) patch the same components "
        r"as \(C\) but draw source activations from a random evaluation "
        r"window.}"
    )
    lines.append(r"\label{tab:circuits}")
    lines.append(r"\begin{tabular}{@{}c c l c c c c@{}}")
    lines.append(r"\toprule")
    lines.append(
        r"$|C|$ & $\tau$ & circuit $C$ & "
        r"$\Delta_{\mathrm{suf}}$ & $\Delta_{\mathrm{nec}}$ & "
        r"$\Delta^{\mathrm{rand}}_{\mathrm{suf}}$ & "
        r"$\Delta^{\mathrm{rand}}_{\mathrm{nec}}$ \\"
    )
    lines.append(r"\midrule")
    for i, r in enumerate(rows):
        if i:
            lines.append(r"\addlinespace[6pt]")
        circ = format_circuit(r["circuit_tags"], latex=True)
        # Wrap long circuits with \makecell[l]{...}, splitting between T and S
        # parts. The boundary is the literal substring '}, S:' (closing T's
        # \} followed by ', S:').
        split_marker = r"\}, S:"
        if len(circ) > 35 and split_marker in circ:
            idx = circ.index(split_marker) + len(r"\}")
            t_part, s_part = circ[:idx], circ[idx + 2:]  # drop ", "
            circ_disp = r"\makecell[l]{" + t_part + r",\\ " + s_part + r"}"
        else:
            circ_disp = circ
        lines.append(
            f"{r['size']} & {fmt_tau_range(r['tau_set'])} & {circ_disp} & "
            f"{r['Delta_suf']:.2f} & {r['Delta_nec']:.2f} & "
            f"${r['Delta_rand_suf_mean']:.2f} \\pm "
            f"{r['Delta_rand_suf_std']:.2f}$ & "
            f"${r['Delta_rand_nec_mean']:.2f} \\pm "
            f"{r['Delta_rand_nec_std']:.2f}$ \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    return "\n".join(lines) + "\n"


def emit_markdown(rows: list[dict], M0: float) -> str:
    out = [f"### tau-physical-consistency circuits (mag, M_0 = {M0:.4f})\n"]
    out.append("| |C| | tau | circuit C | Δ_suf | Δ_nec | Δ^rand_suf | Δ^rand_nec |")
    out.append("|---|---|---|---|---|---|---|")
    for r in rows:
        out.append(
            f"| {r['size']} | {fmt_tau_range(r['tau_set'])} | "
            f"`{format_circuit(r['circuit_tags'])}` | "
            f"{r['Delta_suf']:.2f} | {r['Delta_nec']:.2f} | "
            f"{r['Delta_rand_suf_mean']:.2f} ± {r['Delta_rand_suf_std']:.2f} | "
            f"{r['Delta_rand_nec_mean']:.2f} ± {r['Delta_rand_nec_std']:.2f} |"
        )
    return "\n".join(out) + "\n"


def main():
    primary = json.loads((DATA / "circuit_discovery_results.json").read_text())
    complement = json.loads((DATA / "circuit_discovery_complement.json").read_text())
    src_rand = json.loads((DATA / "circuit_discovery_source_randomized.json").read_text())

    M0_mag = primary["M_0"]["mag"]

    # Index complement entries by tau
    comp_by_tau = {e["tau"]: e for e in complement["complements"]
                   if e["family"] == "mag"}
    src_by_tau = {e["tau"]: e for e in src_rand["entries"]
                  if e["family"] == "mag"}

    rows = []
    for entry in primary["circuits"]:
        if entry.get("family") != "mag" or entry["kind"] != "primary":
            continue
        tau = entry["tau"]
        if tau not in TAU_GRID:
            continue
        cmp_e = comp_by_tau[tau]
        sr_e = src_by_tau[tau]
        rows.append({
            "tau": tau,
            "circuit_tags": list(entry["C"]),
            "size": entry["size"],
            "Delta_suf": entry["Delta_suf"],
            "Delta_nec": cmp_e["Delta_complement"],
            "Delta_rand_suf_mean": sr_e["Delta_rand_suf_mean"],
            "Delta_rand_suf_std": sr_e["Delta_rand_suf_std"],
            "Delta_rand_nec_mean": sr_e["Delta_rand_nec_mean"],
            "Delta_rand_nec_std": sr_e["Delta_rand_nec_std"],
        })
    rows.sort(key=lambda r: r["tau"])
    collapsed = collapse_rows(rows)

    md = emit_markdown(collapsed, M0_mag)
    tex = emit_latex(collapsed, M0_mag)

    (OUT_DIR / "tau_table.md").write_text(md)
    (OUT_DIR / "tau_table.tex").write_text(tex)

    print(md)
    print()
    print(f"M_0 (mag) = {M0_mag:.4f}")
    print(f"Saved: {OUT_DIR / 'tau_table.md'}")
    print(f"Saved: {OUT_DIR / 'tau_table.tex'}")


if __name__ == "__main__":
    main()
