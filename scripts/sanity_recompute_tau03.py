"""Stage-2 sanity check: recompute the τ=0.3 entry of the paper table on a
small RandomWalk subset and compare against the precomputed values shipped in
data/circuit_discovery_*.json.

This is NOT a full reproduction. The paper's numbers were obtained on
2416 RandomWalk windows with 10 random-source seeds; this script defaults
to 50 windows and 5 seeds (≈48× and 2× reduction respectively). The recomputed
values therefore land near, but not identical to, the paper values, with
larger uncertainty. The goal is to verify that the upstream pipeline runs
end-to-end and returns physically sensible numbers.

For τ=0.3 the primary circuit is C = T:{MLP, h6, h7}. We recompute:
    M_0_mag           — clean-model DCS over the 50 windows × 9 alphas
    Δ_suf(C)          — M_0 − M_suf(C)               (single deterministic value)
    Δ^rand_suf(C)     — M_0 − M_suf(C, random_j_map) over 5 seeds (mean ± std)

Usage (run after build_mini_cache.py):
    python scripts/sanity_recompute_tau03.py
        [--cache-dir cache]    [--n-seeds 5]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cpt.circuit_discovery.cache import load_centroids, load_manifest  # noqa: E402
from cpt.circuit_discovery.metrics import compute_centroid_power  # noqa: E402
from cpt.circuit_discovery.patched_M import (  # noqa: E402
    CacheStore, _make_random_j_map, compute_M0, patched_M,
)
from cpt.decisions import load_freq_axis  # noqa: E402
from data_loader import load_meta, load_scalers  # noqa: E402

# Expected values (paper run, full 2416 windows × 10 seeds) — for comparison only
PAPER_VALUES = {
    "M_0_mag": 0.9878,
    "C_tau_03": ["mlp_t", "h_t_6", "h_t_7"],
    "Delta_suf": 0.4896,
    "Delta_rand_suf_mean": 1.8223,
    "Delta_rand_suf_std": 0.0360,  # over 10 seeds
}

C_TAU_03 = ["mlp_t", "h_t_6", "h_t_7"]


def load_backbone_lite(ckpt_path: Path):
    """See scripts/build_mini_cache.py for the same lite loader."""
    from models_ablation import BaselineMeanPoolAgg
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model_params = ckpt["hyper_parameters"]["model_params"]
    backbone = BaselineMeanPoolAgg(**model_params)
    state_dict = {k[len("model."):]: v
                  for k, v in ckpt["state_dict"].items()
                  if k.startswith("model.")}
    backbone.load_state_dict(state_dict)
    backbone = backbone.to(device).eval()
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone, device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", type=str, default=None,
                   help="Default: <repo>/cache")
    p.add_argument("--n-seeds", type=int, default=5)
    args = p.parse_args()

    cache_dir = Path(args.cache_dir) if args.cache_dir else (ROOT / "cache")
    if not (cache_dir / "mag" / "manifest.json").exists():
        raise SystemExit(
            f"No mag cache found at {cache_dir}/mag — "
            f"run scripts/build_mini_cache.py first."
        )

    data_path = ROOT / "data" / "processed"
    ckpt_path = ROOT / "data" / "ckpt" / "best-88-0.4425.ckpt"

    print("Loading model + DCS infrastructure...")
    backbone, device = load_backbone_lite(ckpt_path)
    scalers = load_scalers(data_path)
    sxx_scaler = scalers["radar_sxx"]
    meta = load_meta(data_path)
    freq_axis = load_freq_axis(meta)

    print(f"Loading mag cache from {cache_dir}/mag ...")
    manifest = load_manifest(cache_dir, "mag")
    centroids = load_centroids(cache_dir, "mag")
    n_windows = manifest["n_windows"]
    alpha_set = manifest["alpha_set"]
    print(f"  n_windows = {n_windows}, alpha_set = {alpha_set}")

    store = CacheStore(cache_dir, "mag", n_windows, preload=False)
    centroid_base_arr = centroids["centroid_base"]

    eval_kwargs = dict(
        store=store,
        alpha_set=alpha_set,
        centroid_base_arr=centroid_base_arr,
        model=backbone,
        device=device,
        sxx_scaler=sxx_scaler,
        freq_axis=freq_axis,
        centroid_fn=compute_centroid_power,
    )

    # ---- M_0 ----
    print("\nComputing M_0 ...")
    M0 = compute_M0("mag", store=store, alpha_set=alpha_set,
                    centroid_base_arr=centroid_base_arr,
                    centroids_dict=centroids)
    print(f"  M_0_mag = {M0:.4f}")

    # ---- Delta_suf(C) on real source ----
    print(f"\nComputing Δ_suf(C) for C = {C_TAU_03} ...")
    M_suf_real = patched_M(C_TAU_03, "mag", "suf", **eval_kwargs)
    delta_suf = M0 - M_suf_real
    print(f"  Δ_suf = {delta_suf:.4f}")

    # ---- Δ^rand_suf(C) over n_seeds ----
    print(f"\nComputing Δ^rand_suf(C) over {args.n_seeds} seeds ...")
    rand_deltas = []
    for seed in range(args.n_seeds):
        rng = np.random.default_rng(seed)
        rj = _make_random_j_map(n_windows, len(alpha_set), rng)
        m = patched_M(C_TAU_03, "mag", "suf", random_j_map=rj, **eval_kwargs)
        d = M0 - m
        rand_deltas.append(d)
        print(f"  seed={seed}: M_suf={m:+.4f}  Δ^rand_suf={d:.4f}")
    rand_arr = np.array(rand_deltas)
    rand_mean = float(rand_arr.mean())
    rand_std = float(rand_arr.std(ddof=1)) if len(rand_arr) > 1 else 0.0

    # ---- Compare ----
    print("\n" + "=" * 64)
    print("τ=0.3 sanity check — this run vs. paper")
    print("=" * 64)
    fmt = "  {:<25} {:>12}  {:>12}  {:>12}"
    print(fmt.format("quantity", "this run", "paper", "abs Δ"))
    print("  " + "-" * 64)
    rows = [
        ("M_0_mag",
         f"{M0:.4f}", f"{PAPER_VALUES['M_0_mag']:.4f}",
         f"{abs(M0 - PAPER_VALUES['M_0_mag']):.4f}"),
        ("Δ_suf(C)",
         f"{delta_suf:.4f}", f"{PAPER_VALUES['Delta_suf']:.4f}",
         f"{abs(delta_suf - PAPER_VALUES['Delta_suf']):.4f}"),
        (f"Δ^rand_suf mean (n={args.n_seeds})",
         f"{rand_mean:.4f}", f"{PAPER_VALUES['Delta_rand_suf_mean']:.4f}",
         f"{abs(rand_mean - PAPER_VALUES['Delta_rand_suf_mean']):.4f}"),
        (f"Δ^rand_suf std",
         f"{rand_std:.4f}", f"{PAPER_VALUES['Delta_rand_suf_std']:.4f} (n=10)",
         "—"),
    ]
    for r in rows:
        print(fmt.format(*r))

    # Tolerances are deliberately loose: the paper run used 2416 windows (we
    # use 50, a 48× reduction) and 10 random seeds (we use 5). Δ_suf in
    # particular is sensitive to the specific window subset. The thresholds
    # below were chosen by an N=50 stride-uniform reference run on the
    # canonical RandomWalk source and ck pt; they catch broken pipelines
    # (sign errors, wrong patch direction, broken hooks) but tolerate the
    # sampling variance that comes with the small subset.
    pass_M0 = abs(M0 - PAPER_VALUES["M_0_mag"]) < 0.05
    pass_dsuf = abs(delta_suf - PAPER_VALUES["Delta_suf"]) < 0.20
    pass_drand = abs(rand_mean - PAPER_VALUES["Delta_rand_suf_mean"]) < 0.30
    overall = pass_M0 and pass_dsuf and pass_drand

    print("\nVerdict (loose tolerances; see README §Stage 2):")
    print(f"  |M_0 − paper|         < 0.05  : {'PASS' if pass_M0 else 'FAIL'}")
    print(f"  |Δ_suf − paper|       < 0.20  : {'PASS' if pass_dsuf else 'FAIL'}")
    print(f"  |Δ^rand mean − paper| < 0.30  : {'PASS' if pass_drand else 'FAIL'}")
    print(f"  overall                       : {'PASS' if overall else 'FAIL'}")

    out = {
        "M_0_mag": M0,
        "Delta_suf": delta_suf,
        "Delta_rand_suf_mean": rand_mean,
        "Delta_rand_suf_std": rand_std,
        "Delta_rand_suf_per_seed": rand_deltas,
        "n_windows": n_windows,
        "n_seeds": args.n_seeds,
        "C": C_TAU_03,
        "paper_values": PAPER_VALUES,
        "verdict": {
            "M_0": pass_M0,
            "Delta_suf": pass_dsuf,
            "Delta_rand_suf_mean": pass_drand,
            "overall": overall,
        },
    }
    out_path = ROOT / "figures" / "sanity_tau03.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
