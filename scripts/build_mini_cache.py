"""Build a small activation cache for the τ=0.3 sanity check.

Reads:
    data/ckpt/best-88-0.4425.ckpt
    data/processed/{eval_raw_full_sequences,scalers,meta}.pkl
    configs/config.yaml          (STFT params)

Writes:
    cache/mag/window_{i:04d}.pt
    cache/mag/centroids.npz
    cache/mag/manifest.json

This is a slim wrapper around scripts/cpt/circuit_discovery/build_cache.py
from the upstream repository, with hardcoded defaults appropriate for the
sanity-check subset (RandomWalk only, mag family only). It does NOT
depend on pytorch_lightning — the checkpoint is loaded directly via
torch.load and the model class is instantiated from
src/models_ablation.py.

Usage:
    python scripts/build_mini_cache.py
        [--max-windows 50]    # default 50
        [--cache-dir cache]   # default <repo>/cache
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import constants  # noqa: E402
from cpt.circuit_discovery.cache import build_cache_for_family  # noqa: E402
from cpt.circuit_discovery.metrics import compute_centroid_power  # noqa: E402
from cpt.decisions import load_freq_axis  # noqa: E402
from data_loader import load_meta, load_scalers  # noqa: E402
from models_ablation import BaselineMeanPoolAgg  # noqa: E402
from utils import make_sequences  # noqa: E402

MAG_ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
RADAR_CENTROID = constants.RADAR_POS_M.mean(axis=0)
_EPS = 1e-8


def load_backbone_lite(ckpt_path: Path):
    """Load BaselineMeanPoolAgg directly from a pytorch-lightning checkpoint
    without instantiating the LightningModule (so pytorch_lightning is not a
    runtime dependency)."""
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
    return backbone, model_params, device


def scale_radial_velocity(positions: np.ndarray, alpha: float,
                          radar_centroid: np.ndarray) -> np.ndarray:
    """Scale the radial component of frame-to-frame displacement by alpha.
    Positions: [T, N, 3]. Returns [T, N, 3]."""
    positions = np.asarray(positions, dtype=np.float32)
    scaled = np.empty_like(positions)
    scaled[0] = positions[0]
    centroid = radar_centroid.reshape(1, 3)
    for t in range(1, positions.shape[0]):
        radial_vec = positions[t - 1] - centroid
        norms = np.linalg.norm(radial_vec, axis=1, keepdims=True) + _EPS
        radial_unit = radial_vec / norms
        delta_orig = positions[t] - positions[t - 1]
        dot = np.sum(delta_orig * radial_unit, axis=1, keepdims=True)
        radial_component = dot * radial_unit
        tangential_component = delta_orig - radial_component
        new_delta = alpha * radial_component + tangential_component
        scaled[t] = scaled[t - 1] + new_delta
    return scaled


def window_and_normalize(mocap_full, mocap_scaler, nperseg, noverlap):
    windowed = make_sequences({"seq": mocap_full}, nperseg, noverlap)["seq"]
    N_win, L, M, D = windowed.shape
    flat = windowed.reshape(N_win * L, M * D)
    normalized = mocap_scaler.transform(flat).reshape(N_win, L, M, D)
    return normalized.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-windows", type=int, default=50)
    p.add_argument("--cache-dir", type=str, default=None,
                   help="Default: <repo>/cache")
    args = p.parse_args()

    cache_dir = Path(args.cache_dir) if args.cache_dir else (ROOT / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    data_path = ROOT / "data" / "processed"
    ckpt_path = ROOT / "data" / "ckpt" / "best-88-0.4425.ckpt"
    config_path = ROOT / "configs" / "config.yaml"

    print(f"Repo root: {ROOT}")
    print(f"Cache dir: {cache_dir}")
    print(f"max-windows: {args.max_windows}")

    print("\nLoading model from checkpoint...")
    backbone, _, device = load_backbone_lite(ckpt_path)
    print(f"  device: {device}")

    print("\nLoading scalers / meta...")
    scalers = load_scalers(data_path)
    sxx_scaler = scalers["radar_sxx"]
    mocap_scaler = scalers["mocap"]
    meta = load_meta(data_path)
    freq_axis = load_freq_axis(meta)
    yaml_cfg = yaml.safe_load(config_path.read_text())
    nperseg = yaml_cfg["stft"]["nperseg"]
    noverlap = yaml_cfg["stft"]["noverlap"]
    print(f"  STFT: nperseg={nperseg}, noverlap={noverlap}")

    print("\nLoading raw RandomWalk subset...")
    raw_path = data_path / "eval_raw_full_sequences.pkl"
    with open(raw_path, "rb") as f:
        raw = pickle.load(f)
    if "RandomWalk" not in raw["mocap"]:
        raise SystemExit("RandomWalk not found in subset pickle")
    mocap_raw = raw["mocap"]["RandomWalk"].astype(np.float32)
    print(f"  RandomWalk frames: {mocap_raw.shape[0]}")

    print("\nWindowing & normalizing baseline + α-scaled sequences...")
    base_windows = window_and_normalize(mocap_raw, mocap_scaler, nperseg, noverlap)
    alpha_windows = {}
    for a in MAG_ALPHAS:
        if abs(a - 1.0) < 1e-6:
            alpha_windows[a] = base_windows
            continue
        scaled = scale_radial_velocity(mocap_raw, a, RADAR_CENTROID)
        alpha_windows[a] = window_and_normalize(scaled, mocap_scaler, nperseg, noverlap)
    n_total = base_windows.shape[0]
    if args.max_windows is not None and args.max_windows < n_total:
        # Spread the subset uniformly across the full sequence so the window
        # set is representative of all gait phases (the first contiguous
        # block of the sequence typically catches a low-velocity region).
        idx = np.linspace(0, n_total - 1, args.max_windows).astype(int)
        idx = np.unique(idx)
        base_windows = base_windows[idx]
        for a in MAG_ALPHAS:
            alpha_windows[a] = alpha_windows[a][idx]
        print(f"  Total base windows: {n_total} -> taking {len(idx)} stride-uniform windows")
    else:
        print(f"  Total base windows: {n_total}, using all")

    print("\nBuilding mag cache (this is the heavy part)...")
    manifest = build_cache_for_family(
        model=backbone,
        base_windows_np=base_windows,
        alpha_windows_dict_np=alpha_windows,
        alpha_set=MAG_ALPHAS,
        family="mag",
        device=device,
        sxx_scaler=sxx_scaler,
        freq_axis=freq_axis,
        centroid_fn=compute_centroid_power,
        out_dir=cache_dir,
        source_filename="RandomWalk",
        ckpt_path=str(ckpt_path),
        max_windows=args.max_windows,
    )
    manifest["sources"] = [{"name": "RandomWalk",
                            "n_windows": int(base_windows.shape[0]),
                            "n_frames": int(mocap_raw.shape[0])}]
    manifest["split"] = "eval"
    manifest["model_type"] = "baseline_mean_pool_agg"
    import json as _json
    with open(cache_dir / "mag" / "manifest.json", "w") as fout:
        _json.dump(manifest, fout, indent=2)
    print(f"\nCache written to {cache_dir / 'mag'}")
    print("Manifest:", manifest)


if __name__ == "__main__":
    main()
