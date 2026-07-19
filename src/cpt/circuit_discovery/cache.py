"""Disk-backed activation cache for circuit discovery.

Layout:
    cache_dir/
      {family}/
        manifest.json
        centroids.npz          # centroid_base[N], centroid_alpha_<slug>[N], ...
        window_{i:04d}.pt      # dict with x_base, cache_base, x_alpha_<slug>, cache_alpha_<slug>
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from cpt.hooks import ActivationCache, capture_all_activations


_CACHE_FIELDS = (
    "spatial_per_head",
    "spatial_ffn_delta",
    "temporal_per_head",
    "temporal_mlp_delta",
)


def alpha_slug(alpha: float) -> str:
    """Format alpha as filesystem-safe slug: 0.1 -> 'p010', -1.0 -> 'm100'."""
    sign = "p" if alpha >= 0 else "m"
    val = int(round(abs(alpha) * 100))
    return f"{sign}{val:03d}"


def strip_cache(cache: ActivationCache) -> dict[str, torch.Tensor]:
    """Extract the 4 patch-relevant fields and store as float16.

    fp16 halves disk + RAM cost. Patching code in src/cpt/hooks.py replaces
    fp32 activations with these tensors; the upcast back to fp32 is done by
    `to_activation_cache` at load time so PyTorch never has to mix dtypes.
    The fp16 quantization noise (~3 sig figs in mantissa) is negligible
    for activations of order O(1).
    """
    out = {}
    for field in _CACHE_FIELDS:
        val = getattr(cache, field)
        if val is None:
            raise RuntimeError(f"Cache field {field} is None - capture failed?")
        # .clone() forces fresh storage so torch.save doesn't serialize a
        # potentially-larger shared storage backing this tensor.
        out[field] = val.detach().clone().contiguous().to(torch.float16)
    return out


def to_activation_cache(stripped: dict[str, torch.Tensor]) -> ActivationCache:
    """Wrap stripped dict as ActivationCache. Caller must have upcast to fp32
    already (load_window does this once per window read)."""
    return ActivationCache(**stripped)


def build_cache_for_family(
    model: torch.nn.Module,
    base_windows_np: np.ndarray,
    alpha_windows_dict_np: dict[float, np.ndarray],
    alpha_set: list[float],
    family: str,
    device: torch.device,
    sxx_scaler,
    freq_axis: np.ndarray,
    centroid_fn,
    out_dir: Path,
    source_filename: str,
    ckpt_path: str,
    max_windows: int | None = None,
) -> dict:
    """Build cache for a single family. Returns manifest dict."""
    n_total = base_windows_np.shape[0]
    n_windows = min(n_total, max_windows) if max_windows else n_total

    family_dir = out_dir / family
    family_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "family": family,
        "n_windows": int(n_windows),
        "alpha_set": [float(a) for a in alpha_set],
        "alpha_slugs": [alpha_slug(a) for a in alpha_set],
        "source_filename": source_filename,
        "ckpt_path": str(ckpt_path),
    }

    centroids: dict[str, np.ndarray] = {
        "centroid_base": np.zeros(n_windows, dtype=np.float32)
    }
    for alpha in alpha_set:
        centroids[f"centroid_alpha_{alpha_slug(alpha)}"] = np.zeros(n_windows, dtype=np.float32)

    for i in tqdm(range(n_windows), desc=f"Cache build [{family}]"):
        x_base = torch.from_numpy(base_windows_np[i]).float().unsqueeze(0)

        cache_base = capture_all_activations(model, x_base, device)
        with torch.inference_mode():
            y_base = model(x_base.to(device)).cpu().numpy()
        c_base = float(centroid_fn(y_base, sxx_scaler, freq_axis)[0])
        centroids["centroid_base"][i] = c_base

        # .clone() ensures these small input tensors don't share storage
        # with the big concatenated-windows numpy array (which would make
        # torch.save serialize the entire array per tensor).
        window_data: dict = {
            "x_base": x_base.squeeze(0).cpu().clone().contiguous(),
            "cache_base": strip_cache(cache_base),
        }

        for alpha in alpha_set:
            slug = alpha_slug(alpha)
            x_alpha = torch.from_numpy(alpha_windows_dict_np[alpha][i]).float().unsqueeze(0)
            cache_alpha = capture_all_activations(model, x_alpha, device)
            with torch.inference_mode():
                y_alpha = model(x_alpha.to(device)).cpu().numpy()
            c_alpha = float(centroid_fn(y_alpha, sxx_scaler, freq_axis)[0])
            centroids[f"centroid_alpha_{slug}"][i] = c_alpha

            window_data[f"x_alpha_{slug}"] = x_alpha.squeeze(0).cpu().clone().contiguous()
            window_data[f"cache_alpha_{slug}"] = strip_cache(cache_alpha)

        torch.save(window_data, family_dir / f"window_{i:04d}.pt")

    np.savez(family_dir / "centroids.npz", **centroids)
    with open(family_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def load_manifest(cache_dir: Path, family: str) -> dict:
    with open(cache_dir / family / "manifest.json") as f:
        return json.load(f)


def load_centroids(cache_dir: Path, family: str) -> dict[str, np.ndarray]:
    data = np.load(cache_dir / family / "centroids.npz")
    return {key: data[key] for key in data.files}


def load_window(cache_dir: Path, family: str, i: int) -> dict:
    """Load full window dict (inputs + base cache + all alpha caches).

    Cache fields stay fp16 (as stored on disk); patching downstream lets
    PyTorch auto-cast at the fp32-buffer assignment in hooks.py. Keeping
    fp16 in RAM means a 568 GB cache for full RandomWalk (2416 windows)
    fits in available host memory; upcasting at load time would balloon
    that to 1.1 TB and exceed total RAM.
    """
    path = cache_dir / family / f"window_{i:04d}.pt"
    return torch.load(path, map_location="cpu", weights_only=True)


def load_all_base_caches(
    cache_dir: Path, family: str, n_windows: int
) -> list[ActivationCache]:
    """Pre-load all base caches into RAM. ~17 MB per window."""
    out: list[ActivationCache] = []
    for i in tqdm(range(n_windows), desc=f"Pre-load base caches [{family}]"):
        wd = load_window(cache_dir, family, i)
        out.append(to_activation_cache(wd["cache_base"]))
    return out


def load_all_base_inputs(
    cache_dir: Path, family: str, n_windows: int
) -> torch.Tensor:
    """Pre-load all x_base tensors stacked. [N, L, M, 3]."""
    xs = []
    for i in range(n_windows):
        wd = load_window(cache_dir, family, i)
        xs.append(wd["x_base"])
    return torch.stack(xs, dim=0)
