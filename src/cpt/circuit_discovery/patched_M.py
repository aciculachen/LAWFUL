"""Single patched_M evaluator covering sufficiency, necessity, and random-source modes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from cpt.hooks import ActivationCache, patching_context
from cpt.circuit_discovery.cache import (
    alpha_slug,
    load_window,
    to_activation_cache,
)
from cpt.circuit_discovery.components import SPEC_TO_HOOK
from cpt.circuit_discovery.metrics import M_mag, M_sign


class CacheStore:
    """Per-family cache access. Pre-loads all windows into RAM if `preload=True`."""

    def __init__(
        self,
        cache_dir: Path,
        family: str,
        n_windows: int,
        preload: bool = False,
    ):
        self.cache_dir = cache_dir
        self.family = family
        self.n_windows = n_windows
        self.preload = preload
        self._windows: list[dict] | None = None
        if preload:
            self._windows = [
                load_window(cache_dir, family, i)
                for i in tqdm(range(n_windows), desc=f"Preload [{family}]")
            ]

    def get_window(self, i: int) -> dict:
        if self._windows is not None:
            return self._windows[i]
        return load_window(self.cache_dir, self.family, i)

    def get_base_cache(self, i: int) -> ActivationCache:
        return to_activation_cache(self.get_window(i)["cache_base"])


def _make_random_j_map(n_windows: int, n_alpha: int, rng: np.random.Generator) -> np.ndarray:
    """Build [N, A] int matrix with j != i for each (i, α) entry."""
    out = np.zeros((n_windows, n_alpha), dtype=np.int64)
    for i in range(n_windows):
        for a_idx in range(n_alpha):
            j = int(rng.integers(0, n_windows))
            while j == i:
                j = int(rng.integers(0, n_windows))
            out[i, a_idx] = j
    return out


def patched_M(
    component_set: list[str],
    family: str,
    mode: str,
    *,
    store: CacheStore,
    alpha_set: list[float],
    centroid_base_arr: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    sxx_scaler,
    freq_axis: np.ndarray,
    centroid_fn,
    random_j_map: np.ndarray | None = None,
    progress: bool = False,
) -> float:
    """Compute patched_M for one (component_set, family, mode).

    Args:
        component_set: list of spec names (e.g. ["h_s_0", "mlp_t"]). Empty means no patching.
        family: "mag" or "sign".
        mode: "suf" or "nec".
        store: CacheStore for this family.
        alpha_set: ordered list of alpha values (manifest["alpha_set"]).
        centroid_base_arr: [N] precomputed centroid_base values.
        model, device, sxx_scaler, freq_axis, centroid_fn: model + DCS infra.
        random_j_map: optional [N, A] int array. If provided (suf mode only),
            patch source = base cache of window random_j_map[i, a_idx]
            (used for procedure_random).
    """
    if mode not in ("suf", "nec"):
        raise ValueError(mode)
    if random_j_map is not None and mode != "suf":
        raise ValueError("random_j_map is only valid in suf mode")

    hook_names = [SPEC_TO_HOOK[c] for c in component_set]
    n_windows = store.n_windows

    centroid_patched_per_alpha: dict[float, np.ndarray] = {
        a: np.zeros(n_windows, dtype=np.float32) for a in alpha_set
    }

    iterator = range(n_windows)
    if progress:
        iterator = tqdm(iterator, desc=f"patched_M [{family}/{mode}|C|={len(component_set)}]", leave=False)

    for i in iterator:
        wd = store.get_window(i)
        x_base = wd["x_base"].unsqueeze(0)  # [1, L, M, 3]

        for a_idx, alpha in enumerate(alpha_set):
            slug = alpha_slug(alpha)
            x_alpha = wd[f"x_alpha_{slug}"].unsqueeze(0)
            cache_alpha = to_activation_cache(wd[f"cache_alpha_{slug}"])

            # Determine input + source cache
            if mode == "suf":
                if random_j_map is not None:
                    # Source-randomized (paper convention): patch source is the
                    # alpha-perturbed cache of a random window j != i (matched
                    # to the current alpha). Tests window-specificity:
                    # "does it matter that the perturbed activations come from
                    # the same window i, or does any window's alpha-perturbed
                    # activations work?"
                    j = int(random_j_map[i, a_idx])
                    wd_j = store.get_window(j)
                    src_cache = to_activation_cache(wd_j[f"cache_alpha_{slug}"])
                else:
                    src_cache = cache_alpha
                    # Free pass: at alpha=1.0 in mag, source==base, so output==base
                    if family == "mag" and abs(alpha - 1.0) < 1e-6:
                        centroid_patched_per_alpha[alpha][i] = centroid_base_arr[i]
                        continue
                x_input = x_base
            else:  # nec
                src_cache = store.get_base_cache(i)
                if family == "mag" and abs(alpha - 1.0) < 1e-6:
                    centroid_patched_per_alpha[alpha][i] = centroid_base_arr[i]
                    continue
                x_input = x_alpha

            # Run patched forward
            with patching_context(model, hook_names, src_cache):
                with torch.inference_mode():
                    y = model(x_input.to(device)).cpu().numpy()
            c = float(centroid_fn(y, sxx_scaler, freq_axis)[0])
            centroid_patched_per_alpha[alpha][i] = c

    # Aggregate per family
    if family == "mag":
        return M_mag(centroid_base_arr, centroid_patched_per_alpha, alpha_set)
    elif family == "sign":
        if len(alpha_set) != 1:
            raise ValueError(f"sign family expects single alpha, got {alpha_set}")
        return M_sign(centroid_base_arr, centroid_patched_per_alpha[alpha_set[0]])
    else:
        raise ValueError(family)


def compute_M0(
    family: str,
    *,
    store: CacheStore,
    alpha_set: list[float],
    centroid_base_arr: np.ndarray,
    centroids_dict: dict[str, np.ndarray],
) -> float:
    """M_0 = clean-model DCS using centroid_alpha_clean from cache.

    Re-uses already-cached centroid arrays; does not run the model.
    """
    centroid_other_per_alpha = {
        a: centroids_dict[f"centroid_alpha_{alpha_slug(a)}"] for a in alpha_set
    }
    if family == "mag":
        return M_mag(centroid_base_arr, centroid_other_per_alpha, alpha_set)
    elif family == "sign":
        return M_sign(centroid_base_arr, centroid_other_per_alpha[alpha_set[0]])
    else:
        raise ValueError(family)
