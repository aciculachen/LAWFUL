"""Slim cpt package for the dcs_repro sanity-check pipeline.

The original cpt/__init__.py eagerly imports several modules that are not
shipped with this lightweight repository. This trimmed version exposes
only the symbols actually used by build_mini_cache.py and
sanity_recompute_tau03.py.
"""
from cpt.decisions import compute_doppler_centroid, load_freq_axis  # noqa: F401
from cpt.hooks import (  # noqa: F401
    ActivationCache, capture_all_activations, patching_context,
)

__all__ = [
    "compute_doppler_centroid",
    "load_freq_axis",
    "ActivationCache",
    "capture_all_activations",
    "patching_context",
]
