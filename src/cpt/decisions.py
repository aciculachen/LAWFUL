"""Decision functions for CPT: centroid computation, D_sign, D_amp."""

from __future__ import annotations

import numpy as np


def compute_doppler_centroid(
    sxx_normalized: np.ndarray,
    sxx_scaler,
    freq_axis: np.ndarray,
    eps: float = 1e-8,
    mode: str = "power",
) -> np.ndarray:
    """Compute weighted Doppler centroid from model output.

    Args:
        sxx_normalized: [N, F] model output in normalized scale.
        sxx_scaler: Fitted StandardScaler for radar_sxx (inverse -> dB).
        freq_axis: [F] frequency axis in Hz, already fftshifted.
        eps: Numerical stability epsilon.
        mode: 'power' (dB -> 10^(dB/10) linear power weights) or
              'db' (dB weights, shifted so min=0 per sample).

    Returns:
        centroids: [N] centroid frequencies in Hz.
    """
    # Inverse transform to dB scale
    sxx_db = sxx_scaler.inverse_transform(sxx_normalized)

    if mode == "power":
        # Convert dB to linear power
        weights = np.power(10.0, sxx_db / 10.0)
    elif mode == "db":
        # Use dB values directly; shift per-sample so min=0
        weights = sxx_db - sxx_db.min(axis=-1, keepdims=True)
    else:
        raise ValueError(f"Unknown centroid mode: {mode}")

    # Apply fftshift (freq_axis is already fftshifted)
    weights_shifted = np.fft.fftshift(weights, axes=-1)

    # Weighted centroid
    total = np.sum(weights_shifted, axis=-1, keepdims=True)
    centroids = np.sum(freq_axis * weights_shifted, axis=-1) / (
        total.squeeze(-1) + eps
    )

    return centroids


def load_freq_axis(meta: dict) -> np.ndarray:
    """Load and fftshift the frequency axis from metadata.

    Args:
        meta: Dictionary loaded from meta.pkl.

    Returns:
        freq_axis: [F] fftshifted frequency axis in Hz.
    """
    radar_f = meta.get("radar_f", None)
    if isinstance(radar_f, dict):
        freq_axis = np.fft.fftshift(next(iter(radar_f.values())))
    elif radar_f is not None:
        freq_axis = np.fft.fftshift(radar_f)
    else:
        freq_axis = np.fft.fftshift(np.fft.fftfreq(256, d=1 / 256))
    return freq_axis


# ---------------------------------------------------------------------------
# D_sign
# ---------------------------------------------------------------------------


def compute_d_sign(
    centroids: np.ndarray,
    eps: float = 3.0,
    eps_mode: str = "absolute",
    quantile_val: float = 0.10,
) -> np.ndarray:
    """Compute D_sign decision for each sample.

    Args:
        centroids: [N] centroid frequencies in Hz.
        eps: Absolute threshold in Hz (used when eps_mode='absolute').
        eps_mode: 'absolute' or 'quantile'.
        quantile_val: Quantile of |c| to use as eps when eps_mode='quantile'.

    Returns:
        signs: [N] array of {-1, 0, +1} where 0 = undecidable (|c| <= eps).
    """
    abs_c = np.abs(centroids)

    if eps_mode == "quantile":
        eps = float(np.quantile(abs_c, quantile_val))

    signs = np.sign(centroids).astype(int)
    signs[abs_c <= eps] = 0
    return signs


# ---------------------------------------------------------------------------
# D_amp
# ---------------------------------------------------------------------------


def compute_d_amp_bins(
    centroids: np.ndarray,
    train_centroids: np.ndarray,
    quantiles: tuple[float, ...] = (0.33, 0.67),
    margin_frac: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute D_amp bin assignment for each sample.

    Bins are defined by quantiles of |centroid| on the training set.
    Samples within margin of bin boundaries are marked as skip (bin=-1).

    Args:
        centroids: [N] centroid frequencies in Hz.
        train_centroids: [M] centroids from training set for boundary definition.
        quantiles: Quantile values for bin boundaries.
        margin_frac: Fraction of bin width; samples within this margin of
            boundaries are skipped.

    Returns:
        bins: [N] integer bin labels {0, ..., n_bins-1} or -1 (margin skip).
        boundaries: [len(quantiles)] boundary values in Hz.
    """
    abs_c = np.abs(centroids)
    abs_c_train = np.abs(train_centroids)

    # Compute boundaries from training set
    boundaries = np.quantile(abs_c_train, list(quantiles))

    # Assign bins via digitize (returns 0..len(boundaries))
    bins = np.digitize(abs_c, boundaries).astype(int)

    # Compute bin widths for margin
    edges = np.concatenate([[0.0], boundaries, [np.max(abs_c_train) * 1.5]])
    for i, boundary in enumerate(boundaries):
        # bin_width = distance between adjacent edges around this boundary
        bin_width = edges[i + 2] - edges[i]
        margin = margin_frac * bin_width
        near_boundary = np.abs(abs_c - boundary) < margin
        bins[near_boundary] = -1

    return bins, boundaries


# ---------------------------------------------------------------------------
# Flip detection
# ---------------------------------------------------------------------------


def check_flip_sign(
    base_centroid: float,
    patched_centroid: float,
    eps: float = 3.0,
) -> bool:
    """Check if D_sign flipped after patching.

    Flip requires: sign changed AND both base and patched satisfy |c| > eps.

    Args:
        base_centroid: Centroid of base example.
        patched_centroid: Centroid after activation patching.
        eps: Absolute threshold in Hz.

    Returns:
        True if sign flipped and both are decidable.
    """
    if abs(base_centroid) <= eps or abs(patched_centroid) <= eps:
        return False
    return np.sign(base_centroid) != np.sign(patched_centroid)


def check_flip_amp(
    base_centroid: float,
    patched_centroid: float,
    boundaries: np.ndarray,
    margin_frac: float = 0.10,
) -> bool:
    """Check if D_amp bin flipped after patching.

    Flip requires: bin changed >= 1 level AND neither is in margin zone.

    Args:
        base_centroid: Centroid of base example.
        patched_centroid: Centroid after activation patching.
        boundaries: [K] bin boundary values.
        margin_frac: Fraction of bin width for margin exclusion.

    Returns:
        True if bin changed and both are outside margin.
    """
    abs_base = abs(base_centroid)
    abs_patched = abs(patched_centroid)

    base_bin = int(np.digitize(abs_base, boundaries))
    patched_bin = int(np.digitize(abs_patched, boundaries))

    if base_bin == patched_bin:
        return False

    # Check margin exclusion
    edges = np.concatenate([[0.0], boundaries, [max(abs_base, abs_patched) * 2.0]])
    for i, boundary in enumerate(boundaries):
        bin_width = edges[i + 2] - edges[i]
        margin = margin_frac * bin_width
        if abs(abs_base - boundary) < margin or abs(abs_patched - boundary) < margin:
            return False

    return True
