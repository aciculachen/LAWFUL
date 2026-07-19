"""DCS metrics + centroid for circuit discovery.

Centroid uses power weighting (10^(dB/10) = |H(f)|^2). This is the standard
spectral / Doppler centroid (first moment of the power spectral density).
The single-GPU pipeline (run_dcs_sufficiency.py et al.) uses amplitude
weighting (10^(dB/20)); circuit_discovery diverges to power weighting for
physical correctness.

Formulas:
- M_mag: see compute_dcs_from_results in scripts/cpt/run_dcs_sufficiency.py
- M_sign: see compute_summary in scripts/cpt/run_dcs_sign.py
"""
from __future__ import annotations

import numpy as np


_EPS = 1e-8


def compute_centroid_power(
    sxx_normalized: np.ndarray,
    sxx_scaler,
    freq_axis: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Power-weighted Doppler centroid (first moment of PSD).

      1. Denormalize via reshape(-1, 1) to handle n_features_in_=1 scaler
      2. Convert dB to power: 10^(dB/10) = |H(f)|^2
      3. fftshift to match freq_axis
      4. Weighted centroid

    Args:
        sxx_normalized: [N, F] model output in normalized scale.
        sxx_scaler:    Fitted StandardScaler for radar_sxx (n_features_in_=1).
        freq_axis:     [F] fftshifted frequency axis in Hz.

    Returns:
        centroids: [N] centroid frequencies in Hz.
    """
    N, F = sxx_normalized.shape
    sxx_db = sxx_scaler.inverse_transform(
        sxx_normalized.reshape(-1, 1)
    ).reshape(N, F)
    power = np.power(10.0, sxx_db / 10.0)             # POWER, not amplitude
    power_shifted = np.fft.fftshift(power, axes=-1)
    total = np.sum(power_shifted, axis=-1, keepdims=True)
    return np.sum(freq_axis * power_shifted, axis=-1) / (
        total.squeeze(-1) + eps
    )


def _alpha_pred(c_base: np.ndarray, c_other: np.ndarray) -> float:
    """alpha_pred = sum(c_base * c_other) / sum(c_base ** 2)."""
    denom = float(np.sum(c_base ** 2))
    if denom < _EPS:
        return float("nan")
    return float(np.sum(c_base * c_other) / denom)


def M_mag(
    centroid_base: np.ndarray,        # [N_windows]
    centroid_other_per_alpha: dict,   # {alpha: [N_windows]}
    alpha_values: list[float],
) -> float:
    """DCS_mag = 1 - SSR(alpha, alpha_pred) / SST(alpha).

    Returns nan if SST <= 0 or fewer than 2 valid alphas.
    """
    alphas_arr = np.array(alpha_values, dtype=np.float64)
    alpha_preds = np.array(
        [_alpha_pred(centroid_base, centroid_other_per_alpha[a]) for a in alpha_values],
        dtype=np.float64,
    )

    valid = ~np.isnan(alpha_preds)
    if valid.sum() < 2:
        return float("nan")

    a_valid = alphas_arr[valid]
    p_valid = alpha_preds[valid]

    sst = float(np.sum((a_valid - np.mean(a_valid)) ** 2))
    if sst <= 0:
        return float("nan")

    ssr = float(np.sum((a_valid - p_valid) ** 2))
    return 1.0 - ssr / sst


def M_sign(
    centroid_base: np.ndarray,        # [N_windows]
    centroid_other: np.ndarray,       # [N_windows]
) -> float:
    """DCS_sign = 0.5 * (1 + mean(sign(-c_base) * sign(c_other)))."""
    s_exp = np.sign(-centroid_base)
    s_pred = np.sign(centroid_other)
    return 0.5 * (1.0 + float(np.mean(s_exp * s_pred)))
