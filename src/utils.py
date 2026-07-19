
'''
meta:
Compute → 確定公式、可重現
Estimate → 近似、統計、不確定
Make/Create/Build → 產生新結構或資料
Load/Save → IO
Evaluate/Train/Test → ML pipeline 特定步驟
'''
import logging
import sys
import numpy as np
# matplotlib import removed (unused by make_sequences)
from scipy.signal import spectrogram

def setup_logging():

    logging.basicConfig(
        level=logging.INFO, 
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout) 
        ]
    )

def build_node_index(nodes):
    return {name: i for i, name in enumerate(nodes)}

def segments_to_indices(segments, node_to_idx):
    return {seg: [node_to_idx[n] for n in ns] for seg, ns in segments.items()}
    

def make_sequences(data_dict, nperseg,  noverlap):
    step = nperseg -  noverlap
    out = {}
    for fname, data in data_dict.items():
        n_windows = (data.shape[0] -nperseg) // step + 1
        seqs = []
        for i in range(n_windows):
            start = i * step
            seqs.append(data[start:start+nperseg])
        out[fname] = np.array(seqs)
    return out

def compute_mocap_range(mocap_dict, centroid):
    """
    mocap_dict: dict[file_name -> np.array [T, N, 3]]
    centroid: np.array [1,1,3]
    return: dict[file_name -> np.array [T]]
    """
    out = {}
    assert centroid.shape == (1,1,3), "centroid must be a 3D array"
    for fname, mocap_np in mocap_dict.items():
        # [T, N] distances to radar centroid
        dists = np.linalg.norm(mocap_np - centroid, axis=2)
        dists = dists[..., None] # including an extra axis
        out[fname] = dists 
    return out


def compute_mocap_vel(range_dict, fps):
    """
    range_dict: dict[file_name -> np.array [T, N, 1]]
    fps: mocap sampling rate
    return: dict[file_name -> np.array [T, N, 1]]
    """
    out = {}
    dt = 1.0 / fps
    for fname, r in range_dict.items():
        vel =  np.gradient(r, dt, axis=0) 
        out[fname] = vel
    return out

def estimate_doppler_frequency(vel_dict, wavelength):
    """
    vel_dict: dict[file_name -> np.array  [T, N, 1]]
    wavelength: radar wavelength (m)
    return: dict[file_name -> np.array [T, N, 1]]
    """
    out = {}
    for fname, vr in vel_dict.items():
        doppler = (2.0 * vr) / wavelength
        out[fname] = doppler
    return out


def iq_to_spectrogram(radar_dict, fs, nperseg, noverlap, return_magnitude=False):
    """
    Computes the micro-Doppler spectrogram from IQ data.
    Returns magnitude spectrum in dB. Frequency bins are in raw FFT order
    (no fftshift); apply np.fft.fftshift at visualization time only.
    """
    sxx_dict, f_dict, t_dict = {}, {}, {}
    sxx_mag_dict = {} if return_magnitude else None
    for fname, radar_series in radar_dict.items():
        iq_series = radar_series[:, 0] + 1j * radar_series[:, 1]
        f, t, Sxx_mag = spectrogram(
            iq_series,
            fs=fs,
            window='hann',
            nperseg=nperseg,
            noverlap=noverlap,
            detrend='constant',
            return_onesided=False,
            scaling='spectrum',
            mode='magnitude'
        )
        # Convert magnitude spectrogram to dB; clamp with epsilon to avoid log(0)
        Sxx_db = 20 * np.log10(Sxx_mag + 1e-12)
        sxx_dict[fname] = Sxx_db.T
        if return_magnitude:
            sxx_mag_dict[fname] = Sxx_mag.T.astype(np.float32, copy=False)
        f_dict[fname] = f
        t_dict[fname] = t
    if return_magnitude:
        return f_dict, t_dict, sxx_dict, sxx_mag_dict
    return f_dict, t_dict, sxx_dict


def aggregate_doppler_across_markers(
    doppler: np.ndarray,
    method: str = 'mean',
    weights: np.ndarray = None
) -> np.ndarray:
    """
    Aggregate doppler frequencies across markers.

    Args:
        doppler: [T, N] doppler frequencies in Hz, where N = number of markers
        method: Aggregation method - 'mean', 'max', 'median', or 'weighted'
        weights: [N] optional marker weights (only used when method='weighted')
                 If None and method='weighted', uses velocity-based weights

    Returns:
        doppler_aggregated: [T] aggregated doppler frequencies in Hz

    Examples:
        >>> doppler = np.random.randn(100, 53)  # 100 frames, 53 markers
        >>> aggregated = aggregate_doppler_across_markers(doppler, method='mean')
        >>> aggregated.shape
        (100,)
    """
    if doppler.ndim != 2:
        raise ValueError(f"Expected 2D array [T, N], got shape {doppler.shape}")

    if method == 'mean':
        return np.mean(doppler, axis=1)

    elif method == 'max':
        return np.max(doppler, axis=1)

    elif method == 'median':
        return np.median(doppler, axis=1)

    elif method == 'weighted':
        if weights is not None:
            # Use provided weights
            if weights.shape[0] != doppler.shape[1]:
                raise ValueError(f"Weights shape {weights.shape} doesn't match markers {doppler.shape[1]}")
            weights_normalized = weights / (weights.sum() + 1e-8)
            return np.sum(doppler * weights_normalized[None, :], axis=1)
        else:
            # Use velocity-based weights (higher velocity = higher weight)
            velocities = np.abs(doppler)
            weights_normalized = velocities / (velocities.sum(axis=1, keepdims=True) + 1e-8)
            return np.sum(doppler * weights_normalized, axis=1)

    else:
        raise ValueError(f"Unknown aggregation method: {method}. "
                        f"Valid options: 'mean', 'max', 'median', 'weighted'")


def extract_doppler_for_windows(
    doppler_continuous: np.ndarray,
    nperseg: int,
    noverlap: int,
    method: str = 'mean',
    weights: np.ndarray = None,
    return_std: bool = True
):
    """
    Extract doppler values for each STFT window, matching the windowing of spectrograms.

    This function aligns continuous doppler data [T, N] with STFT windows by:
    1. Aggregating doppler across N markers (mean/max/weighted)
    2. Extracting average doppler value for each window
    3. Optionally computing std across markers for uncertainty estimation

    Args:
        doppler_continuous: [T, N] continuous doppler in Hz
                           T = number of time frames
                           N = number of markers (e.g., 53 mocap markers)
        nperseg: STFT window length (e.g., 256)
        noverlap: STFT window overlap (e.g., 224)
        method: Aggregation method across markers - 'mean', 'max', 'median', 'weighted'
        weights: [N] optional marker weights (only for method='weighted')
        return_std: If True, also return std across markers for each window

    Returns:
        doppler_windowed: [N_windows] doppler per window in Hz
        doppler_std_windowed: [N_windows] std across markers per window (if return_std=True)

    Examples:
        >>> doppler = np.random.randn(1000, 53)  # 1000 frames, 53 markers
        >>> doppler_win, doppler_std = extract_doppler_for_windows(
        ...     doppler, nperseg=256, noverlap=224, method='mean'
        ... )
        >>> doppler_win.shape
        (24,)  # Depends on (T - nperseg) / step + 1
    """
    if doppler_continuous.ndim != 2:
        raise ValueError(f"Expected 2D array [T, N], got shape {doppler_continuous.shape}")

    T, N_markers = doppler_continuous.shape
    step = nperseg - noverlap

    if T < nperseg:
        raise ValueError(f"Data length {T} is shorter than window length {nperseg}")

    # Step 1: Aggregate across markers
    doppler_1d = aggregate_doppler_across_markers(doppler_continuous, method=method, weights=weights)

    # Step 2: Compute std across markers (for uncertainty band)
    doppler_std = np.std(doppler_continuous, axis=1) if return_std else None

    # Step 3: Extract values for each window
    doppler_windowed = []
    doppler_std_windowed = [] if return_std else None

    for start in range(0, T - nperseg + 1, step):
        # Average doppler over the window
        window_doppler = np.mean(doppler_1d[start:start+nperseg])
        doppler_windowed.append(window_doppler)

        if return_std:
            window_std = np.mean(doppler_std[start:start+nperseg])
            doppler_std_windowed.append(window_std)

    doppler_windowed = np.array(doppler_windowed)

    if return_std:
        doppler_std_windowed = np.array(doppler_std_windowed)
        return doppler_windowed, doppler_std_windowed
    else:
        return doppler_windowed


def compute_spectral_centroid(
    spectrogram: np.ndarray,
    frequency_axis: np.ndarray,
    axis: int = -1
) -> np.ndarray:
    """
    Compute spectral centroid (center of mass) for each time window.

    The spectral centroid is the weighted mean of frequencies, where weights
    are the magnitudes (energies) at each frequency. It represents the
    "center of gravity" of the spectrum.

    Formula: fc = sum(f_i * E_i) / sum(E_i)
    where f_i are frequencies and E_i are magnitudes

    Args:
        spectrogram: [..., F] spectrogram in LINEAR magnitude scale
                     Must be in linear scale, NOT dB!
                     Shape can be [N, F] or [T, F, ...] as long as frequency is on specified axis
        frequency_axis: [F] frequency values in Hz
        axis: Dimension corresponding to frequency (default: -1, last dimension)

    Returns:
        centroids: [...] centroid frequency in Hz for each time window
                   Shape is spectrogram.shape with frequency axis removed

    Examples:
        >>> # Single-window spectrogram
        >>> sxx = np.random.rand(256)  # 256 frequency bins
        >>> freq = np.linspace(-128, 128, 256)
        >>> centroid = compute_spectral_centroid(sxx, freq)
        >>> centroid.shape
        ()

        >>> # Multi-window spectrogram
        >>> sxx = np.random.rand(100, 256)  # 100 windows, 256 freq bins
        >>> freq = np.linspace(-128, 128, 256)
        >>> centroids = compute_spectral_centroid(sxx, freq)
        >>> centroids.shape
        (100,)

    Notes:
        - Input MUST be in linear magnitude scale, not dB
        - If input is in dB, convert first: magnitude = 10 ** (db / 20)
        - Negative frequencies are handled correctly
        - Returns NaN for windows with zero total energy
    """
    # Validate inputs
    if spectrogram.shape[axis] != frequency_axis.shape[0]:
        raise ValueError(
            f"Frequency axis length {frequency_axis.shape[0]} doesn't match "
            f"spectrogram dimension {spectrogram.shape[axis]} on axis {axis}"
        )

    # Move frequency axis to last position for easier computation
    spectrogram = np.moveaxis(spectrogram, axis, -1)

    # Compute total energy per window
    total_energy = spectrogram.sum(axis=-1, keepdims=True)

    # Normalize to probability distribution (handle zero energy)
    with np.errstate(divide='ignore', invalid='ignore'):
        normalized = spectrogram / total_energy
        normalized = np.where(total_energy > 1e-12, normalized, 0)

    # Compute weighted average (centroid)
    centroids = np.dot(normalized, frequency_axis)

    # Set NaN for windows with zero energy
    centroids = np.where(np.squeeze(total_energy, axis=-1) > 1e-12, centroids, np.nan)

    

    return centroids
