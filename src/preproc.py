import os
import logging
import yaml
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from scipy.interpolate import interp1d


import utils
import paths
import constants


def parse_args():
    """Parse command-line arguments for window parameter HPO."""
    parser = argparse.ArgumentParser(
        description="Preprocess MoCap/Radar data with configurable window parameters."
    )
    parser.add_argument(
        "--nperseg",
        type=int,
        default=None,
        help="Window length in samples (default: use config.yaml value)"
    )
    parser.add_argument(
        "--overlap-ratio",
        type=float,
        default=None,
        help="Overlap ratio between 0 and 1 (default: use config.yaml value)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for processed data (default: data/processed)"
    )
    return parser.parse_args()

def check_for_nan_in_data_lists(data_lists):
    found_nan = False
    for split, split_dict in data_lists.items():
        for dtype, data_dict in split_dict.items():
            if not isinstance(data_dict, dict):
                continue
            for fname, arr in data_dict.items():
                if isinstance(arr, np.ndarray):
                    if np.isnan(arr).any():
                        logging.warning(f"NaN detected in {split} -> {dtype} -> {fname}")
                        found_nan = True
    if not found_nan:
        logging.info("No NaN values found in data_lists.")
    return found_nan

def summarize_data_lists(data_lists):
    for split_name, data_set in data_lists.items():
        print(f"\n=== {split_name.upper()} ===")
        for key, val in data_set.items():
            if isinstance(val, dict):
                print(f"  {key:12s}: {len(val)} files")
                if len(val) > 0:
                    first_fname = next(iter(val))
                    arr = val[first_fname]
                    if hasattr(arr, "shape"):
                        print(f"    e.g. {first_fname}: shape {arr.shape}")
            else:
                print(f"  {key:12s}: {type(val)}")

def _round_half_up(x: float) -> int:
    return int(np.floor(float(x) + 0.5))


def load_data(
    file_list,
    data_path,
    startup_delay_mocap_s=0,
    startup_delay_radar_s=0,
    stop_read=None,
    col_name="Frame",
    radar_skiprows=0,
    num_markers=constants.N_MARKER,
    mocap_fps=constants.MC_SP_HZ,
    radar_fps=constants.RD_SP_HZ,
):
    """
    Load radar + mocap data and return as dicts of numpy arrays.
    Radar: dict[file_name] = [T, 2]
    MoCap: dict[file_name] = [T, N, 3] in meters
    """
    #logging.info(f"Starting to load data from path: {data_path}")

    radar_dict = {}
    mocap_dict = {}
    mocap_fps_dict = {}

    for f in file_list:
        # Radar
        radar_path = f"{data_path}/radar/{f}.csv"
        radar_df = pd.read_csv(radar_path, low_memory=False, skiprows=radar_skiprows)
        radar_df = radar_df.drop(radar_df.columns[0], axis=1) # drop beacon col
        radar_np = radar_df.apply(pd.to_numeric, errors="coerce").to_numpy()
        radar_to_discard = _round_half_up(startup_delay_radar_s * radar_fps)
        if radar_to_discard > 0:
            radar_np = radar_np[radar_to_discard:]
        radar_dict[f] = radar_np

        # Mocap
        mocap_path = f"{data_path}/mocap/{f}.csv"
        mocap_df = pd.read_csv(mocap_path, low_memory=False, header=1)
        if stop_read and col_name in mocap_df.columns and stop_read in mocap_df[col_name].values:
            index = mocap_df.index[mocap_df[col_name] == stop_read][0]
            mocap_df = mocap_df.loc[:index-1]

        drop_cols = [c for c in [col_name, "Unnamed: 160"] if c in mocap_df.columns]
        coord_df = mocap_df.drop(columns=drop_cols).apply(pd.to_numeric, errors="coerce")

        # Keep only full 53-marker rows and drop separators/header remnants.
        expected_coord_count = num_markers * 3
        valid_row_mask = coord_df.notna().sum(axis=1) == expected_coord_count
        dropped_rows = int((~valid_row_mask).sum())
        if dropped_rows > 0:
            logging.info(f"Dropped {dropped_rows} malformed mocap rows in {f} before reshape.")

        mocap_coords = coord_df.loc[valid_row_mask].to_numpy()
        if mocap_coords.shape[1] != expected_coord_count:
            raise ValueError(
                f"Unexpected mocap coordinate width in {f}: "
                f"{mocap_coords.shape[1]} vs expected {expected_coord_count}"
            )

        mocap_np = mocap_coords.reshape(-1, num_markers, 3) * 1e-3  # mm → m
        nan_rows = np.where(np.isnan(mocap_np).any(axis=(1, 2)))[0]
        if nan_rows.size > 0:
            logging.warning(f"NaN detected in mocap -> {f}, rows: {nan_rows.tolist()}")
        mocap_to_discard = _round_half_up(startup_delay_mocap_s * mocap_fps)
        if mocap_to_discard > 0:
            mocap_np = mocap_np[mocap_to_discard:]
        mocap_dict[f] = mocap_np
        mocap_fps_dict[f] = float(mocap_fps)

    return radar_dict, mocap_dict, mocap_fps_dict

def compute_segment_centers(mocap_dict, segment_indices):
    """
    mocap_dict[f] : [T, 53, 3]
    return centers_dict[f] : [T, n_segments, 3]
    """
    seg_names = list(segment_indices.keys())
    out = {}
    for fname, xyz in mocap_dict.items():
        T = xyz.shape[0]
        centers = []
        for seg in seg_names:
            idxs = segment_indices[seg]
            centers.append(xyz[:, idxs, :].mean(axis=1))  # [T,3]
        centers = np.stack(centers, axis=1)  # [T, n_seg, 3]
        out[fname] = centers
    return out, seg_names

def trim_to_same_duration(data_lists, default_mc_sp=constants.MC_SP_HZ, rd_sp=constants.RD_SP_HZ):
    """
    Trim MoCap and Radar to the same duration (seconds) for each dataset and file.
    """
    for set_name, dataset in data_lists.items():
        mocap_dict = dataset["mocap"]
        radar_dict = dataset["radar"]
        mocap_fps_dict = dataset.get("mocap_fps", {})

        #print(f"\n=== {set_name.upper()} SET ===")
        #print(f"{'File':20s} | {'MoCap(samples)':>15s} {'MoCap(sec)':>10s} || {'Radar(samples)':>15s} {'Radar(sec)':>10s} || {'Aligned(sec)':>12s}")

        for name in list(mocap_dict.keys()):
            if name not in radar_dict:
                print(f"{name:20s} | Missing radar data, skipped.")
                continue

            m_len = mocap_dict[name].shape[0]
            r_len = radar_dict[name].shape[0]

            mc_sp = float(mocap_fps_dict.get(name, default_mc_sp))
            m_dur = m_len / mc_sp
            r_dur = r_len / float(rd_sp)
            dur   = min(m_dur, r_dur)

            new_m_len = min(m_len, int(np.floor(dur * mc_sp)))
            new_r_len = min(r_len, int(np.floor(dur * rd_sp)))

            mocap_dict[name] = mocap_dict[name][:new_m_len]
            radar_dict[name] = radar_dict[name][:new_r_len]

            #print(f"{name:20s} | {m_len:15d} {m_dur:10.3f} || {r_len:15d} {r_dur:10.3f} || {dur:12.3f}")

    return data_lists


def main():
    """
    Main function to load data and perform preprocessing.
    """
    # Parse command-line arguments
    args = parse_args()

    utils.setup_logging()
    logging.info("=== Starting Data Preprocessing Pipeline  ===")

    # === STEP 1: Load data ===
    #
    # 1a. read config
    with open(paths.CONFIG_PATH, 'r') as f:
        config = yaml.safe_load(f)
    STARTUP_DELAY_US = config['delay']['startup_us']
    STARTUP_DELAY_S = STARTUP_DELAY_US * 1e-6 # delay in second
    APPLY_RADAR_DELAY = bool(config.get("delay", {}).get("apply_to_radar", False))
    STARTUP_DELAY_RADAR_S = STARTUP_DELAY_S if APPLY_RADAR_DELAY else 0.0
    MOCAP_FPS_BY_VERSION = config.get("mocap_fps_by_version", {"v2": 250.0, "v3": 240.0})
    NODES = constants.MOCAP_NODES
    SEGMENTS = constants.MOCAP_SEGMENTS

    # Override window parameters from CLI arguments if provided
    if args.nperseg is not None:
        nperseg = args.nperseg
        if args.overlap_ratio is not None:
            noverlap = int(nperseg * args.overlap_ratio)
        else:
            # Use default overlap ratio from config
            default_noverlap = config['stft']['noverlap']
            default_nperseg = config['stft']['nperseg']
            default_ratio = default_noverlap / default_nperseg
            noverlap = int(nperseg * default_ratio)
        logging.info(f"Using CLI window params: nperseg={nperseg}, noverlap={noverlap}")
    else:
        nperseg = config['stft']['nperseg']
        noverlap = config['stft']['noverlap']
        logging.info(f"Using config window params: nperseg={nperseg}, noverlap={noverlap}")

    # Override output directory from CLI if provided
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
        logging.info(f"Using CLI output directory: {output_dir}")
    else:
        output_dir = Path(paths.PROCESSED_DATA_DIR)
        logging.info(f"Using default output directory: {output_dir}")
    logging.info(
        "Startup delay: mocap=%.6fs, radar=%.6fs (apply_to_radar=%s)",
        STARTUP_DELAY_S,
        STARTUP_DELAY_RADAR_S,
        APPLY_RADAR_DELAY,
    )
    logging.info(f"Mocap FPS by version: {MOCAP_FPS_BY_VERSION}")
    #logging.info(f"Raw data is located at: {paths.RAW_DATA_DIR}")
    #logging.info(f"Processed data will be saved to: {paths.PROCESSED_DATA_DIR}")

    # 1b. load data
    # have this data lists to store all data
    data_lists = {
        "train": {"radar": {}, "mocap": {}, "mocap_fps": {}},
        "val":   {"radar": {}, "mocap": {}, "mocap_fps": {}},
        "eval":  {"radar": {}, "mocap": {}, "mocap_fps": {}},  # 合併 test + random
    }
    for name, ds in config['datasets'].items():
        if   name.startswith("train"):  split = "train"
        elif name.startswith("val"):    split = "val"
        elif name.startswith("test"):   split = "eval"   # test -> eval
        elif name.startswith("random"): split = "eval"   # random -> eval
        else:
            logging.warning(f"Unknown split for dataset key '{name}', skipped.")
            continue

        path_version = ds['path_version']
        data_path = paths.RAW_DATA_DIR / path_version
        dataset_mocap_fps = float(MOCAP_FPS_BY_VERSION.get(path_version, constants.MC_SP_HZ))
        # load data here:
        radar_dict, mocap_dict, mocap_fps_dict = load_data(
            file_list=ds['file_list'],
            data_path=data_path,
            startup_delay_mocap_s=STARTUP_DELAY_S,
            startup_delay_radar_s=STARTUP_DELAY_RADAR_S,
            mocap_fps=dataset_mocap_fps,
            radar_fps=constants.RD_SP_HZ,
            **ds['loader_params']
        )
        data_lists[split]["radar"].update(radar_dict)
        data_lists[split]["mocap"].update(mocap_dict)
        data_lists[split]["mocap_fps"].update(mocap_fps_dict)

    logging.info(
        "Loaded raw samples -> train:%d, val:%d, eval:%d",
        len(data_lists["train"]["radar"]),
        len(data_lists["val"]["radar"]),
        len(data_lists["eval"]["radar"])
    )

    # === STEP 2: Preprocss MoCap data ===
    # 2a. trim to same duration
    data_lists = trim_to_same_duration(
        data_lists,
        default_mc_sp=constants.MC_SP_HZ,
        rd_sp=constants.RD_SP_HZ
    )
    #2b. upsample mocap data to radar data
    # 計算雷達中心點，用於將 mocap 座標轉換為相對位置
    radar_centroid = constants.RADAR_POS_M.mean(axis=0)
    radar_centroid_3d = radar_centroid.reshape(1, 1, 3)  # [1, 1, 3] for broadcasting
    logging.info(f"Radar centroid (origin): {radar_centroid}")

    for data_set_name, data_set in data_lists.items():
        mocap_dict = data_set["mocap"]
        radar_dict = data_set["radar"]
        mocap_fps_dict = data_set.get("mocap_fps", {})
        for file_name in mocap_dict.keys():
            mocap_data = mocap_dict[file_name] 
            radar_data = radar_dict[file_name] 
            mocap_sp_hz = float(mocap_fps_dict.get(file_name, constants.MC_SP_HZ))

            T_mocap, N, D = mocap_data.shape
            T_radar = radar_data.shape[0]

            # Original time vector for MoCap data
            t_mocap_orig = np.arange(T_mocap) / mocap_sp_hz

            # Target time vector for upsampled data (based on radar duration at RD_SP)
            t_upsampled = np.arange(T_radar) / constants.RD_SP_HZ

            # Perform upsampling for each marker's x, y, z coordinates
            upsampled_data = np.zeros((T_radar, N, D))
            for n in range(N):
                for dim in range(D): # x, y, z dimensions
                    # Create an interpolation function for the current marker and dimension
                    fill_value = (mocap_data[0, n, dim], mocap_data[-1, n, dim])
                    interp_func = interp1d(
                        t_mocap_orig, 
                        mocap_data[:, n, dim], 
                        kind='linear', 
                        bounds_error=False, 
                        fill_value=fill_value
                    )
                    # Apply the interpolation to the target time vector
                    upsampled_data[:, n, dim] = interp_func(t_upsampled)

            # 轉換為相對於雷達的位置 (雷達為原點)
            upsampled_data = upsampled_data - radar_centroid_3d
            data_set["mocap"][file_name] = upsampled_data
            body_centroid = upsampled_data.mean(axis=1, keepdims=True)
            data_set.setdefault("mocap_local", {})
            data_set["mocap_local"][file_name] = upsampled_data - body_centroid

    logging.info("MoCap coordinates converted to radar-relative positions (radar as origin)")

    # 2c. attach skeleton meta into mocap
    node_to_idx = utils.build_node_index(NODES)
    segment_indices = utils.segments_to_indices(SEGMENTS, node_to_idx)

    data_lists.setdefault("meta", {})
    data_lists["meta"]["nodes"] = NODES
    data_lists["meta"]["segments"] = SEGMENTS
    data_lists["meta"]["node_to_idx"] = node_to_idx
    data_lists["meta"]["segment_indices"] = segment_indices

    # 3d. compute MoCap features: range, velocity, estimated freq
    wavelength_m = getattr(constants, "RADAR_WAVELENGTH",
                        constants.C_MPS / constants.RADAR_FC_HZ)
    # mocap 已經是相對於雷達的座標，所以 centroid 設為原點 (0,0,0)
    origin_centroid = np.zeros((1, 1, 3))

    for split_name, data_set in data_lists.items():
        if not isinstance(data_set, dict) or "mocap" not in data_set or "radar" not in data_set:
            continue
        mocap_dict = data_set["mocap"]  # mocap 現在是相對於雷達的座標 [T, 53, 3]
        mocap_range_dict = utils.compute_mocap_range(mocap_dict, centroid=origin_centroid)
        mocap_vel_dict = utils.compute_mocap_vel(mocap_range_dict, fps=constants.RD_SP_HZ) # use radar sample rate here since already 256
        mocap_doppler_dict = utils.estimate_doppler_frequency(mocap_vel_dict, wavelength=wavelength_m)
        

        data_set["mocap_range"] = mocap_range_dict
        data_set["mocap_vr"]    = mocap_vel_dict
        data_set["mocap_doppler"]    = mocap_doppler_dict
        #########################################################
        enters_dict, seg_names = compute_segment_centers(data_set["mocap"], data_lists["meta"]["segment_indices"])
        #data_set["mocap_seg_centers"] = centers_dict not used here. need to rethink about it. 10/4/2025
        data_lists["meta"]["segment_order"] = seg_names
    
    #test = data_lists["random"]["mocap_doppler"]
    #plt.plot(test["RandomWalk"][:, 0])
    #plt.show()

    # === SAVE RAW FULL SEQUENCES (before windowing and normalization) ===
    # These are saved separately for intervention experiments
    logging.info("Saving raw full sequences (before windowing and normalization)...")
    out_dir = output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, data_set in data_lists.items():
        if not isinstance(data_set, dict) or "mocap" not in data_set:
            continue

        # Prepare raw data dict (no windowing, no normalization)
        raw_data = {
            "mocap": data_set["mocap"].copy(),  # Original full sequences
        }
        if "mocap_local" in data_set:
            raw_data["mocap_local"] = data_set["mocap_local"].copy()

        # Add mocap-derived features if they exist
        if "mocap_range" in data_set:
            raw_data["mocap_range"] = data_set["mocap_range"].copy()
        if "mocap_vr" in data_set:
            raw_data["mocap_vr"] = data_set["mocap_vr"].copy()
        if "mocap_doppler" in data_set:
            raw_data["mocap_doppler"] = data_set["mocap_doppler"].copy()

        # Save raw sequences
        raw_file_path = out_dir / f"{split_name}_raw_full_sequences.pkl"
        with open(raw_file_path, "wb") as f:
            pickle.dump(raw_data, f)
        logging.info(f"Saved raw full sequences for '{split_name}' to {raw_file_path}")

    #  3e. turn MoCap into seqeunces (for model training)
    for split_name, data_set in data_lists.items():
        if not isinstance(data_set, dict) or "mocap" not in data_set or "radar" not in data_set:
            continue
        data_set["mocap"] = utils.make_sequences(data_set["mocap"], nperseg=nperseg, noverlap=noverlap)
        if "mocap_local" in data_set:
            data_set["mocap_local"] = utils.make_sequences(data_set["mocap_local"], nperseg=nperseg, noverlap=noverlap)
        #data_set["mocap_range"] = utils.make_sequences(data_set["mocap_range"], nperseg=nperseg, noverlap=noverlap)
        #data_set["mocap_vr"] = utils.make_sequences(data_set["mocap_vr"], nperseg=nperseg, noverlap=noverlap)
        data_set["mocap_doppler"] = utils.make_sequences(data_set["mocap_doppler"], nperseg=nperseg, noverlap=noverlap)

        
    # === STEP 3: Preprocss radar data ===
    # 3a. iq into Sxx 
    for split_name, data_set in data_lists.items():
        if not isinstance(data_set, dict) or "radar" not in data_set:
            continue
        radar_data = data_set["radar"]
        f, t, Sxx, Sxx_mag = utils.iq_to_spectrogram(
            radar_data,
            fs=constants.RD_SP_HZ,
            nperseg=nperseg,
            noverlap=noverlap,
            return_magnitude=True,
        )
        #data_set["radar_sxx"] = Sxx
        # Convert Sxx into dB scale
        data_set["radar_sxx"] = Sxx
        data_set["radar_sxx_mag"] = Sxx_mag
        data_set["radar_f"] = f
        data_set["radar_t"] = t

        iq_sequences = utils.make_sequences(radar_data, nperseg=nperseg, noverlap=noverlap)
        centered_iq = {}
        gain_factors = {}
        phase_errors = {}
        freq_offsets = {}
        for fname, windows in iq_sequences.items():
            # windows shape: [num_windows, nperseg, 2] (I/Q)
            # Step 1: 去除每個視窗的 DC 成份 (逐視窗平均值)
            mean_per_window = windows.mean(axis=1, keepdims=True)
            centered = windows - mean_per_window

            # Step 2: 依 I/Q 標準差調整增益，使兩者能量一致
            i_std = centered[..., 0].std(ddof=0)
            q_std = centered[..., 1].std(ddof=0)
            if q_std > 0:
                scale = i_std / q_std if i_std > 0 else 1.0
            else:
                scale = 1.0
            centered[..., 1] *= scale

            # Step 3: 相位誤差校正 —— 掃描找到最小鏡像能量的旋轉角
            complex_windows = centered[..., 0] + 1j * centered[..., 1]
            flat_complex = complex_windows.reshape(-1)
            theta_candidates = np.linspace(-np.pi / 8, np.pi / 8, 181)
            best_theta = 0.0
            best_metric = np.inf
            for theta in theta_candidates:
                rotated_flat = flat_complex * np.exp(-1j * theta)
                real = rotated_flat.real
                imag = rotated_flat.imag
                cov = np.mean((real - real.mean()) * (imag - imag.mean()))
                metric = abs(cov)
                if metric < best_metric:
                    best_metric = metric
                    best_theta = theta
            complex_windows *= np.exp(-1j * best_theta)

            # Step 4: 殘餘頻偏估計 —— 使用相鄰點相位差的中位數
            phase = np.unwrap(np.angle(complex_windows), axis=1)
            if phase.shape[1] > 1:
                phase_diff = np.diff(phase, axis=1)
                median_phase_step = np.median(phase_diff)
                delta_f = float(median_phase_step * constants.RD_SP_HZ / (2 * np.pi))
            else:
                delta_f = 0.0

            # Step 5: 去除頻偏
            if abs(delta_f) > 0:
                t = np.arange(complex_windows.shape[1], dtype=np.float64) / constants.RD_SP_HZ
                correction = np.exp(-1j * 2 * np.pi * delta_f * t)
                complex_windows *= correction

            centered[..., 0] = complex_windows.real
            centered[..., 1] = complex_windows.imag

            centered_iq[fname] = centered
            gain_factors[fname] = scale
            phase_errors[fname] = best_theta
            freq_offsets[fname] = delta_f
        data_set["radar_iq_centered"] = centered_iq
        data_set["radar_iq_gain"] = gain_factors
        data_set["radar_iq_phase_error"] = phase_errors
        data_set["radar_iq_freq_offset"] = freq_offsets

    # 3b. Store radar spectrogram frequency and time axes into meta
    data_lists.setdefault("meta", {})
    data_lists["meta"]["radar_f"] = f
    data_lists["meta"]["radar_t"] = t

    # === STEP 4: Normarlization ===
    logging.info("Starting normalization step...")

    # 4a. pick what to process
    # --------------------------------------------------------------------
    final_arrays = {"train": {}, "val": {}, "eval": {}}
    # Note: mocap_range and mocap_vr are saved separately as raw sequences
    # mocap_doppler will be windowed and normalized for FVA metrics
    features_to_process = ["mocap", "mocap_local", "radar_sxx", "radar_iq_centered", "mocap_doppler", "radar_sxx_mag"]
    for split in ["train", "val", "eval"]:
        
        # --- 第 1 部分：為當前 split 生成來源索引 (每個 split 只執行一次) ---
        provenance_list = []
        # 我們以 'mocap' 作為基準來生成索引
        if "mocap" in data_lists[split] and data_lists[split]["mocap"]:
            logging.info(f"Generating provenance index for '{split}' split...")
            
            for filename, sequences_array in data_lists[split]["mocap"].items():
                num_sequences = sequences_array.shape[0]
                for i in range(num_sequences):
                    provenance_list.append({
                        "filename": filename,
                        "original_idx": i
                    })
            final_arrays[split]["provenance"] = provenance_list
        
        # --- 第 2 部分：為當前 split 合併所有特徵的數據 (每個 split 只執行一次) ---
        for feature in features_to_process:
            if feature not in data_lists[split]:
                continue
            feature_dict = data_lists[split][feature]
            vals = list(feature_dict.values())
            if not vals:
                continue

            concatenated_array = np.concatenate(vals, axis=0)
            final_arrays[split][feature] = concatenated_array

            if provenance_list:
                assert len(concatenated_array) == len(provenance_list), \
                    f"CRITICAL ERROR: Length mismatch in '{split}/{feature}'. " \
                    f"Data has {len(concatenated_array)} samples, but provenance has {len(provenance_list)}."

            if feature == "radar_iq_centered":
                if "radar_iq_gain" in data_lists[split]:
                    gain_dict = data_lists[split]["radar_iq_gain"]
                    gain_chunks = []
                    for fname in feature_dict.keys():
                        gain_value = gain_dict.get(fname, 1.0)
                        num_windows = feature_dict[fname].shape[0]
                        gain_chunks.append(np.full((num_windows,), gain_value, dtype=np.float32))
                    if gain_chunks:
                        final_arrays[split]["radar_iq_gain"] = np.concatenate(gain_chunks, axis=0)

                if "radar_iq_phase_error" in data_lists[split]:
                    theta_dict = data_lists[split]["radar_iq_phase_error"]
                    theta_chunks = []
                    for fname in feature_dict.keys():
                        theta_value = theta_dict.get(fname, 0.0)
                        num_windows = feature_dict[fname].shape[0]
                        theta_chunks.append(np.full((num_windows,), theta_value, dtype=np.float32))
                    if theta_chunks:
                        final_arrays[split]["radar_iq_phase_error"] = np.concatenate(theta_chunks, axis=0)

                if "radar_iq_freq_offset" in data_lists[split]:
                    freq_dict = data_lists[split]["radar_iq_freq_offset"]
                    freq_chunks = []
                    for fname in feature_dict.keys():
                        freq_value = freq_dict.get(fname, 0.0)
                        num_windows = feature_dict[fname].shape[0]
                        freq_chunks.append(np.full((num_windows,), freq_value, dtype=np.float32))
                    if freq_chunks:
                        final_arrays[split]["radar_iq_freq_offset"] = np.concatenate(freq_chunks, axis=0)

    # File-level split: train/val/eval are defined in config.yaml
    for sp in ["train", "val", "eval"]:
        n = len(final_arrays[sp].get("provenance", []))
        logging.info(f"  - {sp} samples: {n}")

    # 4b. 在train split上fitScaler
    # --------------------------------------------------------------------
    # 建立一個字典來儲存所有訓練好的 scaler 對象
    scalers = {}
    logging.info("Fitting scalers on 'train' split...")

    # -- 處理 MoCap (4D) --
    train_mocap = final_arrays['train']['mocap']
    original_shape = train_mocap.shape # (S, L, N, D) -> (2416, 256, 53, 3)
    # 將 S 和 L 維度合併，將 N 和 D 維度合併
    reshaped_mocap = train_mocap.reshape(-1, original_shape[2] * original_shape[3])
    mocap_scaler = StandardScaler()
    mocap_scaler.fit(reshaped_mocap)
    scalers['mocap'] = mocap_scaler
    logging.info("  - Fitted scaler for 'mocap'.")

    if 'mocap_local' in final_arrays['train']:
        train_mocap_local = final_arrays['train']['mocap_local']
        local_shape = train_mocap_local.shape
        reshaped_local = train_mocap_local.reshape(-1, local_shape[2] * local_shape[3])
        mocap_local_scaler = StandardScaler()
        mocap_local_scaler.fit(reshaped_local)
        scalers['mocap_local'] = mocap_local_scaler
        logging.info("  - Fitted scaler for 'mocap_local'.")

    # -- 處理 MoCap Doppler (3D: [S, L, N]) --
    if 'mocap_doppler' in final_arrays['train']:
        train_doppler = final_arrays['train']['mocap_doppler']
        doppler_shape = train_doppler.shape  # (S, L, N)
        reshaped_doppler = train_doppler.reshape(-1, doppler_shape[2])  # (S*L, N)
        doppler_scaler = StandardScaler()
        doppler_scaler.fit(reshaped_doppler)
        scalers['mocap_doppler'] = doppler_scaler
        logging.info("  - Fitted scaler for 'mocap_doppler'.")

    # Note: mocap_range and mocap_vr are NOT normalized
    # They are saved as raw full sequences in *_raw_full_sequences.pkl
        
    # -- 處理 Radar Sxx (目標, 3D -> 2D) --
    train_sxx = final_arrays['train']['radar_sxx'] # (S, L)
    sxx_scaler = StandardScaler()
    sxx_scaler.fit(train_sxx.reshape(-1, 1)) # Reshape to (S*L, 1)
    scalers['radar_sxx'] = sxx_scaler
    logging.info("  - Fitted scaler for 'radar_sxx'.")

    # -- 處理 Radar IQ (3D: [S, L, 2]) --
    if 'radar_iq_centered' in final_arrays['train']:
        train_iq = final_arrays['train']['radar_iq_centered']
        iq_scaler = StandardScaler()
        iq_scaler.fit(train_iq.reshape(-1, train_iq.shape[-1]))
        scalers['radar_iq_centered'] = iq_scaler
        logging.info("  - Fitted scaler for 'radar_iq_centered'.")

    # 4c. 使用擬合好的 Scaler 來transform所有數據分割
    # --------------------------------------------------------------------
    logging.info("Applying fitted scalers to all splits...")
    for split in ["train", "val", "eval"]:
        logging.info(f"  - Normalizing '{split}' split...")
        for feature, scaler in scalers.items():
            if feature not in final_arrays[split]: continue
            data_array = final_arrays[split][feature]
            shp = data_array.shape
            if data_array.ndim == 4:
                reshaped = data_array.reshape(-1, shp[2]*shp[3])
            elif data_array.ndim == 3:
                reshaped = data_array.reshape(-1, shp[2])
            elif data_array.ndim == 2:
                reshaped = data_array.reshape(-1, 1)
            else:
                continue
            transformed = scaler.transform(reshaped)
            normalized = transformed.reshape(shp).astype(data_array.dtype, copy=False)
            final_arrays[split][f"{feature}_normalized"] = normalized

        if 'mocap_doppler' in final_arrays[split]:
            final_arrays[split]["mocap_doppler_hz"] = (
                final_arrays[split]["mocap_doppler"].squeeze(-1)
                if final_arrays[split]["mocap_doppler"].ndim == 4 and final_arrays[split]["mocap_doppler"].shape[-1] == 1
                else final_arrays[split]["mocap_doppler"]
            ).astype(np.float32, copy=False)

        if 'radar_sxx_mag' in final_arrays[split]:
            final_arrays[split]["radar_sxx_mag"] = final_arrays[split]["radar_sxx_mag"].astype(np.float32, copy=False)

    # === STEP 5: Save data ===
    # 5a. 保存 Scalers
    out_dir = output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    scalers_path = out_dir / "scalers.pkl"
    with open(scalers_path, "wb") as f:
        pickle.dump(scalers, f)
    # 5b. 保存各 split 的最終結果 (正規化數據 + 來源索引)
    for sp, data in final_arrays.items():
        # 篩選出要保存的數據：所有正規化後的陣列，以及 provenance 列表
        data_to_save = {
            k: v for k, v in data.items() 
            if k.endswith("_normalized") or k in {
                "provenance",
                "radar_iq_gain",
                "radar_iq_phase_error",
                "radar_iq_freq_offset",
                "mocap_doppler_hz",
                "radar_sxx_mag",
            }
        }
        
        # 確保字典不為空才儲存
        if not data_to_save: continue

        # 建議換個名字，因為它不再是 "normalized_only"
        file_path = out_dir / f"{sp}_final_data.pkl" 
        with open(file_path, "wb") as f:
            pickle.dump(data_to_save, f)
        logging.info(f"Saved final '{sp}' data to {file_path}")
        
    # 5c. 保存 metadata (including window parameters for reference)
    if "meta" in data_lists and data_lists["meta"]:
        # Store window parameters in meta for reference
        data_lists["meta"]["window_params"] = {
            "nperseg": nperseg,
            "noverlap": noverlap,
            "overlap_ratio": noverlap / nperseg if nperseg > 0 else 0,
            "hop_size": nperseg - noverlap,
        }
        meta_path = out_dir / "meta.pkl"
        with open(meta_path, "wb") as f:
            pickle.dump(data_lists["meta"], f)
        logging.info(f"Saved metadata to {meta_path}")
        logging.info(f"  Window params: nperseg={nperseg}, noverlap={noverlap}, hop={nperseg - noverlap}")


    logging.info("=== Data Preprocessing Pipeline Finished ===")
if __name__ == "__main__":
    main()
