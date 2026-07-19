# data_loader.py

import torch
from torch.utils.data import Dataset, DataLoader
import pickle
import numpy as np
from pathlib import Path

import paths 

class MoCapRadarDataset(Dataset):
    """
    PyTorch Dataset for loading preprocessed MoCap and Radar Spectrogram data.
    """
    def __init__(self, split='train', data_path=None):
        """
        Args:
            split (str): The data split to load ('train', 'test', or 'random').
            data_path (Path or str): Path to the processed data directory.
        """
        # --- 修正點 1 ---
        # 確保 data_path 是一個 Path 物件
        if data_path is None:
            data_path = paths.PROCESSED_DATA_DIR
        else:
            data_path = Path(data_path)
        # -----------------
        
        # 根據我們最新的儲存邏輯，讀取帶有來源索引的文件
        # 修正：文件名中是 _final_data.pkl
        file_path = data_path / f"{split}_final_data.pkl" 
        
        if not file_path.exists():
            raise FileNotFoundError(f"Processed data file not found at {file_path}. Please run the preprocessing script first.")
            
        with open(file_path, 'rb') as f:
            self.data = pickle.load(f)
        
        # 主要輸入 (X)
        self.inputs = self.data["mocap_normalized"]
        
        # 主要目標 (Y)
        sxx_raw = self.data["radar_sxx_normalized"]
        if sxx_raw.ndim == 2:
            self.targets = sxx_raw
        elif sxx_raw.ndim == 3 and sxx_raw.shape[2] == 1:
            self.targets = sxx_raw.squeeze(-1)
        else:
            raise ValueError(f"Unsupported Sxx shape: {sxx_raw.shape}")

        # 樣本來源資訊 (可選，用於分析)
        self.provenance = self.data.get("provenance", None)
        
        # 驗證數據是否對齊
        assert len(self.inputs) == len(self.targets)
        if self.provenance:
            assert len(self.inputs) == len(self.provenance)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        input_sample = self.inputs[idx]
        target_sample = self.targets[idx]
        
        input_tensor = torch.from_numpy(input_sample).float()
        target_tensor = torch.from_numpy(target_sample).float()
        
        if self.provenance:
            # 如果有來源資訊，也一併返回
            return input_tensor, target_tensor, self.provenance[idx]
        else:
            return input_tensor, target_tensor

class ARXPairDataset(Dataset):
    """
    ARX(1) pair dataset: each sample = (x_t, y_{t-1}, y_t).
    Uses provenance to reconstruct consecutive pairs within each file.
    Pairs can be shuffled (valid under teacher forcing).
    """
    def __init__(self, split='train', data_path=None):
        if data_path is None:
            data_path = paths.PROCESSED_DATA_DIR
        else:
            data_path = Path(data_path)

        file_path = data_path / f"{split}_final_data.pkl"
        if not file_path.exists():
            raise FileNotFoundError(f"Data not found at {file_path}. Run preproc first.")

        with open(file_path, 'rb') as f:
            data = pickle.load(f)

        self.inputs = data["mocap_normalized"]
        sxx_raw = data["radar_sxx_normalized"]
        self.targets = sxx_raw.squeeze(-1) if sxx_raw.ndim == 3 and sxx_raw.shape[2] == 1 else sxx_raw
        self.provenance = data.get("provenance", None)

        # Build consecutive pairs from provenance
        self.pairs = []  # [(curr_global_idx, prev_global_idx)]
        if self.provenance:
            from collections import defaultdict
            file_sequences = defaultdict(list)
            for global_idx, prov in enumerate(self.provenance):
                file_sequences[prov["filename"]].append(
                    (prov["original_idx"], global_idx)
                )
            for fname, items in file_sequences.items():
                items.sort(key=lambda x: x[0])
                for i in range(1, len(items)):
                    prev_orig, prev_global = items[i - 1]
                    curr_orig, curr_global = items[i]
                    if curr_orig == prev_orig + 1:
                        self.pairs.append((curr_global, prev_global))

        # Also store file-level sequence info for rollout
        self.file_sequences = {}
        if self.provenance:
            from collections import defaultdict
            tmp = defaultdict(list)
            for global_idx, prov in enumerate(self.provenance):
                tmp[prov["filename"]].append(
                    (prov["original_idx"], global_idx)
                )
            for fname, items in tmp.items():
                items.sort(key=lambda x: x[0])
                self.file_sequences[fname] = [g for _, g in items]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        curr_idx, prev_idx = self.pairs[idx]
        x_t = torch.from_numpy(self.inputs[curr_idx]).float()
        y_prev = torch.from_numpy(self.targets[prev_idx]).float()
        y_t = torch.from_numpy(self.targets[curr_idx]).float()
        return x_t, y_prev, y_t


class SxxFrameDataset(Dataset):
    """
    Dataset of individual Sxx frames for autoencoder training.
    Each sample is a single [256] normalized Sxx vector.
    """
    def __init__(self, split='train', data_path=None):
        if data_path is None:
            data_path = paths.PROCESSED_DATA_DIR
        else:
            data_path = Path(data_path)

        file_path = data_path / f"{split}_final_data.pkl"
        if not file_path.exists():
            raise FileNotFoundError(f"Data not found at {file_path}. Run preproc first.")

        with open(file_path, 'rb') as f:
            data = pickle.load(f)

        sxx_raw = data["radar_sxx_normalized"]
        if sxx_raw.ndim == 3 and sxx_raw.shape[2] == 1:
            sxx_raw = sxx_raw.squeeze(-1)
        self.targets = sxx_raw  # [S, 256]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return torch.from_numpy(self.targets[idx]).float()


class PhysicsResidualDataset(Dataset):
    """Dataset for hierarchical_v4 physics+residual training."""

    def __init__(self, split='train', data_path=None):
        if data_path is None:
            data_path = paths.PROCESSED_DATA_DIR
        else:
            data_path = Path(data_path)

        file_path = data_path / f"{split}_final_data.pkl"
        if not file_path.exists():
            raise FileNotFoundError(f"Processed data file not found at {file_path}. Please run the preprocessing script first.")

        with open(file_path, 'rb') as f:
            self.data = pickle.load(f)

        required_keys = [
            "mocap_local_normalized",
            "mocap_doppler_hz",
            "radar_sxx_normalized",
            "radar_sxx_mag",
        ]
        missing = [key for key in required_keys if key not in self.data]
        if missing:
            raise KeyError(
                f"hierarchical_v4-family requires preprocessed keys {missing}. Re-run preprocessing to generate them."
            )

        self.xyz_local = self.data["mocap_local_normalized"]
        doppler_hz = self.data["mocap_doppler_hz"]
        if doppler_hz.ndim == 4 and doppler_hz.shape[-1] == 1:
            doppler_hz = doppler_hz.squeeze(-1)
        self.doppler_hz = doppler_hz

        sxx_norm = self.data["radar_sxx_normalized"]
        if sxx_norm.ndim == 3 and sxx_norm.shape[2] == 1:
            sxx_norm = sxx_norm.squeeze(-1)
        self.sxx_norm = sxx_norm

        sxx_mag = self.data["radar_sxx_mag"]
        if sxx_mag.ndim == 3 and sxx_mag.shape[2] == 1:
            sxx_mag = sxx_mag.squeeze(-1)
        self.sxx_mag = sxx_mag

        self.provenance = self.data.get("provenance", None)
        assert len(self.xyz_local) == len(self.doppler_hz) == len(self.sxx_norm) == len(self.sxx_mag)
        if self.provenance:
            assert len(self.xyz_local) == len(self.provenance)

    def __len__(self):
        return len(self.xyz_local)

    def __getitem__(self, idx):
        inputs = {
            "xyz_local": torch.from_numpy(self.xyz_local[idx]).float(),
            "doppler_hz": torch.from_numpy(self.doppler_hz[idx]).float(),
        }
        targets = {
            "sxx_norm": torch.from_numpy(self.sxx_norm[idx]).float(),
            "sxx_mag": torch.from_numpy(self.sxx_mag[idx]).float(),
        }
        if self.provenance:
            return inputs, targets, self.provenance[idx]
        return inputs, targets


def load_meta(data_path=None):
    """加載並返回 meta.pkl 字典。"""
    # --- 修正點 2 ---
    if data_path is None:
        data_path = paths.PROCESSED_DATA_DIR
    else:
        data_path = Path(data_path)
    # -----------------
    meta_path = data_path / "meta.pkl"
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found at {meta_path}.")
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    return meta

def load_scalers(data_path=None):
    """加載並返回 scalers.pkl 字典。"""
    # --- 修正點 3 ---
    if data_path is None:
        data_path = paths.PROCESSED_DATA_DIR
    else:
        data_path = Path(data_path)
    # -----------------
    scalers_path = data_path / "scalers.pkl"
    if not scalers_path.exists():
        raise FileNotFoundError(f"Scalers file not found at {scalers_path}.")
    with open(scalers_path, 'rb') as f:
        scalers = pickle.load(f)
    return scalers

def create_dataloaders(batch_size, num_workers=4, data_path=None, model_type=None):
    """
    創建 train, test, random 的 DataLoader。
    這是 train.py 將會調用的主要函數。
    """
    if data_path is None:
        data_path = paths.PROCESSED_DATA_DIR
    else:
        data_path = Path(data_path)
        
    # 創建 Dataset 實例
    # Note: data files use 'eval' for test set and 'val' for validation
    DatasetClass = PhysicsResidualDataset if model_type in {"hierarchical_v4", "hierarchical_v4_2"} else MoCapRadarDataset
    train_dataset = DatasetClass(split='train', data_path=data_path)
    val_dataset = DatasetClass(split='val', data_path=data_path)
    test_dataset = DatasetClass(split='eval', data_path=data_path) 
    
    # 創建 DataLoader 實例
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )

    # 將所有 loader 放入一個字典中返回，方便管理
    dataloaders = {
        "train": train_loader,
        "val": val_loader,       # val 用於 early stopping
        "test": test_loader,     # test 用於最終評估 (使用 eval dataset)
    }

    return dataloaders
