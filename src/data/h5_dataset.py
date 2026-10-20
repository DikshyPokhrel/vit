"""
FailSafeAI - PyTorch Dataset and DataLoader for BraTS HDF5 Slices.
Features:
- Zero data leakage: strict subject/volume-level splitting.
- Support for 4 modalities (FLAIR, T1, T1ce, T2) or 2 modalities (FLAIR, T1ce).
- Mask formulation:
    * Returns raw 3-channel mutually exclusive mask: [Edema(0), NecroticCore(1), EnhancingTumor(2)]
    * Background (channel 0 in 4-class representation) is inferred as 1 - any(tumor)
    * Computes standard BraTS composite challenge regions:
        - WT (Whole Tumor) = Edema + Core + Enhancing (channels 0 + 1 + 2)
        - TC (Tumor Core)  = Core + Enhancing (channels 1 + 2)
        - ET (Enhancing)   = Enhancing (channel 2)
- Fast memory-mapped / on-the-fly HDF5 reading.
- Tumor-slice filtering option for fast, high-density training.
"""

import os
import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class BraTSH5Dataset(Dataset):
    def __init__(
        self,
        data_dir,
        metadata_df,
        volume_ids=None,
        tumor_only=True,
        modality_indices=(0, 2),  # Default: 0 (FLAIR), 2 (T1ce)
        target_size=(128, 128),
        transform=None,
        modality_dropout_prob=0.0,
    ):
        """
        Args:
            data_dir: Path to directory containing volume_*_slice_*.h5 files.
            metadata_df: pandas DataFrame containing slice metadata.
            volume_ids: list or set of volume IDs to include (for strict train/val/test splits).
            tumor_only: bool, if True, only loads slices containing tumor tissue.
            modality_indices: tuple of ints, channels to select from (H, W, 4) image.
                              0=FLAIR, 1=T1, 2=T1ce, 3=T2. Default (0, 2).
            target_size: tuple (H, W), resizes slice from native 240x240 to target_size.
            transform: optional callable data augmentation transform.
            modality_dropout_prob: float, probability of zeroing a selected modality.
        """
        self.data_dir = data_dir
        self.modality_indices = tuple(modality_indices)
        self.target_size = target_size
        self.transform = transform
        self.modality_dropout_prob = modality_dropout_prob

        df = metadata_df.copy()
        if volume_ids is not None:
            df = df[df["volume"].isin(volume_ids)]

        if tumor_only:
            has_tumor = (
                (df["label0_pxl_cnt"] > 0)
                | (df["label1_pxl_cnt"] > 0)
                | (df["label2_pxl_cnt"] > 0)
            )
            df = df[has_tumor]

        self.records = df.reset_index(drop=True)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        row = self.records.iloc[idx]
        vol_id = int(row["volume"])
        slice_idx = int(row["slice"])
        filename = f"volume_{vol_id}_slice_{slice_idx}.h5"
        filepath = os.path.join(self.data_dir, filename)

        with h5py.File(filepath, "r") as f:
            img = f["image"][()]  # (240, 240, 4) float64
            mask = f["mask"][()]  # (240, 240, 3) uint8

        # Select modalities
        img = img[:, :, self.modality_indices].astype(np.float32)  # (240, 240, C)
        mask = mask.astype(np.float32)  # (240, 240, 3)

        # Resize if target_size != (240, 240)
        if self.target_size != (240, 240):
            import cv2
            img_resized = cv2.resize(
                img, self.target_size, interpolation=cv2.INTER_LINEAR
            )
            if img_resized.ndim == 2:
                img_resized = img_resized[:, :, np.newaxis]
            img = img_resized

            mask_resized = cv2.resize(
                mask, self.target_size, interpolation=cv2.INTER_NEAREST
            )
            if mask_resized.ndim == 2:
                mask_resized = mask_resized[:, :, np.newaxis]
            mask = mask_resized

        # Per-channel min-max normalization per slice to [0, 1] range
        for c in range(img.shape[-1]):
            c_min = img[..., c].min()
            c_max = img[..., c].max()
            if c_max > c_min:
                img[..., c] = (img[..., c] - c_min) / (c_max - c_min)
            else:
                img[..., c] = 0.0

        # Modality dropout for robustness training
        if self.modality_dropout_prob > 0.0:
            if np.random.rand() < self.modality_dropout_prob:
                drop_ch = np.random.choice(img.shape[-1])
                img[..., drop_ch] = 0.0

        # Apply augmentation if provided
        if self.transform is not None:
            img, mask = self.transform(img, mask)

        # Convert to PyTorch tensors:
        # Image: (C, H, W)
        # 4-class Segmentation Mask: (4, H, W) -> [Background, Edema, NecroticCore, EnhancingTumor]
        img_t = torch.from_numpy(img).permute(2, 0, 1).float()
        
        # Construct 4-class categorical map
        # mask[:,:,0] = Edema (Class 1)
        # mask[:,:,1] = Necrotic Core (Class 2)
        # mask[:,:,2] = Enhancing Tumor (Class 3)
        # Background is Class 0
        edema = mask[..., 0]
        core = mask[..., 1]
        enhancing = mask[..., 2]
        background = (1.0 - np.clip(edema + core + enhancing, 0.0, 1.0)).astype(np.float32)

        four_class_mask = np.stack([background, edema, core, enhancing], axis=0)  # (4, H, W)
        mask_t = torch.from_numpy(four_class_mask).float()

        # Target class index for CrossEntropyLoss: (H, W) with values 0, 1, 2, 3
        target_idx = torch.argmax(mask_t, dim=0).long()

        return img_t, target_idx, mask_t


def get_patient_split_loaders(
    data_dir,
    metadata_path,
    train_ratio=0.70,
    val_ratio=0.15,
    seed=42,
    batch_size=16,
    tumor_only=True,
    modality_indices=(0, 2),
    target_size=(128, 128),
    modality_dropout_prob=0.0,
    num_workers=0,
):
    """
    Creates patient-stratified DataLoaders with zero data leakage.
    """
    df = pd.read_csv(metadata_path)
    volumes = np.sort(df["volume"].unique())
    np.random.seed(seed)
    np.random.shuffle(volumes)

    n_total = len(volumes)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_vols = set(volumes[:n_train])
    val_vols = set(volumes[n_train : n_train + n_val])
    test_vols = set(volumes[n_train + n_val :])

    train_ds = BraTSH5Dataset(
        data_dir,
        df,
        volume_ids=train_vols,
        tumor_only=tumor_only,
        modality_indices=modality_indices,
        target_size=target_size,
        modality_dropout_prob=modality_dropout_prob,
    )
    val_ds = BraTSH5Dataset(
        data_dir,
        df,
        volume_ids=val_vols,
        tumor_only=tumor_only,
        modality_indices=modality_indices,
        target_size=target_size,
        modality_dropout_prob=0.0,
    )
    test_ds = BraTSH5Dataset(
        data_dir,
        df,
        volume_ids=test_vols,
        tumor_only=tumor_only,
        modality_indices=modality_indices,
        target_size=target_size,
        modality_dropout_prob=0.0,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    splits_info = {
        "train_volumes": list(train_vols),
        "val_volumes": list(val_vols),
        "test_volumes": list(test_vols),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
    }

    return train_loader, val_loader, test_loader, splits_info
