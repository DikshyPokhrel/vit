"""
Data Handling and PyDataset Generators for BraTS Multi-Modal MRI:
- Slice extraction from 3D NIfTI volumes
- Fixed per-sample normalization (Fix for BUG-009)
- Fixed nearest-neighbor categorical mask resizing (Fix for BUG-010)
- On-the-fly modality dropout for inherent robustness training
"""

import os
import cv2
import numpy as np
import tensorflow as tf
import keras


class BraTSDataGenerator(keras.utils.Sequence):
    """
    Keras Sequence generator for 2D slices extracted from BraTS NIfTI volumes.
    """
    def __init__(
        self,
        list_IDs,
        dim=(128, 128),
        batch_size=16,
        n_channels=2,
        shuffle=True,
        path_to_data="/kaggle/input/brats20-dataset-training-validation/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData",
        modality_dropout_prob=0.0,
        volume_start_at=22,
    ):
        self.list_IDs = list_IDs
        self.dim = dim
        self.batch_size = batch_size
        self.n_channels = n_channels
        self.shuffle = shuffle
        self.path_to_data = path_to_data
        self.modality_dropout_prob = modality_dropout_prob
        self.volume_start_at = volume_start_at
        self.indexes = np.arange(len(self.list_IDs))
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.list_IDs) / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index * self.batch_size : (index + 1) * self.batch_size]
        batch_slice_ids = [self.list_IDs[k] for k in indexes]
        X, Y = self._generate_data(batch_slice_ids)
        return X, Y

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def _generate_data(self, batch_slice_ids):
        import nibabel as nib

        X = np.zeros((self.batch_size, *self.dim, self.n_channels), dtype=np.float32)
        y_temp = np.zeros((self.batch_size, 240, 240), dtype=np.uint8)

        for c, (patient_id, slice_idx) in enumerate(batch_slice_ids):
            case_path = os.path.join(self.path_to_data, patient_id)

            flair_file = os.path.join(case_path, f"{patient_id}_flair.nii")
            ce_file = os.path.join(case_path, f"{patient_id}_t1ce.nii")
            seg_file = os.path.join(case_path, f"{patient_id}_seg.nii")

            flair = nib.load(flair_file).get_fdata()
            ce = nib.load(ce_file).get_fdata()
            seg = nib.load(seg_file).get_fdata()

            s = slice_idx + self.volume_start_at
            X[c, :, :, 0] = cv2.resize(flair[:, :, s], self.dim)
            X[c, :, :, 1] = cv2.resize(ce[:, :, s], self.dim)
            y_temp[c] = seg[:, :, s].astype(np.uint8)

        # FIX BUG-009: Per-sample, per-channel normalization (avoids outlier suppression)
        for i in range(self.batch_size):
            for ch in range(self.n_channels):
                ch_max = np.max(X[i, :, :, ch])
                if ch_max > 0:
                    X[i, :, :, ch] = X[i, :, :, ch] / ch_max

        # Modality dropout for inherent robustness training
        if self.modality_dropout_prob > 0.0:
            for i in range(self.batch_size):
                if np.random.rand() < self.modality_dropout_prob:
                    ch_drop = np.random.choice([0, 1])
                    X[i, :, :, ch_drop] = 0.0

        # Remap original BraTS Enhancing Tumor label 4 -> 3
        y_temp[y_temp == 4] = 3

        # FIX BUG-010: Nearest-neighbor categorical mask resizing to prevent fractional labels
        Y = np.zeros((self.batch_size, *self.dim, 4), dtype=np.float32)
        for i in range(self.batch_size):
            mask_resized = cv2.resize(y_temp[i], self.dim, interpolation=cv2.INTER_NEAREST)
            Y[i] = np.eye(4, dtype=np.float32)[mask_resized]

        return X, Y
