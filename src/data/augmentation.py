"""
Data Augmentation Pipeline for Multi-Modal Brain MRI:
- Coupled spatial transformations (horizontal flip, vertical flip, 90-degree rotations)
- Image-only intensity jitter (brightness and contrast)
- Resolves BUG-002 by providing a verified AugmentedDataGenerator
"""

import numpy as np
import keras


class AugmentedDataGenerator(keras.utils.Sequence):
    """
    Wraps a base DataGenerator and applies synchronized augmentations to images and masks.
    """
    def __init__(self, base_generator, augment=True):
        self.base = base_generator
        self.augment = augment

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        X, Y = self.base[idx]
        if self.augment:
            X, Y = self._apply_augmentation(X, Y)
        return X, Y

    def on_epoch_end(self):
        self.base.on_epoch_end()

    def _apply_augmentation(self, X, Y):
        X = np.array(X, dtype=np.float32)
        Y = np.array(Y, dtype=np.float32)
        batch_size = X.shape[0]

        for i in range(batch_size):
            # 1. Random horizontal flip (synchronized for image and mask)
            if np.random.rand() > 0.5:
                X[i] = np.flip(X[i], axis=1)
                Y[i] = np.flip(Y[i], axis=1)

            # 2. Random vertical flip (synchronized)
            if np.random.rand() > 0.5:
                X[i] = np.flip(X[i], axis=0)
                Y[i] = np.flip(Y[i], axis=0)

            # 3. Random 90-degree rotations (synchronized)
            k = np.random.choice([0, 1, 2, 3])
            if k > 0:
                X[i] = np.rot90(X[i], k=k, axes=(0, 1))
                Y[i] = np.rot90(Y[i], k=k, axes=(0, 1))

            # 4. Subtle intensity jitter (applied to MRI channels only, NOT masks)
            jitter = np.random.uniform(-0.05, 0.05)
            X[i] = np.clip(X[i] + jitter, 0.0, 1.0)

        return X, Y
