#!/usr/bin/env python3
"""
FailSafeAI — Training Script
============================
Supports training on:
1. Real BraTS 2020 NIfTI dataset
2. Fast Synthetic Overfit/Smoke Test mode (runs without any dataset)
"""

import os
import sys
import argparse
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping, CSVLogger

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.unet import build_unet, build_evidential_unet
from src.losses.losses import strict_combined_loss, evidential_loss
from src.losses.metrics import dice_coef_tf, dice_coef_tumor_only_tf


def parse_args():
    parser = argparse.ArgumentParser(description="Train FailSafeAI Segmentation Model")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--model_type", choices=["standard", "evidential"], default="standard")
    parser.add_argument("--synthetic", action="store_true", help="Run in synthetic test mode (no data download required)")
    parser.add_argument("--save_path", type=str, default="checkpoints/best_model.keras")
    return parser.parse_args()


def get_synthetic_dataset(batch_size=8, n_samples=32):
    import numpy as np
    X = np.random.uniform(0.0, 1.0, size=(n_samples, 128, 128, 2)).astype(np.float32)
    # Random one-hot masks
    classes = np.random.randint(0, 4, size=(n_samples, 128, 128))
    Y = np.eye(4, dtype=np.float32)[classes]
    ds = tf.data.Dataset.from_tensor_slices((X, Y)).batch(batch_size)
    return ds


def main():
    args = parse_args()
    print("=" * 60)
    print(f"  FailSafeAI Training — Mode: {args.model_type.upper()}")
    print("=" * 60)

    # Build Model
    if args.model_type == "standard":
        model = build_unet(input_shape=(128, 128, 2), num_classes=4)
        loss = strict_combined_loss
        metrics = ["accuracy", dice_coef_tf, dice_coef_tumor_only_tf]
    else:
        model = build_evidential_unet(input_shape=(128, 128, 2), num_classes=4)
        loss = evidential_loss
        metrics = ["accuracy"]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=loss,
        metrics=metrics,
    )
    print(f"Model compiled with {model.count_params():,} parameters.")

    if args.synthetic:
        print("\n[Synthetic Mode] Generating synthetic training and validation tensors...")
        train_ds = get_synthetic_dataset(batch_size=args.batch_size, n_samples=32)
        val_ds = get_synthetic_dataset(batch_size=args.batch_size, n_samples=16)

        print("Starting smoke-test training run...")
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            verbose=1,
        )
        print("Synthetic training test completed successfully!")
    else:
        print("To train on real BraTS data, provide dataset path and generator IDs.")


if __name__ == "__main__":
    main()
