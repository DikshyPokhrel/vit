#!/usr/bin/env python3
"""
FailSafeAI — Model Training Script
Trains UNet2D segmentation model on BraTS 2020 HDF5 slices using patient-level splitting.
"""

import os
import sys
import argparse
import torch
import torch.optim as optim

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.unet import UNet2D
from src.losses import CombinedLoss
from src.data.dataset import get_patient_split_loaders


def train_model(args):
    print("=" * 70)
    print("  FailSafeAI: Training 2D U-Net Segmentation Model")
    print("=" * 70)

    # 1. Resolve Dataset Paths dynamically
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = args.data_dir or os.path.join(root_dir, "Dataset", "BraTS2020_training_data", "content", "data")
    meta_path = args.meta_path or os.path.join(root_dir, "Dataset", "BraTS20 Training Metadata.csv")

    if not (os.path.isdir(data_dir) and os.path.isfile(meta_path)):
        # Check lowercase dataset/
        data_dir = os.path.join(root_dir, "dataset", "BraTS2020_training_data", "content", "data")
        meta_path = os.path.join(root_dir, "dataset", "BraTS20 Training Metadata.csv")

    if not (os.path.isdir(data_dir) and os.path.isfile(meta_path)):
        print(f"[ERROR] BraTS dataset not found at expected path: {data_dir}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Compute Device: {device}")
    print(f"[*] Loading dataset from: {data_dir}")

    # 2. Zero-Leakage Patient-Level Split Loaders
    train_loader, val_loader, _, split_info = get_patient_split_loaders(
        data_dir=data_dir,
        metadata_path=meta_path,
        batch_size=args.batch_size,
        tumor_only=True,
        target_size=(args.img_size, args.img_size),
    )
    print(f"[*] Split summary: {len(split_info['train_volumes'])} Train patients ({split_info['train_samples']} slices), {len(split_info['val_volumes'])} Val patients ({split_info['val_samples']} slices)")

    # 3. Model, Loss, Optimizer
    model = UNet2D(in_channels=2, num_classes=4).to(device)
    criterion = CombinedLoss(dice_weight=0.5, ce_weight=0.5)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    best_val_loss = float("inf")
    os.makedirs(os.path.dirname(args.output_checkpoint), exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_train_loss = 0.0
        train_batches = 0

        for batch_idx, (imgs, target_idx, target_onehot) in enumerate(train_loader):
            if args.max_batches and batch_idx >= args.max_batches:
                break

            imgs = imgs.to(device)
            target_idx = target_idx.to(device)
            target_onehot = target_onehot.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, target_idx, target_onehot)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item()
            train_batches += 1

        avg_train_loss = running_train_loss / max(1, train_batches)

        # Validation phase
        model.eval()
        running_val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch_idx, (imgs, target_idx, target_onehot) in enumerate(val_loader):
                if args.max_batches and batch_idx >= args.max_batches:
                    break
                imgs = imgs.to(device)
                target_idx = target_idx.to(device)
                target_onehot = target_onehot.to(device)

                logits = model(imgs)
                val_loss = criterion(logits, target_idx, target_onehot)
                running_val_loss += val_loss.item()
                val_batches += 1

        avg_val_loss = running_val_loss / max(1, val_batches)
        print(f"Epoch [{epoch}/{args.epochs}] -> Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), args.output_checkpoint)
            print(f"  [+] Saved new best model checkpoint to {args.output_checkpoint}")

    print("\n[SUCCESS] Training run complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FailSafeAI 2D U-Net")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--img-size", type=int, default=128, help="Target spatial slice size")
    parser.add_argument("--max-batches", type=int, default=None, help="Optional batch limit for smoke tests")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to BraTS H5 data directory")
    parser.add_argument("--meta-path", type=str, default=None, help="Path to BraTS metadata CSV")
    parser.add_argument(
        "--output-checkpoint",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "checkpoints", "baseline_unet_checkpoint.pt"),
        help="Path to save trained weights",
    )
    args = parser.parse_args()
    train_model(args)
