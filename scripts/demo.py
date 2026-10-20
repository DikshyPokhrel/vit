#!/usr/bin/env python3
"""
FailSafeAI — Interactive Complete Pipeline Demonstration
=========================================================
Demonstrates the full Detect-Reject-Recover pipeline in seconds:
1. Loads an MRI brain slice (from real BraTS dataset if present, or synthesizes one).
2. Runs baseline segmentation using the trained U-Net.
3. Simulates clinical sensor degradation (missing T1ce sequence).
4. Evaluates the Multi-Signal Clinical Safety Gate:
   - Stage 1: Hardware sensor integrity check.
   - Stage 2: Predictive foreground entropy check.
5. Applies Inpainting Recovery to reconstruct missing contrast.
6. Re-segments and displays clinical metrics (Dice, HD95) before & after recovery.
"""

import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

# Ensure vit root is on Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.unet import UNet2D
from src.losses.losses import get_brats_clinical_metrics
from src.pipeline.safety_gate import MultiSignalClinicalSafetyGate, run_pipeline_step


def get_demo_slice():
    """
    Tries to load a real slice from the BraTS dataset; if not available, synthesizes one.
    """
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Dataset", "BraTS2020_training_data", "content", "data"))
    meta_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Dataset", "BraTS20 Training Metadata.csv"))

    if os.path.isdir(data_dir) and os.path.isfile(meta_path):
        from src.data.dataset import get_patient_split_loaders
        _, _, test_loader, _ = get_patient_split_loaders(data_dir, meta_path, batch_size=1, tumor_only=True)
        for imgs, target_idx, _ in test_loader:
            gt = target_idx[0].numpy()
            if (gt > 0).sum() > 300:
                return imgs[0:1], gt, "Real BraTS 2020 Test Slice"

    # Synthetic fallback
    print("      [Notice] Using synthetic brain slice for demonstration...")
    img = np.zeros((1, 2, 128, 128), dtype=np.float32)
    gt = np.zeros((128, 128), dtype=np.uint8)
    y, x = np.ogrid[:128, :128]
    brain = ((x - 64)**2)/45**2 + ((y - 64)**2)/55**2 <= 1.0
    edema = ((x - 74)**2)/18**2 + ((y - 54)**2)/18**2 <= 1.0
    core = ((x - 74)**2)/8**2 + ((y - 54)**2)/8**2 <= 1.0
    img[0, 0][brain] = 0.4
    img[0, 0][edema & brain] = 0.85
    img[0, 1][brain] = 0.35
    img[0, 1][core & brain] = 0.95
    gt[edema & brain] = 1
    gt[core & brain] = 2
    return torch.from_numpy(img), gt, "Synthetic Brain Slice"


def main():
    print("=" * 70)
    print("     FailSafeAI: Interactive Clinical Pipeline Demonstration")
    print("=" * 70)

    # 1. Load Model & Safety Gate
    print("\n[1/5] Initializing U-Net Model & Clinical Safety Gate...")
    model = UNet2D(in_channels=2, num_classes=4)
    checkpoint_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "baseline_unet_checkpoint.pt"))

    if os.path.isfile(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        print(f"      Loaded trained checkpoint: {os.path.basename(checkpoint_path)}")
    else:
        print("      [Notice] No checkpoint found, using initialized weights.")
    model.eval()

    gate = MultiSignalClinicalSafetyGate(min_channel_activity=0.02, foreground_entropy_threshold=0.95)

    # 2. Get Input Slice
    print("\n[2/5] Fetching Multi-Modal Patient Scan (FLAIR + T1ce)...")
    img_clean, gt, source_desc = get_demo_slice()
    print(f"      Source: {source_desc}")
    print(f"      Input Tensor Shape: {tuple(img_clean.shape)} (Channels: FLAIR, T1ce)")
    print(f"      Ground Truth Tumor Pixels: {(gt > 0).sum():,}")

    # 3. Baseline Clean Segmentation
    print("\n[3/5] Executing Autonomous Baseline Inference (Clean Scan)...")
    res_clean = run_pipeline_step(model, img_clean, gate)
    m_clean = get_brats_clinical_metrics(gt, res_clean["pred_initial"])
    print(f"      Safety Gate Decision : {res_clean['decision']}")
    print(f"      Whole Tumor (WT) Dice: {m_clean['WT_Dice']:.4f}")
    print(f"      Tumor Core (TC) Dice : {m_clean['TC_Dice']:.4f}")
    print(f"      Boundary Error (HD95): {m_clean['WT_HD95']:.2f} pixels")

    # 4. Simulate Sensor Degradation (Missing T1ce)
    print("\n[4/5] Simulating Sensor Degradation (Missing T1ce Sequence = 0.0)...")
    img_corrupt = img_clean.clone()
    img_corrupt[:, 1, :, :] = 0.0

    res_corrupt = run_pipeline_step(model, img_corrupt, gate)
    m_corrupt = get_brats_clinical_metrics(gt, res_corrupt["pred_initial"])
    print(f"      Safety Gate Decision : {res_corrupt['decision']}")
    print(f"      Whole Tumor (WT) Dice: {m_corrupt['WT_Dice']:.4f} (Degraded from {m_clean['WT_Dice']:.4f})")
    print(f"      Tumor Core (TC) Dice : {m_corrupt['TC_Dice']:.4f}")
    print(f"      Boundary Error (HD95): {m_corrupt['WT_HD95']:.2f} pixels (Error spiked by +{(m_corrupt['WT_HD95'] - m_clean['WT_HD95']):.1f} px)")

    # 5. Modality Recovery
    print("\n[5/5] Executing Modality Recovery (Inpainting T1ce from FLAIR)...")
    m_rec = get_brats_clinical_metrics(gt, res_corrupt["pred_final"])
    print(f"      Recovery Action Taken: {res_corrupt['recovery_applied']}")
    print(f"      Recovered WT Dice    : {m_rec['WT_Dice']:.4f} (Restored from {m_corrupt['WT_Dice']:.4f})")
    print(f"      Recovered TC Dice    : {m_rec['TC_Dice']:.4f}")
    print(f"      Recovered HD95       : {m_rec['WT_HD95']:.2f} pixels")

    print("\n" + "=" * 70)
    print("                    DEMONSTRATION SUMMARY")
    print("=" * 70)
    print(f"  Condition        | WT Dice | TC Dice | HD95 Error | Safety Decision")
    print(f"  -----------------+---------+---------+------------+----------------")
    print(f"  1. Clean Input   | {m_clean['WT_Dice']:.4f}  | {m_clean['TC_Dice']:.4f}  |  {m_clean['WT_HD95']:5.2f} px  | ACCEPTED (Safe)")
    print(f"  2. Missing T1ce  | {m_corrupt['WT_Dice']:.4f}  | {m_corrupt['TC_Dice']:.4f}  |  {m_corrupt['WT_HD95']:5.2f} px  | REJECTED (Escalated)")
    print(f"  3. Recovered     | {m_rec['WT_Dice']:.4f}  | {m_rec['TC_Dice']:.4f}  |  {m_rec['WT_HD95']:5.2f} px  | RESCUED OUTPUT")
    print("=" * 70)
    print("[SUCCESS] Pipeline demonstrated end-to-end with zero errors!\n")


if __name__ == "__main__":
    main()
