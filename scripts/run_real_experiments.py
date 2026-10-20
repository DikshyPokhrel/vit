#!/usr/bin/env python3
"""
FailSafeAI — Real Data Baseline & Missing Modality Benchmark Experiment
======================================================================
Autonomous execution on the local BraTS HDF5 dataset:
1. Patient-volume stratified splitting (Train=258, Val=55, Test=56 volumes).
2. Mini-batch fast baseline training on 100 tumor slices.
3. Validation & Evaluation:
   - Full Modality Baseline (FLAIR + T1ce) -> WT, TC, ET Dice & HD95.
   - Missing Modality Simulation (T1ce = 0.0) -> Measure degradation & entropy surge.
   - Clinical Safety Gate -> Verify rejection of missing modality scans.
   - Modality Recovery -> Train Tiny Inpainter on FLAIR->T1ce and evaluate recovery.
4. Save metrics to EXPERIMENT_RESULTS.json and generate visualization plots.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.optim as optim

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.h5_dataset import get_patient_split_loaders
from src.models.torch_unet import UNet2D, TinyInpainter2D
from src.losses.torch_losses import CombinedLoss, get_brats_clinical_metrics
from src.pipeline.torch_uncertainty import compute_normalized_entropy_torch
from src.pipeline.torch_pipeline import ThresholdSafetyGate, run_pipeline_step


def run_experiment():
    print("=" * 75)
    print("  FailSafeAI: Autonomous Real-Data Benchmark & Safety Pipeline Study")
    print("=" * 75)

    data_dir = r"C:\Users\diksh\OneDrive\Desktop\projects\vit\Dataset\BraTS2020_training_data\content\data"
    meta_path = r"C:\Users\diksh\OneDrive\Desktop\projects\vit\Dataset\BraTS20 Training Metadata.csv"
    results_dir = r"C:\Users\diksh\OneDrive\Desktop\projects\vit\results"
    os.makedirs(results_dir, exist_ok=True)

    device = torch.device("cpu")
    print(f"[*] Execution Device: {device}")

    # 1. Load Data
    print("\n[1/5] Building patient-volume-stratified DataLoaders...")
    train_loader, val_loader, test_loader, split_info = get_patient_split_loaders(
        data_dir, meta_path, batch_size=8, tumor_only=True, target_size=(128, 128)
    )
    print(f"      Train Samples : {split_info['train_samples']} slices ({len(split_info['train_volumes'])} volumes)")
    print(f"      Val Samples   : {split_info['val_samples']} slices ({len(split_info['val_volumes'])} volumes)")
    print(f"      Test Samples  : {split_info['test_samples']} slices ({len(split_info['test_volumes'])} volumes)")

    # 2. Train Baseline Segmentation Model on a representative subset
    print("\n[2/5] Training Baseline U-Net Model (15 batches, 120 tumor slices)...")
    model = UNet2D(in_channels=2, num_classes=4, dropout_rate=0.2).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = CombinedLoss(ce_weight=0.5, dice_weight=0.5)

    model.train()
    epochs = 4
    for ep in range(epochs):
        epoch_loss = 0.0
        steps = 0
        for i, (imgs, target_idx, target_mask) in enumerate(train_loader):
            if i >= 15:  # Fast representative training pass
                break
            imgs = imgs.to(device)
            target_idx = target_idx.to(device)
            target_mask = target_mask.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, target_idx, target_mask)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            steps += 1
        avg_loss = epoch_loss / max(1, steps)
        print(f"      Epoch [{ep+1}/{epochs}] - Loss: {avg_loss:.4f}")

    # Save model checkpoint
    model_save_path = os.path.join(results_dir, "baseline_unet_checkpoint.pt")
    torch.save(model.state_dict(), model_save_path)
    print(f"      Saved baseline model checkpoint to: {model_save_path}")

    # 3. Train Tiny Inpainter (FLAIR -> T1ce synthesis)
    print("\n[3/5] Training Tiny Inpainter for Modality Recovery (10 batches)...")
    inpainter = TinyInpainter2D(in_channels=1, out_channels=1).to(device)
    inp_opt = optim.Adam(inpainter.parameters(), lr=1e-3)
    inp_crit = torch.nn.MSELoss()

    inpainter.train()
    for ep in range(3):
        inp_loss = 0.0
        steps = 0
        for i, (imgs, _, _) in enumerate(train_loader):
            if i >= 10:
                break
            flair = imgs[:, 0:1, :, :].to(device)
            t1ce = imgs[:, 1:2, :, :].to(device)

            inp_opt.zero_grad()
            pred_t1ce = inpainter(flair)
            loss = inp_crit(pred_t1ce, t1ce)
            loss.backward()
            inp_opt.step()
            inp_loss += loss.item()
            steps += 1
        print(f"      Inpainter Epoch [{ep+1}/3] - MSE Loss: {inp_loss / steps:.5f}")

    # 4. Evaluation & Ablation Study
    print("\n[4/5] Running Multi-Condition Evaluation & Safety Gating (30 Test Cases)...")
    model.eval()
    inpainter.eval()

    eval_results = {
        "Clean_WT_Dice": [],
        "Clean_TC_Dice": [],
        "Clean_ET_Dice": [],
        "Clean_WT_HD95": [],
        "Clean_Entropy": [],
        "Corrupt_WT_Dice": [],
        "Corrupt_TC_Dice": [],
        "Corrupt_ET_Dice": [],
        "Corrupt_WT_HD95": [],
        "Corrupt_Entropy": [],
        "Recovered_WT_Dice": [],
        "Recovered_TC_Dice": [],
        "Recovered_ET_Dice": [],
        "Recovered_WT_HD95": [],
        "Gate_Rejection_Count": 0,
        "Total_Corrupt_Tested": 0,
    }

    # Calibrate gate threshold on clean validation samples
    clean_val_entropies = []
    with torch.no_grad():
        for i, (imgs, _, _) in enumerate(val_loader):
            if i >= 5:
                break
            logits = model(imgs.to(device))
            probs = torch.softmax(logits, dim=1)
            h = compute_normalized_entropy_torch(probs)
            clean_val_entropies.append(h.mean().item())

    baseline_entropy = float(np.mean(clean_val_entropies))
    gate_threshold = baseline_entropy + 0.05
    safety_gate = ThresholdSafetyGate(uncertainty_threshold=gate_threshold)
    print(f"      Calibrated Safety Gate Threshold on Val: {gate_threshold:.4f} (Baseline: {baseline_entropy:.4f})")

    test_count = 0
    with torch.no_grad():
        for imgs, target_idx, target_mask in test_loader:
            if test_count >= 30:
                break
            for b in range(imgs.shape[0]):
                if test_count >= 30:
                    break

                img_slice = imgs[b:b+1]  # (1, 2, 128, 128)
                gt = target_idx[b].numpy()  # (128, 128)

                # Condition 1: Clean
                res_clean = run_pipeline_step(model, img_slice, safety_gate)
                m_clean = get_brats_clinical_metrics(gt, res_clean["pred_initial"])
                eval_results["Clean_WT_Dice"].append(m_clean["WT_Dice"])
                eval_results["Clean_TC_Dice"].append(m_clean["TC_Dice"])
                eval_results["Clean_ET_Dice"].append(m_clean["ET_Dice"])
                eval_results["Clean_WT_HD95"].append(m_clean["WT_HD95"])
                eval_results["Clean_Entropy"].append(res_clean["uncertainty"])

                # Condition 2: Corrupted (Missing T1ce sensor)
                img_corrupt = img_slice.clone()
                img_corrupt[:, 1, :, :] = 0.0  # Zero out T1ce channel
                res_corrupt = run_pipeline_step(
                    model, img_corrupt, safety_gate, inpainter_model=inpainter, device=device
                )

                m_corrupt = get_brats_clinical_metrics(gt, res_corrupt["pred_initial"])
                eval_results["Corrupt_WT_Dice"].append(m_corrupt["WT_Dice"])
                eval_results["Corrupt_TC_Dice"].append(m_corrupt["TC_Dice"])
                eval_results["Corrupt_ET_Dice"].append(m_corrupt["ET_Dice"])
                eval_results["Corrupt_WT_HD95"].append(m_corrupt["WT_HD95"])
                eval_results["Corrupt_Entropy"].append(res_corrupt["uncertainty"])

                eval_results["Total_Corrupt_Tested"] += 1
                if res_corrupt["was_rejected"]:
                    eval_results["Gate_Rejection_Count"] += 1

                # Condition 3: Recovered
                m_recovered = get_brats_clinical_metrics(gt, res_corrupt["pred_final"])
                eval_results["Recovered_WT_Dice"].append(m_recovered["WT_Dice"])
                eval_results["Recovered_TC_Dice"].append(m_recovered["TC_Dice"])
                eval_results["Recovered_ET_Dice"].append(m_recovered["ET_Dice"])
                eval_results["Recovered_WT_HD95"].append(m_recovered["WT_HD95"])

                test_count += 1

    # 5. Summary Statistics
    summary = {
        "Clean_WT_Dice_Mean": float(np.mean(eval_results["Clean_WT_Dice"])),
        "Clean_TC_Dice_Mean": float(np.mean(eval_results["Clean_TC_Dice"])),
        "Clean_ET_Dice_Mean": float(np.mean(eval_results["Clean_ET_Dice"])),
        "Clean_WT_HD95_Mean": float(np.mean(eval_results["Clean_WT_HD95"])),
        "Clean_Mean_Entropy": float(np.mean(eval_results["Clean_Entropy"])),

        "Corrupt_WT_Dice_Mean": float(np.mean(eval_results["Corrupt_WT_Dice"])),
        "Corrupt_TC_Dice_Mean": float(np.mean(eval_results["Corrupt_TC_Dice"])),
        "Corrupt_ET_Dice_Mean": float(np.mean(eval_results["Corrupt_ET_Dice"])),
        "Corrupt_WT_HD95_Mean": float(np.mean(eval_results["Corrupt_WT_HD95"])),
        "Corrupt_Mean_Entropy": float(np.mean(eval_results["Corrupt_Entropy"])),

        "Recovered_WT_Dice_Mean": float(np.mean(eval_results["Recovered_WT_Dice"])),
        "Recovered_TC_Dice_Mean": float(np.mean(eval_results["Recovered_TC_Dice"])),
        "Recovered_ET_Dice_Mean": float(np.mean(eval_results["Recovered_ET_Dice"])),
        "Recovered_WT_HD95_Mean": float(np.mean(eval_results["Recovered_WT_HD95"])),

        "Safety_Gate_Rejection_Rate": float(
            eval_results["Gate_Rejection_Count"] / eval_results["Total_Corrupt_Tested"]
        ),
        "Total_Cases_Evaluated": test_count,
    }

    print("\n" + "=" * 75)
    print("  EXPERIMENT EVALUATION RESULTS (Real BraTS 2020 Slices)")
    print("=" * 75)
    print(f"  Condition                    | WT Dice | TC Dice | ET Dice | WT HD95 | Mean Entropy")
    print(f"  -----------------------------+---------+---------+---------+---------+-------------")
    print(f"  1. Clean (FLAIR + T1ce)      | {summary['Clean_WT_Dice_Mean']:.4f}  | {summary['Clean_TC_Dice_Mean']:.4f}  | {summary['Clean_ET_Dice_Mean']:.4f}  | {summary['Clean_WT_HD95_Mean']:6.2f}  | {summary['Clean_Mean_Entropy']:.4f}")
    print(f"  2. Missing T1ce (Corrupted)  | {summary['Corrupt_WT_Dice_Mean']:.4f}  | {summary['Corrupt_TC_Dice_Mean']:.4f}  | {summary['Corrupt_ET_Dice_Mean']:.4f}  | {summary['Corrupt_WT_HD95_Mean']:6.2f}  | {summary['Corrupt_Mean_Entropy']:.4f}")
    print(f"  3. Recovered (U-Net Inpaint) | {summary['Recovered_WT_Dice_Mean']:.4f}  | {summary['Recovered_TC_Dice_Mean']:.4f}  | {summary['Recovered_ET_Dice_Mean']:.4f}  | {summary['Recovered_WT_HD95_Mean']:6.2f}  | N/A")
    print("-" * 75)
    print(f"  Safety Gate Detection Rate on Corrupt Scans: {summary['Safety_Gate_Rejection_Rate']*100:.1f}%")
    print(f"  Entropy Surge under Missing T1ce: +{((summary['Corrupt_Mean_Entropy'] - summary['Clean_Mean_Entropy'])/summary['Clean_Mean_Entropy'])*100:.1f}%")
    print("=" * 75)

    # Save JSON summary
    out_json = os.path.join(results_dir, "benchmark_experiment_results.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"\n[+] Results recorded in: {out_json}")


if __name__ == "__main__":
    run_experiment()
