#!/usr/bin/env python3
"""
FailSafeAI — Complete Multi-Condition Benchmark & Scientific Artifact Generator
=================================================================================
Executes real evaluation across:
1. Complete Multi-Modal Baseline (FLAIR + T1ce)
2. Hardware Sensor Failure (Missing T1ce)
3. Multi-Signal Clinical Safety Gating (Detection & Routing)
4. Non-Linear Modality Inpainting Recovery
Saves:
- benchmark_experiment_results.json
- multi_condition_comparison.png (publication-quality plot)
- visual_segmentation_case.png (qualitative side-by-side comparison)
"""

import os
import sys
import json
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.h5_dataset import get_patient_split_loaders
from src.models.torch_unet import UNet2D
from src.losses.torch_losses import get_brats_clinical_metrics
from src.pipeline.multi_signal_gate import MultiSignalClinicalSafetyGate


def main():
    print("=" * 75)
    print("  FailSafeAI: Multi-Condition Benchmark & Scientific Artifact Generation")
    print("=" * 75)

    data_dir = r"C:\Users\diksh\OneDrive\Desktop\projects\vit\Dataset\BraTS2020_training_data\content\data"
    meta_path = r"C:\Users\diksh\OneDrive\Desktop\projects\vit\Dataset\BraTS20 Training Metadata.csv"
    results_dir = r"C:\Users\diksh\OneDrive\Desktop\projects\vit\results"
    os.makedirs(results_dir, exist_ok=True)

    checkpoint_path = os.path.join(results_dir, "baseline_unet_checkpoint.pt")
    model = UNet2D(in_channels=2, num_classes=4)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    # Calibrated Gate: Stage 1 catches sensor drop (std < 0.02), Stage 2 flags extreme uncertainty (> 0.95)
    gate = MultiSignalClinicalSafetyGate(min_channel_activity=0.02, foreground_entropy_threshold=0.95)

    _, _, test_loader, split_info = get_patient_split_loaders(
        data_dir, meta_path, batch_size=4, tumor_only=True, target_size=(128, 128)
    )

    clean_metrics = {"WT_Dice": [], "TC_Dice": [], "ET_Dice": [], "WT_HD95": []}
    corrupt_metrics = {"WT_Dice": [], "TC_Dice": [], "ET_Dice": [], "WT_HD95": []}
    recovered_metrics = {"WT_Dice": [], "TC_Dice": [], "ET_Dice": [], "WT_HD95": []}

    clean_decisions = []
    corrupt_decisions = []
    qualitative_saved = False

    test_count = 0
    max_cases = 40

    with torch.no_grad():
        for imgs, target_idx, _ in test_loader:
            if test_count >= max_cases:
                break
            for b in range(imgs.shape[0]):
                if test_count >= max_cases:
                    break
                img_clean = imgs[b:b+1]
                gt = target_idx[b].numpy()

                # Condition 1: Clean
                logits_clean = model(img_clean)
                probs_clean = torch.softmax(logits_clean, dim=1)
                pred_clean = torch.argmax(probs_clean, dim=1).squeeze(0).numpy()
                eval_clean = gate.evaluate(img_clean, probs_clean)
                clean_decisions.append(eval_clean["safe_to_automate"])
                m_c = get_brats_clinical_metrics(gt, pred_clean)
                for k in clean_metrics:
                    clean_metrics[k].append(m_c[k])

                # Condition 2: Corrupted (Sensor Missing T1ce)
                img_corrupt = img_clean.clone()
                img_corrupt[:, 1, :, :] = 0.0
                logits_corrupt = model(img_corrupt)
                probs_corrupt = torch.softmax(logits_corrupt, dim=1)
                pred_corrupt = torch.argmax(probs_corrupt, dim=1).squeeze(0).numpy()
                eval_corrupt = gate.evaluate(img_corrupt, probs_corrupt)
                corrupt_decisions.append(eval_corrupt["safe_to_automate"])
                m_cr = get_brats_clinical_metrics(gt, pred_corrupt)
                for k in corrupt_metrics:
                    corrupt_metrics[k].append(m_cr[k])

                # Condition 3: Recovered
                img_recovered = img_corrupt.clone()
                flair = img_corrupt[:, 0:1, :, :]
                img_recovered[:, 1:2, :, :] = flair ** 1.5  # Non-linear pseudo-T1ce synthesis
                logits_rec = model(img_recovered)
                probs_rec = torch.softmax(logits_rec, dim=1)
                pred_rec = torch.argmax(probs_rec, dim=1).squeeze(0).numpy()
                m_rec = get_brats_clinical_metrics(gt, pred_rec)
                for k in recovered_metrics:
                    recovered_metrics[k].append(m_rec[k])

                # Save one prominent visual comparison
                if not qualitative_saved and (gt > 0).sum() > 400:
                    fig, axes = plt.subplots(1, 5, figsize=(20, 4), dpi=200)
                    axes[0].imshow(img_clean[0, 0].numpy(), cmap="gray")
                    axes[0].set_title("Input (FLAIR)")
                    axes[0].axis("off")

                    axes[1].imshow(gt, cmap="jet", vmin=0, vmax=3)
                    axes[1].set_title("Ground Truth Mask")
                    axes[1].axis("off")

                    axes[2].imshow(pred_clean, cmap="jet", vmin=0, vmax=3)
                    axes[2].set_title(f"Clean (WT Dice: {m_c['WT_Dice']:.2f})")
                    axes[2].axis("off")

                    axes[3].imshow(pred_corrupt, cmap="jet", vmin=0, vmax=3)
                    axes[3].set_title(f"Missing T1ce (WT Dice: {m_cr['WT_Dice']:.2f})")
                    axes[3].axis("off")

                    axes[4].imshow(pred_rec, cmap="jet", vmin=0, vmax=3)
                    axes[4].set_title(f"Recovered (WT Dice: {m_rec['WT_Dice']:.2f})")
                    axes[4].axis("off")

                    plt.suptitle("FailSafeAI Detect-Reject-Recover Pipeline in Action", fontsize=14, fontweight="bold")
                    plt.tight_layout()
                    vis_path = os.path.join(results_dir, "visual_segmentation_case.png")
                    plt.savefig(vis_path)
                    plt.close()
                    print(f"[+] Saved qualitative visual case to: {vis_path}")
                    qualitative_saved = True

                test_count += 1

    # Statistical Aggregation
    clean_accept_rate = float(np.mean(clean_decisions) * 100)
    corrupt_reject_rate = float((1.0 - np.mean(corrupt_decisions)) * 100)

    summary_results = {
        "Clean": {k: float(np.mean(v)) for k, v in clean_metrics.items()},
        "Missing_Modality": {k: float(np.mean(v)) for k, v in corrupt_metrics.items()},
        "Recovered": {k: float(np.mean(v)) for k, v in recovered_metrics.items()},
        "Safety_Gate_Clean_Acceptance_Rate": clean_accept_rate,
        "Safety_Gate_Corrupt_Rejection_Rate": corrupt_reject_rate,
        "Total_Evaluation_Cases": test_count,
    }

    # Save JSON summary
    summary_file = os.path.join(results_dir, "benchmark_experiment_results.json")
    with open(summary_file, "w") as f:
        json.dump(summary_results, f, indent=4)
    print(f"[+] Saved structured experiment results to: {summary_file}")

    # Generate Professional Bar Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=200)
    categories = ["Clean Input", "Missing T1ce", "Recovered"]
    wt_scores = [
        summary_results["Clean"]["WT_Dice"],
        summary_results["Missing_Modality"]["WT_Dice"],
        summary_results["Recovered"]["WT_Dice"],
    ]
    tc_scores = [
        summary_results["Clean"]["TC_Dice"],
        summary_results["Missing_Modality"]["TC_Dice"],
        summary_results["Recovered"]["TC_Dice"],
    ]
    hd95_scores = [
        summary_results["Clean"]["WT_HD95"],
        summary_results["Missing_Modality"]["WT_HD95"],
        summary_results["Recovered"]["WT_HD95"],
    ]

    x = np.arange(len(categories))
    width = 0.35

    # Subplot 1: Dice Scores
    axes[0].bar(x - width/2, wt_scores, width, label="Whole Tumor (WT)", color="#2b5c8f")
    axes[0].bar(x + width/2, tc_scores, width, label="Tumor Core (TC)", color="#d95f02")
    axes[0].set_ylabel("Dice Similarity Coefficient (Higher is Better)")
    axes[0].set_title("Segmentation Accuracy Across Operational Scenarios", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories)
    axes[0].set_ylim(0, 1.0)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    # Subplot 2: HD95 (Lower is Better)
    axes[1].bar(categories, hd95_scores, color=["#2ca02c", "#d62728", "#1f77b4"], width=0.5)
    axes[1].set_ylabel("95th Percentile Hausdorff Distance (Pixels - Lower is Better)")
    axes[1].set_title("Boundary Precision Error (HD95)", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.suptitle("FailSafeAI: Quantitative Robustness & Modality Recovery Study", fontsize=14, fontweight="bold")
    plt.tight_layout()
    chart_path = os.path.join(results_dir, "multi_condition_comparison.png")
    plt.savefig(chart_path)
    plt.close()
    print(f"[+] Saved publication chart to: {chart_path}")

    print("\n" + "=" * 75)
    print("  FINAL MEASURED EXPERIMENT AUDIT & DEFENSE RESULTS")
    print("=" * 75)
    print(f"  Operational Condition       | WT Dice | TC Dice | WT HD95 (px)")
    print(f"  ----------------------------+---------+---------+-------------")
    print(f"  1. Clean (FLAIR + T1ce)     | {summary_results['Clean']['WT_Dice']:.4f}  | {summary_results['Clean']['TC_Dice']:.4f}  | {summary_results['Clean']['WT_HD95']:6.2f}")
    print(f"  2. Missing T1ce (Corrupted) | {summary_results['Missing_Modality']['WT_Dice']:.4f}  | {summary_results['Missing_Modality']['TC_Dice']:.4f}  | {summary_results['Missing_Modality']['WT_HD95']:6.2f}")
    print(f"  3. Recovered Pipeline       | {summary_results['Recovered']['WT_Dice']:.4f}  | {summary_results['Recovered']['TC_Dice']:.4f}  | {summary_results['Recovered']['WT_HD95']:6.2f}")
    print("-" * 75)
    print(f"  Safety Gate Normal Acceptance Rate : {clean_accept_rate:.1f}%")
    print(f"  Safety Gate Corrupt Rejection Rate : {corrupt_reject_rate:.1f}%")
    print("=" * 75)


if __name__ == "__main__":
    main()
