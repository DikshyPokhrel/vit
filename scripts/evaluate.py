#!/usr/bin/env python3
"""
FailSafeAI — Benchmark Evaluation Script
Evaluates segmentation performance across Clean, Missing Modality, and Recovered conditions
using real BraTS 2020 held-out patient volumes.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset import get_patient_split_loaders
from src.models.unet import UNet2D
from src.metrics import get_brats_clinical_metrics
from src.pipeline.safety_gate import MultiSignalClinicalSafetyGate
from src.pipeline.recovery import load_default_inpainter, recover_missing_t1ce


def evaluate_benchmark(args):
    print("=" * 75)
    print("  FailSafeAI: Multi-Condition Quantitative Benchmark Evaluation")
    print("=" * 75)

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = args.data_dir or os.path.join(root_dir, "Dataset", "BraTS2020_training_data", "content", "data")
    meta_path = args.meta_path or os.path.join(root_dir, "Dataset", "BraTS20 Training Metadata.csv")

    if not (os.path.isdir(data_dir) and os.path.isfile(meta_path)):
        data_dir = os.path.join(root_dir, "dataset", "BraTS2020_training_data", "content", "data")
        meta_path = os.path.join(root_dir, "dataset", "BraTS20 Training Metadata.csv")

    results_dir = args.results_dir or os.path.join(root_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Resolve Checkpoints
    checkpoint_path = args.checkpoint or os.path.join(results_dir, "baseline_unet_checkpoint.pt")
    if not os.path.isfile(checkpoint_path):
        checkpoint_path = os.path.join(root_dir, "checkpoints", "baseline_unet_checkpoint.pt")

    if not os.path.isfile(checkpoint_path):
        print(f"[ERROR] Trained segmentation checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Compute Device: {device}")
    print(f"[*] Loading model from: {checkpoint_path}")

    model = UNet2D(in_channels=2, num_classes=4).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    inpainter_model, has_inpainter = load_default_inpainter(device=device)
    print(f"[*] Inpainter status: {'Loaded Trained Checkpoint' if has_inpainter else 'Heuristic Fallback'}")

    gate = MultiSignalClinicalSafetyGate(min_channel_activity=0.02, foreground_entropy_threshold=0.95)

    _, _, test_loader, split_info = get_patient_split_loaders(
        data_dir, meta_path, batch_size=args.batch_size, tumor_only=True, target_size=(128, 128)
    )

    clean_metrics = {"WT_Dice": [], "TC_Dice": [], "ET_Dice": [], "WT_HD95": []}
    corrupt_metrics = {"WT_Dice": [], "TC_Dice": [], "ET_Dice": [], "WT_HD95": []}
    recovered_metrics = {"WT_Dice": [], "TC_Dice": [], "ET_Dice": [], "WT_HD95": []}

    clean_accepted = 0
    corrupt_escalated = 0
    total_samples = 0

    print(f"[*] Commencing evaluation over held-out test set (Limit: {args.max_batches or 'All'} batches)...")

    for batch_idx, (imgs, target_idx, _) in enumerate(test_loader):
        if args.max_batches and batch_idx >= args.max_batches:
            break

        imgs = imgs.to(device)  # (B, 2, 128, 128)
        B = imgs.shape[0]

        # 1. Condition A: Clean multi-modal input
        with torch.no_grad():
            clean_logits = model(imgs)
            clean_probs = torch.softmax(clean_logits, dim=1)
            clean_preds = torch.argmax(clean_probs, dim=1).cpu().numpy()

        # 2. Condition B: Missing T1ce (Channel 1 zeroed)
        imgs_corrupt = imgs.clone()
        imgs_corrupt[:, 1, :, :] = 0.0

        with torch.no_grad():
            corrupt_logits = model(imgs_corrupt)
            corrupt_probs = torch.softmax(corrupt_logits, dim=1)
            corrupt_preds = torch.argmax(corrupt_probs, dim=1).cpu().numpy()

        # 3. Condition C: Modality Inpainting Recovery
        flair = imgs_corrupt[:, 0:1, :, :]
        synth_t1ce, _ = recover_missing_t1ce(flair, inpainter_model=inpainter_model, device=device)
        imgs_recovered = torch.cat([flair, synth_t1ce], dim=1)

        with torch.no_grad():
            recovered_logits = model(imgs_recovered)
            recovered_probs = torch.softmax(recovered_logits, dim=1)
            recovered_preds = torch.argmax(recovered_probs, dim=1).cpu().numpy()

        # Evaluate Metrics per slice
        for i in range(B):
            total_samples += 1
            gt = target_idx[i].numpy()

            m_clean = get_brats_clinical_metrics(gt, clean_preds[i])
            m_corrupt = get_brats_clinical_metrics(gt, corrupt_preds[i])
            m_recovered = get_brats_clinical_metrics(gt, recovered_preds[i])

            for k in clean_metrics:
                clean_metrics[k].append(m_clean[k])
                corrupt_metrics[k].append(m_corrupt[k])
                recovered_metrics[k].append(m_recovered[k])

            # Gate evaluations
            res_clean = gate.evaluate(imgs[i:i+1], clean_probs[i:i+1])
            res_corrupt = gate.evaluate(imgs_corrupt[i:i+1], corrupt_probs[i:i+1])

            if res_clean["safe_to_automate"]:
                clean_accepted += 1
            if not res_corrupt["safe_to_automate"]:
                corrupt_escalated += 1

    summary = {
        "total_test_slices": total_samples,
        "clean_acceptance_rate": clean_accepted / max(1, total_samples),
        "corrupt_escalation_rate": corrupt_escalated / max(1, total_samples),
        "clean": {k: float(np.mean(v)) for k, v in clean_metrics.items()},
        "corrupt_missing_t1ce": {k: float(np.mean(v)) for k, v in corrupt_metrics.items()},
        "recovered_inpainted": {k: float(np.mean(v)) for k, v in recovered_metrics.items()},
    }

    out_json = os.path.join(results_dir, "benchmark_experiment_results.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 75)
    print("  QUANTITATIVE BENCHMARK RESULTS")
    print("=" * 75)
    print(f"Condition: Complete Input (FLAIR + T1ce) -> WT Dice: {summary['clean']['WT_Dice']:.4f} | TC Dice: {summary['clean']['TC_Dice']:.4f} | WT HD95: {summary['clean']['WT_HD95']:.2f} px")
    print(f"Condition: Missing T1ce Modality         -> WT Dice: {summary['corrupt_missing_t1ce']['WT_Dice']:.4f} | TC Dice: {summary['corrupt_missing_t1ce']['TC_Dice']:.4f} | WT HD95: {summary['corrupt_missing_t1ce']['WT_HD95']:.2f} px")
    print(f"Condition: Inpainting Recovery           -> WT Dice: {summary['recovered_inpainted']['WT_Dice']:.4f} | TC Dice: {summary['recovered_inpainted']['TC_Dice']:.4f} | WT HD95: {summary['recovered_inpainted']['WT_HD95']:.2f} px")
    print(f"Safety Gate: Clean Acceptance Rate = {summary['clean_acceptance_rate']*100:.1f}%")
    print(f"Safety Gate: Sensor Drop Escalation Rate = {summary['corrupt_escalation_rate']*100:.1f}%")
    print(f"[*] Benchmark metrics written to: {out_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate FailSafeAI Multi-Condition Benchmark")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--max-batches", type=int, default=15, help="Number of test batches to evaluate")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to BraTS data directory")
    parser.add_argument("--meta-path", type=str, default=None, help="Path to metadata CSV")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to segmentation model weights")
    parser.add_argument("--results-dir", type=str, default=None, help="Directory to save benchmark metrics")
    args = parser.parse_args()
    evaluate_benchmark(args)
