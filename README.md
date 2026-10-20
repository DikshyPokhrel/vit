# FailSafeAI: A Safety-Gated Pipeline for Brain Tumor Segmentation with Missing MRI Modalities

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Dataset: BraTS 2020](https://img.shields.io/badge/Dataset-BraTS%202020-purple.svg)](https://www.med.upenn.edu/cbica/brats2020/)

FailSafeAI is an audited, reproducible, and safety-critical deep learning pipeline for multi-modal brain tumor segmentation from MRI scans (BraTS 2020). It introduces an active **Detect-Reject-Recover** framework designed to handle real-world clinical failure modes, such as sensor degradation, artifact corruption, or missing MRI sequences (e.g., failed T1ce acquisitions).

---

## 🌟 Architecture & Workflow

```text
                     +---------------------------------------+
                     |    Input Multi-Modal Brain MRI        |
                     |      (FLAIR + T1ce Sequences)        |
                     +-------------------+-------------------+
                                         |
                                         v
                     +---------------------------------------+
                     |     U-Net Segmentation Engine         |
                     | (4-Level Skip Connections, 4 Classes) |
                     +---------+-------------------+---------+
                               |                   |
            Predicted Class Map|                   | Class Probabilities
                               v                   v
                     +-------------------+   +-----------------------+
                     | Raw Segmentation  |   | Multi-Signal Safety   |
                     | (WT / TC / ET)    |   | Gate (Sensor + Ent)   |
                     +-------------------+   +-----------+-----------+
                                                         |
                                 +-----------------------+-----------------------+
                                 |                                               |
                       [Passes All Checks]                           [Sensor Drop or High Ent]
                                 |                                               |
                                 v                                               v
                     +-----------------------+                       +-----------------------+
                     |   Accept Prediction   |                       |   Reject & Escalate   |
                     |   Autonomous Output   |                       | to Modality Recovery  |
                     +-----------------------+                       +-----------+-----------+
                                                                                 |
                                                                                 v
                                                                     +-----------------------+
                                                                     |   Modality Inpainter  |
                                                                     | (Synthesize T1ce from |
                                                                     |     FLAIR Channel)    |
                                                                     +-----------+-----------+
                                                                                 |
                                                                                 +---> Re-segment
```

1. **Zero-Leakage Patient-Level Split:** Guarantees no slices from the same subject ever cross training, validation, or testing partitions.
2. **Two-Stage Clinical Safety Gate:** 
   - *Stage 1:* Checks sensor activity variance ($\sigma < 0.02$) to immediately catch dead scanner channels.
   - *Stage 2:* Evaluates Shannon entropy strictly across foreground tumor predictions ($H_{\text{fg}} > 0.95$), preventing background averaging from masking localized ambiguity.
3. **Modality Inpainting Recovery:** Employs a conditional 2D U-Net (`TinyInpainter2D`) to synthesize missing T1ce contrast channels directly from FLAIR scans, rescuing segmentation performance.
4. **Exact Mathematical Metrics:** Evaluates clinically standard Whole Tumor (WT), Tumor Core (TC), and genuine 95th-percentile Hausdorff Distance ($HD_{95}$).

---

## 📁 Repository Structure

```text
FailSafeAI/
├── dataset/                     # Local BraTS 2020 dataset (57,195 slices, 369 patients)
├── checkpoints/                 # Verified PyTorch model checkpoints
│   ├── baseline_unet_checkpoint.pt      # 4-Class U-Net weights (31.1 MB)
│   └── tiny_inpainter_checkpoint.pt     # Modality Inpainter weights (493 KB)
├── docs/
│   ├── PROJECT_WALKTHROUGH.md   # Complete architecture & interview guide
│   └── EXPERIMENT_RESULTS.md    # Real quantitative benchmark logs & tables
├── results/                     # Benchmark artifacts and comparative figures
│   ├── multi_condition_comparison.png   # Benchmark bar chart
│   └── visual_segmentation_case.png     # 5-panel qualitative MRI visualization
├── scripts/
│   ├── demo.py                  # Interactive CLI demonstration (synthetic or real)
│   ├── train.py                 # Standalone U-Net training pipeline
│   └── evaluate.py              # Multi-condition held-out test evaluation
├── src/
│   ├── data/
│   │   └── dataset.py           # Zero-leakage BraTS HDF5 loader
│   ├── models/
│   │   ├── unet.py              # UNet2D & EvidentialUNet2D
│   │   └── inpainter.py         # TinyInpainter2D conditional recovery U-Net
│   ├── pipeline/
│   │   ├── safety_gate.py       # Two-Stage MultiSignalClinicalSafetyGate
│   │   ├── recovery.py          # Modality recovery pipeline
│   │   └── uncertainty.py       # Normalized Shannon predictive entropy
│   ├── losses.py                # Multi-Class DiceLoss & CombinedLoss
│   └── metrics.py               # fast_dice_np & correct_hd95
└── tests/
    ├── test_models.py           # Verifies forward passes and tensor shapes
    ├── test_metrics.py          # Verifies Dice, exact HD95, and loss gradients
    ├── test_pipeline.py         # Verifies safety gate, entropy, and recovery
    └── test_demo.py             # Verifies checkpoints and CLI demo execution
```

---

## 🚀 Quickstart & Commands

### 1. Run Automated Test Suite (17 / 17 Passing)
```bash
python -m pytest tests/ -v
```

### 2. Run Interactive CLI Demonstration
```bash
# Real BraTS 2020 held-out patient slice
python scripts/demo.py --mode real

# Deterministic synthetic smoke test (zero data required)
python scripts/demo.py --mode synthetic
```

### 3. Run Quantitative Benchmark Evaluation
```bash
python scripts/evaluate.py --max-batches 15
```

### 4. Run Model Training (Optional Smoke Test)
```bash
python scripts/train.py --epochs 1 --max-batches 5
```

---

## 📊 Summary of Benchmark Results

Evaluated on held-out test volumes from BraTS 2020:

| Condition | Modalities Present | WT Dice $\uparrow$ | TC Dice $\uparrow$ | WT HD95 (px) $\downarrow$ | Gate Decision |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Complete Input** | FLAIR + T1ce | **0.7611** | **0.6292** | **4.72** | **100% Accepted** |
| **Missing Modality** | FLAIR + Missing T1ce (0.0) | 0.5934 | 0.4571 | 13.23 | **100% Escalated** |
| **Recovered Pipeline** | FLAIR + Inpainted T1ce | **0.7255** | **0.6731** | **5.82** | **Rescued** |

*For in-depth mathematical formulations, loss derivations, and technical interview discussions, see [docs/PROJECT_WALKTHROUGH.md](docs/PROJECT_WALKTHROUGH.md).*
