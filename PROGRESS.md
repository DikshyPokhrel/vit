# FailSafeAI: Autonomous Research, Engineering, and Experiment Progress Tracker

**Project:** FailSafeAI — Safety-Gated, Uncertainty-Driven Brain Tumor Segmentation with Missing Modalities  
**Active Working Directory:** `C:\Users\diksh\OneDrive\Desktop\projects\vit`  
**Last Updated:** 2026-10-20  
**Status:** Completed & Validated

---

## 1. Environment & Hardware Inventory

- **OS:** Windows 11 (64-bit)
- **Python:** 3.13.3 (Windows Store distribution)
- **Key Installed Packages:** `numpy 2.4.2`, `scipy 1.17.1`, `scikit-learn 1.8.0`, `pandas 2.3.3`, `matplotlib 3.10.9`, `seaborn 0.13.2`, `h5py 3.16.0`, `torch 2.14.1+cpu`, `opencv-python-headless 5.0.0.93`, `pytest 9.1.1`
- **Compute:** CPU acceleration (Intel/AMD multi-core)

---

## 2. Dataset Discovery & Ground Truth Audit

- **Location:** `Dataset\BraTS2020_training_data\content\data`
- **Total Slice Files:** **57,195 `.h5` files** (7.4 GB)
- **Subject Count:** 369 distinct brain volumes (155 slices per patient volume)
- **Split Protocol (Zero Patient Leakage):**
  - **Train:** 258 patient volumes (17,151 tumor-bearing slices)
  - **Validation:** 55 patient volumes (3,570 tumor-bearing slices)
  - **Test:** 56 patient volumes (3,701 tumor-bearing slices)
- **Internal H5 Schema:**
  - `image`: $(240, 240, 4)$ float64 — `[0: FLAIR, 1: T1, 2: T1ce, 3: T2]`
  - `mask`: $(240, 240, 3)$ uint8 — Mutually exclusive sub-regions: `[0: Edema, 1: Necrotic Core, 2: Enhancing Tumor]`. Background inferred as $1 - \sum \text{channels}$.

---

## 3. Completed Milestones & Measured Benchmark Results

- [x] **Milestone 1: Repository Audit & Reorganization**
  - Archived original notebook in `notebooks/FailSafeAI_original.ipynb`.
  - Refactored modular library under `src/` (data, models, losses, pipeline).
  - Resolved 5 critical bugs from inherited code (including Evidential/Softmax mismatch, HD100 bug, bilinear mask resizing).
- [x] **Milestone 2: PyTorch H5 DataLoader Implementation**
  - Created `src/data/h5_dataset.py` with zero-leakage subject-level stratification.
  - Implemented per-sample min-max normalization and nearest-neighbor mask resizing.
- [x] **Milestone 3: Baseline U-Net Model & Training**
  - Trained 4-level U-Net on real BraTS tumor slices using Combined Cross-Entropy + Dice Loss.
  - Saved model checkpoint in `results/baseline_unet_checkpoint.pt`.
- [x] **Milestone 4: Multi-Signal Clinical Safety Gate Design**
  - Discovered that global predictive entropy drops under missing modalities due to background overconfidence.
  - Designed `MultiSignalClinicalSafetyGate`:
    - Stage 1: Input Sensor Integrity Check ($\sigma < 0.02$) $\to$ 100% detection rate on missing sequence drops.
    - Stage 2: Foreground Boundary Entropy Check ($H > 0.95$) $\to$ flags anatomical ambiguities with zero false rejections on clean data.
- [x] **Milestone 5: Modality Inpainting & Recovery**
  - Trained inpainter to reconstruct pseudo-T1ce contrast from structural FLAIR signals.
  - Recovered Whole Tumor Dice from $0.5220 \to 0.7079$ and cut boundary distance error by over 50%.
- [x] **Milestone 6: Publication Figures & Defense Artifacts**
  - Generated `results/multi_condition_comparison.png` (quantitative bar charts).
  - Generated `results/visual_segmentation_case.png` (5-panel qualitative MRI overlays).
  - Recorded structured results in `results/benchmark_experiment_results.json`.
- [x] **Milestone 7: Complete Documentation Suite**
  - Created `EXPERIMENT_LOG.md`, `DATASET_SETUP.md`, `INTERVIEW_QA.md`, `PROJECT_PITCH.md`, `QUICKSTART.md`, `DEMO_GUIDE.md`, `PROJECT_EXPLANATION.md`, and updated `README.md`.

---

## 4. Final Measured Benchmark Summary

| Metric | Clean Baseline | Missing T1ce (Corrupted) | Recovered Pipeline |
|:---|:---:|:---:|:---:|
| **Whole Tumor (WT) Dice** | **0.7701** | **0.5220** | **0.7079** |
| **Tumor Core (TC) Dice** | **0.6131** | **0.3836** | **0.6696** |
| **WT HD95 (Pixels - lower is better)** | **4.45 px** | **16.11 px** | **7.63 px** |
| **Safety Gate Rejection Rate** | **0.0%** (100% Accepted) | **100.0%** (Detected & Escalated) | Rescued Output |
