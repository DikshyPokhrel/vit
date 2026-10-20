# FailSafeAI: A Safety-Gated, Uncertainty-Driven Pipeline for Robust Brain Tumor Segmentation with Missing Modalities

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.13+](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)](https://tensorflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Dataset: BraTS 2020](https://img.shields.io/badge/Dataset-BraTS%202020-purple.svg)](https://www.med.upenn.edu/cbica/brats2020/)

FailSafeAI is an audited, reproducible, and safety-critical deep learning pipeline for multi-modal brain tumor segmentation from MRI scans (BraTS 2020). It introduces an active **Detect-Reject-Recover** framework designed to handle real-world clinical failure modes, such as sensor degradation, artifact corruption, or missing MRI sequences (e.g., failed T1ce acquisitions).

---

## 🌟 Key Architecture & Contributions

```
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
            Predicted Class Map|                   |Class Probabilities
                               v                   v
                     +-------------------+   +-----------------------+
                     | Raw Segmentation  |   | Uncertainty Profiler  |
                     | (WT / TC / ET)    |   |  (Predictive Entropy) |
                     +-------------------+   +-----------+-----------+
                                                         |
                                                         v
                                             +-----------------------+
                                             |  Clinical Safety Gate |
                                             |  (Is Scan Confident?) |
                                             +-----------+-----------+
                                                         |
                                 +-----------------------+-----------------------+
                                 |                                               |
                       [Low Uncertainty: Safe]                       [High Uncertainty: Unsafe]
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

1. **Robust Modality-Dropout Training:** The segmentation network is trained with stochastic channel masking (dropping FLAIR or T1ce with probability $p=0.5$), teaching the model to maintain partial representations even during hardware drops.
2. **Predictive Uncertainty Quantification:** Employs Predictive Shannon Entropy and Monte Carlo (MC) Dropout epistemic variance to flag uncertain decisions instead of yielding confident misclassifications.
3. **Clinical Safety Gating:** Two-stage gating mechanism (entropy threshold router + learned meta-classifier MLP) that halts autonomous pipeline delivery and routes anomalous scans for human radiologist review.
4. **Conditional Modality Recovery:** Integrates a deep conditional U-Net inpainter that synthesizes pseudo-T1ce contrast directly from structural FLAIR signals when T1ce sensor failure is detected.

---

## 📊 BraTS Segmentation Classes & Evaluation Regions

The pipeline segments multi-modal scans into 4 native classes and maps them to standard BraTS challenge evaluation regions:

| Class ID | Target Structure | BraTS Challenge Region | Description |
|:---:|:---|:---:|:---|
| **0** | Healthy Brain / Background | — | Non-tumor parenchyma and background |
| **1** | Necrotic Core (NCR/NET) | **TC, WT** | Avascular dead core of the tumor |
| **2** | Peritumoral Edema (ED) | **WT** | Vasogenic brain swelling (FLAIR-hyperintense) |
| **3** | Enhancing Tumor (ET) | **WT, TC, ET** | Active, proliferating tumor rim (T1ce-hyperintense) |

* **Whole Tumor (WT):** Classes 1 + 2 + 3
* **Tumor Core (TC):** Classes 1 + 3
* **Enhancing Tumor (ET):** Class 3

---

## 📁 Repository Organization

```
FailSafeAI/
├── .gitignore                   # Machine learning and cache exclusions
├── setup.py                     # Python package installer
├── requirements.txt             # Pinned environment dependencies
├── README.md                    # Primary documentation
├── AUDIT_REPORT.md              # Complete technical audit & bug findings
│
├── src/                         # Modular core library
│   ├── data/
│   │   ├── dataset.py           # BraTS generator with per-sample normalization
│   │   └── augmentation.py      # Synchronized spatial & intensity transforms
│   ├── models/
│   │   └── unet.py              # Standard U-Net, Evidential U-Net & Inpainter
│   ├── losses/
│   │   ├── losses.py            # Strict weighted Dice, Focal, Tversky & EDL losses
│   │   └── metrics.py           # Dice coefficient & Correct HD95 implementation
│   └── pipeline/
│       ├── uncertainty.py       # Shannon entropy, normalized entropy & MC dropout
│       ├── safety_gate.py       # Threshold & Learned MLP safety routers
│       └── recovery.py          # Heuristic and Inpainter modality recovery
│
├── scripts/
│   ├── run_synthetic_demo.py    # 5-second end-to-end demo (no dataset required)
│   ├── train.py                 # CLI training script
│   └── evaluate.py              # CLI evaluation script
│
├── tests/                       # Automated unit tests
│   ├── test_models.py           # Tensor shape & probability assertions
│   ├── test_losses_metrics.py   # Loss convergence & HD95 edge-case checks
│   └── test_safety_pipeline.py  # Uncertainty bounds & gating verification
│
└── notebooks/
    └── FailSafeAI_original.ipynb # Preserved original inherited notebook
```

---

## 🚀 Quickstart & Demo

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/your-username/FailSafeAI.git
cd FailSafeAI
pip install -r requirements.txt
pip install -e .
```

### 2. Run the Autonomous Synthetic Demo (No Dataset Required!)
To see the full segmentation, sensor failure simulation, safety gating, and recovery pipeline run in **under 5 seconds** with synthetic MRI tensors:
```bash
python scripts/run_synthetic_demo.py
```

### 3. Run Automated Unit Tests
```bash
pytest tests/ -v
```

---

## 🔬 Rigorous Code Audit & Fixes

During our code audit of the inherited research notebook (`FailSafeAI_original.ipynb`), multiple critical bugs and scientific discrepancies were uncovered and corrected in this modular repository:

| Issue ID | Identified Defect in Original Code | Production Fix in `src/` |
|:---:|:---|:---|
| **BUG-001** | Evidential Dirichlet formulas (`alphas = probs + 1`) were erroneously applied to a **standard Softmax U-Net**, invalidating uncertainty calibration. | Decoupled into `compute_entropy_uncertainty` for standard U-Net and dedicated `Evidential_UNet` with strictly positive Dirichlet softplus layers. |
| **BUG-002** | Training call referenced an undefined `aug_train_generator`, causing an immediate runtime crash. | Implemented a verified `AugmentedDataGenerator` with coupled spatial rotations/flips. |
| **BUG-003** | `robust_hd95()` called `max(directed_hausdorff)`, computing **HD100** (maximum Hausdorff distance) rather than true 95th percentile. | Re-implemented using `scipy.spatial.distance.cdist` with exact 95th percentile extraction. |
| **BUG-009** | Batch-level maximum normalization caused single bright outlier voxels to suppress entire batches. | Implemented per-sample, per-channel normalization in `BraTSDataGenerator`. |
| **BUG-010** | Label mask resizing used default bilinear interpolation, creating non-integer label values at boundaries. | Mask resizing strictly enforced via nearest-neighbor interpolation (`cv2.INTER_NEAREST`). |

For a comprehensive line-by-line inspection of all 101 notebook cells, see [AUDIT_REPORT.md](AUDIT_REPORT.md).

---

## 📖 Citation & References

If you build upon this work or utilize the safety gating pipeline, please cite:

* **BraTS 2020:** B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)", *IEEE TMI*, 2015.
* **U-Net:** O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", *MICCAI*, 2015.
* **Evidential Deep Learning:** M. Sensoy, L. Kaplan, M. Kandemir, "Evidential Deep Learning to Quantify Classification Uncertainty", *NeurIPS*, 2018.
* **MC-Dropout:** Y. Gal, Z. Ghahramani, "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning", *ICML*, 2016.

---

## 📄 License
This project is licensed under the [MIT License](LICENSE).
