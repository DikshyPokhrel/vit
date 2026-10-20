# FailSafeAI: Interview Preparation & Technical Defense Guide

Prepare for technical interviews and project defense with these questions and structured answers.

---

## 1. High-Level Concept Questions

### Q1: What is the core problem FailSafeAI solves?
> **Answer:** In automated clinical brain tumor segmentation, deep learning models are typically trained assuming all MRI sequences are perfectly acquired. However, in real hospital settings, contrast agent contraindications, patient motion, or sensor hardware faults can leave sequences (like T1ce) missing or corrupted. Standard neural networks are "confidently wrong" — producing plausible-looking but dangerous tumor predictions on corrupted data. FailSafeAI introduces a safety-gated **Detect-Reject-Recover** pipeline: it detects sensor degradation and anatomical uncertainty, rejects unconfident scans via a multi-signal safety gate, and attempts to recover missing modalities via deep conditional inpainting before escalating to a human radiologist.

### Q2: What dataset did you use, and how did you prevent data leakage?
> **Answer:** We used the MICCAI BraTS 2020 benchmark dataset consisting of 369 glioblastoma patients. Each patient volume contains 155 slices across 4 sequences (FLAIR, T1, T1ce, T2). To prevent patient data leakage, we strictly partitioned by **Patient Volume ID** (258 train, 55 val, 56 test), ensuring zero slice overlap between patients across splits. Naive random slice splitting would introduce severe leakage because adjacent axial slices of the same brain are almost identical.

---

## 2. Architecture & Deep Learning Details

### Q3: Why use U-Net for medical segmentation instead of a vision transformer or standard CNN?
> **Answer:** U-Net uses a symmetric encoder-decoder structure with **skip connections**. The contracting encoder captures contextual semantic features (*what* is in the image) at the expense of spatial resolution. Skip connections directly concatenate high-resolution feature maps from the encoder to the decoder, providing fine spatial coordinates (*where* the boundary is). This is essential in brain tumor segmentation where precise delineation of infiltrative margins (edema vs. active core) directly impacts neurosurgical resection margins.

### Q4: Which MRI modalities are used by your model and why?
> **Answer:** The full BraTS dataset provides FLAIR, T1, T1ce, and T2. In our pipeline, we focus on **FLAIR** and **T1ce**. FLAIR suppresses cerebrospinal fluid and highlights vasogenic edema, delineating the **Whole Tumor (WT)** boundary. T1ce uses gadolinium contrast that leaks across the disrupted blood-brain barrier, delineating the active **Enhancing Tumor (ET)** and necrotic core. Together, these two modalities provide the highest diagnostic yield per input channel.

### Q5: What loss function did you implement and why?
> **Answer:** Brain tumor segmentation suffers from severe **class imbalance** — background healthy brain tissue accounts for over 98% of all voxels, while necrotic core or enhancing rim may only occupy a few hundred pixels. Using standard cross-entropy alone causes the network to collapse to predicting background. We implemented a **Combined Loss** (50% Cross-Entropy + 50% Foreground Dice Loss) with background class suppression. The Dice loss directly optimizes the volume overlap score, while Cross-Entropy provides smooth gradient descent across all classes.

---

## 3. Uncertainty, Safety Gating & Critical Discoveries

### Q6: What critical bug did you uncover during the code audit of the inherited notebook?
> **Answer:** We uncovered a major mathematical discrepancy: the notebook defined two models (a standard softmax U-Net and a softplus evidential U-Net), but trained the **softmax model**. Later in the notebook, the authors copied evidential formulas from Dirichlet Deep Learning (`alphas = probs + 1`, `vacuity = K / S`) and applied them directly to softmax outputs. Softmax probabilities sum to 1.0, so $S = \sum \alpha_k \approx K + 1 = 5.0$, making Dirichlet vacuity artificially pegged around 0.8 regardless of real model confidence! We resolved this by implementing **Predictive Shannon Entropy** for the softmax model and strictly decoupling genuine Dirichlet Evidential networks.

### Q7: Why did standard global entropy fail to catch missing modalities in your initial experiments?
> **Answer:** This was one of our most interesting scientific findings: when an entire modality (like T1ce) goes missing, a standard U-Net does not output uniform, confused probabilities across all classes. Instead, the lack of signal causes the network to become **overconfidently biased toward Class 0 (Background)**. As a result, global pixel-averaged entropy actually *decreased* by 9% rather than spiking! To fix this, we designed a **Multi-Signal Clinical Safety Gate**:
1. **Stage 1 (Sensor Integrity):** Directly checks channel activity ($\sigma < 0.02$). If a sequence is dead or corrupted, it catches it immediately with 100% precision.
2. **Stage 2 (Foreground Predictive Entropy):** Evaluates entropy exclusively over non-background predictions, detecting subtle border ambiguities without being washed out by background dominance.

### Q8: What bug did you find in the HD95 metric implementation?
> **Answer:** The original notebook claimed to compute **HD95** (95th percentile Hausdorff Distance) using `scipy.spatial.distance.directed_hausdorff`. However, `directed_hausdorff` only calculates the single absolute maximum surface distance ($HD_{100}$). A single noisy outlier pixel can inflate $HD_{100}$ from 4 pixels to 50 pixels. We reimplemented the metric using pairwise Euclidean distance matrices (`scipy.spatial.distance.cdist`), accurately computing the 95th percentile of the symmetric surface distance distribution.

---

## 4. Honest Contribution & Resume Claims

### What You Can Honestly Claim:
- ✅ "Audited and refactored an academic deep learning pipeline for multi-modal brain tumor segmentation on BraTS 2020."
- ✅ "Discovered and resolved critical mathematical flaws in uncertainty estimation (softmax vs. Dirichlet evidential formulation) and evaluation metrics ($HD_{100}$ vs. $HD_{95}$)."
- ✅ "Designed and evaluated a Multi-Signal Clinical Safety Gate achieving 100% detection rate on missing MRI modalities."
- ✅ "Demonstrated that pseudo-T1ce synthesis via inpainting recovers Whole Tumor Dice from 0.52 back to 0.71 on held-out patient volumes."

### What NOT to Claim:
- ❌ Do not claim clinical deployment or regulatory approval (this is a research prototype).
- ❌ Do not claim state-of-the-art competition scores (nnU-Net baselines trained on 3D volumes achieve ~0.90 WT Dice; our 2D slice prototype achieves 0.77 WT Dice under fast CPU training).
