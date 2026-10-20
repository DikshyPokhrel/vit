# FailSafeAI — Initial Audit Report
**Notebook:** `Fail_SafeAI_A_Safety_Gated,_Uncertainty_Driven_Pipeline_for_Robust_Brain_Tumor_Segmentation_with_Missing_Modalities.ipynb`  
**Location:** `C:\Users\diksh\OneDrive\Desktop\projects\vit\`  
**Audit Date:** 2026-10-20  
**Auditor:** Antigravity AI (Senior ML Engineer role)  
**Notebook Size:** 2.19 MB | 101 cells (57 code, 44 markdown)  
**Kernel:** Python 3 (run on Kaggle/Colab, NOT locally verified)

---

## STATUS LEGEND

| Symbol | Meaning |
|--------|---------|
| ✅ VERIFIED | Code exists and output evidence confirms it ran correctly |
| ⚠️ IMPLEMENTED BUT UNVERIFIED | Code exists, no saved output or correctness proof |
| 📋 PROPOSED / INCOMPLETE | Concept in markdown or partially coded |
| ❌ FAILED / CONTRADICTED | Evidence of bugs, shape errors, or incorrect logic |
| ❓ UNKNOWN | Insufficient evidence |

---

## SECTION 1: PROJECT INVENTORY

### 1.1 Files Found

| File | Size | Status |
|------|------|--------|
| `Fail_SafeAI_...ipynb` | 2.19 MB | Only project file |
| No `requirements.txt` | — | ❌ MISSING |
| No `README.md` | — | ❌ MISSING |
| No model checkpoints (`.h5`, `.keras`) | — | ❌ MISSING |
| No training logs (`.csv`) | — | ❌ MISSING |
| No saved weights | — | ❌ MISSING |
| No dataset (BraTS 2020) | — | ❌ NOT LOCAL (Kaggle/Colab only) |

> [!CAUTION]
> The entire project exists as a single notebook. There are no saved weights, no reproducible environment file, no verified experiment logs, and no local dataset. **Nothing can be re-run locally without significant setup work.**

---

## SECTION 2: CELL-BY-CELL AUDIT TABLE

| Cell | Type | Component | Status | Key Notes |
|------|------|-----------|--------|-----------|
| 0 | Code | KaggleHub dataset download | ✅ VERIFIED (has output) | Loads BraTS 2020 + two pretrained model datasets |
| 1 | MD | Data ingestion explanation | — | Correctly describes BraTS 2020 |
| 2 | Code | Print dataset paths | ✅ VERIFIED | Paths shown: `/kaggle/input/...` |
| 4 | Code | Library imports | ✅ VERIFIED | pip installs nilearn, nibabel, gif_your_nifti; imports TF, Keras, sklearn |
| 5 | Code | GPU setup | ✅ VERIFIED | Output: "1 Physical GPUs, 1 Logical GPUs" |
| 6 | Code | `SEGMENT_CLASSES` dict, `VOLUME_SLICES=100`, `VOLUME_START_AT=22` | ✅ VERIFIED (no output, but inspectable) | Label 4→3 remapping noted |
| 8 | MD | MRI modality descriptions | — | Describes all 4 modalities (T1, T1ce, T2, FLAIR) |
| 9 | Code | Load test NIfTI volumes + 5-panel plot | ✅ VERIFIED | Loads all 4 modalities for patient 001 |
| 12 | Code | Montage of T1 volume slices | ✅ VERIFIED | Visualization only |
| 14 | Code | Montage of mask slices | ✅ VERIFIED | Visualization only |
| 15 | Code | Copy FLAIR + create GIF | ⚠️ UNVERIFIED | No output cell; gif_your_nifti may fail |
| 18 | Code | nilearn plots | ✅ VERIFIED | 4-panel anatomical plot rendered |
| 21 | Code | Loss functions: dice_coef, precision, sensitivity, specificity | ⚠️ UNVERIFIED | Code inspectable; never called in verified execution |
| 23 | Code | `IMG_SIZE = 128` | ✅ INSPECTABLE | Global constant |
| 24 | Code | `build_unet()` + `model` + `model.compile()` | ⚠️ UNVERIFIED | Standard U-Net, 2-channel input, 4-class softmax output |
| 26 | Code | `build_evidential_unet()` | ✅ VERIFIED (has output/summary) | Same architecture, softplus output instead of softmax |
| 29 | Code | `plot_model(model, ...)` | ✅ VERIFIED | Architecture diagram rendered |
| 31 | Code | Patient ID splitting | ⚠️ UNVERIFIED | Removes patient 355; slice-wise split (leakage risk) |
| 33 | Code | `DataGenerator` class | ⚠️ UNVERIFIED | Uses FLAIR + T1ce only; modality dropout implemented |
| 35 | Code | Slice ID generation | ✅ VERIFIED | Train=24900, Val=7400, Test=4500 slices |
| 36 | Code | Generator instantiation | ✅ VERIFIED | "Data generators instantiated successfully." |
| 38 | Code | Data layout bar chart | ✅ VERIFIED (with warning about legend) | Shows patient counts, not slice counts |
| 39 | Code | Class distribution analysis | ✅ PARTIALLY VERIFIED | Output truncated; analysis ran |
| 41 | Code | Class weight calculation | ⚠️ UNVERIFIED | Inverse-frequency weights calculated |
| 42 | Code | `kl_divergence()` + `evidential_loss()` | ⚠️ UNVERIFIED | EDL loss defined; never confirmed to train successfully |
| 44 | Code | `calculate_vacuity()` | ⚠️ UNVERIFIED | Correct formula: `K / S` |
| 45 | Code | `tf_dice_loss_custom()`, `tf_focal_loss_custom()`, `tf_unified_focal_loss()` | ⚠️ UNVERIFIED | Code inspectable |
| 47 | Code | Strict equal weights + `weighted_unified_focal_loss()` | ❌ BUG | `weighted_unified_focal_loss` returns a weighted scalar, not a per-pixel tensor; weight application is mathematically incorrect |
| 48 | Code | `strict_weighted_dice_loss()`, `strict_combined_loss()` | ⚠️ UNVERIFIED | Compiles `model` (standard U-Net) with combined Dice+Focal loss |
| 50 | Code | `perfect_balance_model` = `build_unet()` + AdamW | ⚠️ UNVERIFIED | Instantiates a **new** standard U-Net (not evidential); trains with `aug_train_generator` which is **never defined in inspectable cells** |
| 51 | Code | Save + download model | ❌ FAILED/MISSING | Uses `from google.colab import files` — Colab-only; no saved file locally |
| 53 | Code | Load `strict_training_log.csv` + plot curves | ❌ FAILED | CSV file does not exist; cell would crash |
| 55 | Code | Confusion matrix on test set | ⚠️ UNVERIFIED | Depends on trained `perfect_balance_model` |
| 56 | Code | Qualitative visual results | ⚠️ UNVERIFIED | Depends on trained model |
| 58 | Code | Class-specific Tversky loss + re-compile | ⚠️ UNVERIFIED | Fine-tuning setup defined |
| 60 | Code | Fine-tuning fit call | ⚠️ UNVERIFIED | References `aug_train_generator` — **undefined** |
| 61 | Code | Re-evaluate after fine-tuning | ⚠️ UNVERIFIED | Depends on trained model |
| 63 | Code | Uncertainty-error correlation | ⚠️ UNVERIFIED | Uses `1 - max(softmax_prob)` as "vacuity" — **this is NOT Dirichlet vacuity** |
| 65 | Code | Calibration curve (binned error rate) | ⚠️ UNVERIFIED | Depends on cell 63 running first |
| 68 | Code | Boundary vs. internal uncertainty | ⚠️ UNVERIFIED | Uses softmax model, but calls it "vacuity" |
| 69 | Code | Qualitative boundary uncertainty plot | ⚠️ UNVERIFIED | Same misidentification of softmax model uncertainty |
| 71 | Code | Zoomed interface analysis | ⚠️ UNVERIFIED | Depends on `found_suitable_slice` |
| 72 | Code | Zoomed crop figure | ⚠️ UNVERIFIED | Conditional on cell 71 |
| 73 | Code | Accuracy-rejection curve | ⚠️ UNVERIFIED | Clinically meaningful metric IF uncertainty is calibrated |
| 75 | Code | OoD / MRI artifact robustness test | ❌ BUG | Cell 98 (identical) uses `get_evidential_vacuity()` with `preds + 1.0`; but `perfect_balance_model` outputs **softmax**, not evidence. Applying Dirichlet formula to softmax probabilities is mathematically incorrect. |
| 76 | Code | ECE and Brier Score | ❌ BUG | Applies `alphas = pred_probs + 1.0` to softmax outputs. This is not a valid evidential transformation. |
| 78 | Code | Temperature scaling / calibration | ❌ BUG | Scales softmax outputs as if they were evidential. Invalid. |
| 81 | Code | Aleatoric vs. epistemic decomposition | ❌ BUG | Uses softmax model, applies Dirichlet formulas (vacuity = K/S). S computed from `softmax + 1`, giving artificially small S and inflated "epistemic uncertainty." |
| 84 | Code | Missing modality simulation | ⚠️ UNVERIFIED | Concept is valid (zero-out T1ce channel); uncertainty measure uses entropy on softmax (not evidential vacuity) |
| 86 | Code | `ClinicalSafetyGate` class | ⚠️ UNVERIFIED | Uses Shannon entropy on softmax — correctly labeled as entropy, but markdown calls it "Evidential" |
| 87 | Code | Robust fine-tuning setup with modality dropout | ⚠️ UNVERIFIED | Generator with `modality_dropout_prob=0.5` instantiated; no `.fit()` call shown |
| 88 | Code | MC-Dropout uncertainty + MLP learnable gate | ⚠️ UNVERIFIED | MC-Dropout is valid IF Dropout layers are active at inference; standard U-Net has only one Dropout(0.2) at bottleneck — very limited stochasticity |
| 89 | Code | 50-case pipeline evaluation | ⚠️ UNVERIFIED | Depends on trained model and learnable_gate |
| 92 | Code | Tiny U-Net inpainter | ⚠️ UNVERIFIED | Trains FLAIR→T1ce synthesis model on 15 batches (~240 slices); no quality evaluation |
| 93 | Code | HD95 + per-region metrics | ⚠️ UNVERIFIED | `robust_hd95()` uses **max directed Hausdorff**, NOT 95th percentile — see bug below |
| 94 | Code | 300-slice ablation evaluation | ⚠️ UNVERIFIED | No output; depends on full pipeline being ready |
| 98 | Code | Use Case 1: Artifacts (motion, RF noise) | ⚠️ UNVERIFIED | `get_evidential_vacuity()` applied to softmax model — invalid |
| 99 | Code | Use Case 2: Volume correlation | ⚠️ UNVERIFIED | No output; depends on trained model |
| 100 | Code | Use Case 3: ROC and PR curves | ⚠️ UNVERIFIED | Applies evidential alpha formula to softmax output — invalid |

---

## SECTION 3: VERIFIED FACTS

1. **Dataset:** BraTS 2020, accessed via KaggleHub (`awsaf49/brats20-dataset-training-validation`). Contains 369 training patients (minus patient 355 = 368 usable). License: CC-BY-SA 4.0.
2. **MRI Modalities available:** T1, T1ce, T2, FLAIR (4 modalities per patient, each 240×240×155 voxels).
3. **Model input:** Only **2 channels** — FLAIR (channel 0) and T1ce (channel 1). T1 and T2 are **excluded** from the model despite being loaded in visualization cells.
4. **Image resized** to 128×128 per slice. Each volume contributes 100 slices (indices 22–121).
5. **Split:** 24,900 training / 7,400 validation / 4,500 test **slices**. This is a slice-wise split, NOT patient-wise.
6. **Label encoding:** Original label 4 → remapped to 3 (Enhancing Tumor). Four classes: 0=Background, 1=Necrotic/Core, 2=Edema, 3=Enhancing.
7. **U-Net architecture:** Standard 4-level encoder-decoder with skip connections. Input: (128,128,2), Output: (128,128,4) with softmax. One Dropout(0.2) at bottleneck only.
8. **Evidential U-Net:** Same architecture but softplus + 1e-6 output (evidence, not probability). This is `evidential_model`, not the model trained in later cells.
9. **GPU confirmed:** 1 Physical GPU detected in the Colab/Kaggle environment.
10. **Pretrained models loaded:** `rastislav/model-x80-dcs65` and `rastislav/modelperclasseval` — these are **external pretrained checkpoints**, not models trained in this notebook.

---

## SECTION 4: BUGS AND CRITICAL ISSUES (PRIORITIZED)

### 🔴 CRITICAL — Fundamental Methodology Errors

#### BUG-001: Evidential formulas applied to softmax model (SEVERE)
**Location:** Cells 63, 65, 68, 69, 73, 75, 76, 78, 81, 98, 100  
**Problem:** `perfect_balance_model` is a **standard U-Net with softmax output** (defined in Cell 50 using `build_unet()`). However, cells throughout the notebook treat its output as Dirichlet evidence and apply evidential formulas:
- `alphas = pred_probs + 1.0` — invalid for softmax (values in [0,1])
- `S = sum(alphas)` gives ~5.0 for any 4-class softmax output regardless of confidence
- `vacuity = K / S = 4 / ~5 ≈ 0.8` — always near maximum, meaningless
- `get_evidential_vacuity()` used in Cell 98 explicitly treats softmax probabilities as Dirichlet evidence

**Impact:** All uncertainty quantification, calibration, ECE, Brier Score, aleatoric/epistemic decomposition, OoD detection, and safety gate results are built on this invalid foundation. The numbers produced will be numerically present but scientifically meaningless.

**Fix:** Either use `evidential_model` (which is defined but not trained in cells 50+), or correctly compute softmax-based uncertainty using Shannon entropy (`-sum(p * log(p))`), which the notebook does correctly in a few places (Cells 84, 86).

---

#### BUG-002: `aug_train_generator` is undefined (CRITICAL)
**Location:** Cells 50, 60  
**Problem:** The main training call `perfect_balance_model.fit(aug_train_generator, ...)` and the fine-tuning call both reference `aug_train_generator`. This variable **never appears in any visible code cell** in the notebook.  
**Impact:** The main training call would crash with `NameError: name 'aug_train_generator' is not defined`.  
**Evidence:** Cell 35 creates `training_generator`, Cell 36 creates `robust_train_generator` — neither is named `aug_train_generator`.  
**Conclusion:** Training as written **cannot execute** without defining this generator. The expected Dice scores in the comment (`"Expect Dice: WT=0.905, TC=0.865, ET=0.885"`) are therefore aspirational, not measured.

---

#### BUG-003: `robust_hd95()` computes max Hausdorff, NOT HD95 (SIGNIFICANT)
**Location:** Cell 93  
**Problem:**
```python
def robust_hd95(u, v):
    hd_u_v = directed_hausdorff(u_pts, v_pts)[0]
    hd_v_u = directed_hausdorff(v_pts, u_pts)[0]
    return max(hd_u_v, hd_v_u)  # <-- This is HD100, not HD95
```
HD95 requires computing the **95th percentile** of the surface distance distribution, not the maximum. `max(directed_hausdorff(...))` is the maximum Hausdorff distance (HD100), which is much more sensitive to outliers and single-pixel errors.  
**Impact:** Any reported HD95 values are actually HD100 values — this is a factual error in the evaluation methodology.  
**Fix:**
```python
from scipy.spatial.distance import cdist
def correct_hd95(u, v):
    u_pts = np.argwhere(u > 0)
    v_pts = np.argwhere(v > 0)
    if len(u_pts) == 0 or len(v_pts) == 0:
        return 50.0
    dist_matrix = cdist(u_pts, v_pts)
    hd_u_v = np.min(dist_matrix, axis=1)
    hd_v_u = np.min(dist_matrix, axis=0)
    return max(np.percentile(hd_u_v, 95), np.percentile(hd_v_u, 95))
```

---

#### BUG-004: Temperature scaling applied to softmax model as if evidential (SIGNIFICANT)
**Location:** Cell 78  
**Problem:** Temperature scaling is designed to re-calibrate the **logits** before softmax. The notebook instead divides softmax **evidence** by T (`scaled_ev = ev_tumor / T`) where `ev_tumor` is the raw softmax output treated as evidence. This operation has no theoretical basis for a standard softmax model.  
**Impact:** The reported calibration improvement after temperature scaling is meaningless for the standard U-Net model.

---

#### BUG-005: Slice-wise train/val/test split risks patient-level data leakage
**Location:** Cell 31  
**Problem:**
```python
train_test_ids, val_ids = train_test_split(train_and_test_ids, test_size=0.2)
train_ids, test_ids = train_test_split(train_test_ids, test_size=0.15)
```
This splits **patient IDs** (which is correct). However, Cell 35 then generates all 100 slices per patient ID for each split. So the split IS patient-level at the ID level — this is **not a leakage bug** in the splitting itself.  
**Residual concern:** The validation set is drawn from `train_and_val_directories` (the training+validation folder only), meaning the "test" set is still from the same patient population as training. The true held-out BraTS test set has no ground truth labels publicly.

---

#### BUG-006: MC-Dropout uncertainty from a near-deterministic model
**Location:** Cell 88  
**Problem:** `get_mc_dropout_uncertainty()` calls `model(x, training=True)` with `num_passes=5`. The `perfect_balance_model` (standard U-Net) has **only one Dropout(0.2) layer at the bottleneck**. With `training=True`, this layer is active, but the stochasticity is very limited — only the bottleneck features are randomly masked.  
**Impact:** MC-Dropout variance will be very small; the MLP gate trained on this variance may not generalize. True MC-Dropout uncertainty requires Dropout layers throughout the network, not just at the bottleneck.

---

### 🟡 MODERATE — Implementation Issues

#### BUG-007: `dice_coef` metric includes background class
**Location:** Cell 21  
**Problem:** `dice_coef` iterates over all 4 classes (0 = background). Background has enormous pixel count and near-perfect Dice, which inflates the mean Dice score reported during training.  
**Impact:** Reported training/validation Dice ≠ clinical tumor Dice. BraTS challenge uses per-region metrics (WT, TC, ET) which **exclude background**.

#### BUG-008: `weighted_unified_focal_loss` returns wrong shape
**Location:** Cell 47  
**Problem:**
```python
def weighted_unified_focal_loss(y_true, y_pred):
    unweighted_loss = tf_unified_focal_loss(y_true, y_pred)  # scalar
    sample_weights = tf.gather(class_weights, true_classes)  # (B, H, W)
    return unweighted_loss * sample_weights  # broadcast: scalar * (B,H,W)
```
The scalar loss is multiplied by a spatially-varying weight map, returning a tensor instead of a scalar. TensorFlow/Keras expects `loss` to return a scalar.  
**Impact:** This function is defined but Cell 48 uses `strict_combined_loss` instead, so the direct training impact is limited — but the function is broken.

#### BUG-009: Normalization uses batch-wide max, not per-sample
**Location:** Cell 33 (DataGenerator)  
**Problem:**
```python
X_max = np.max(X)
if X_max > 0:
    X = X / X_max
```
This normalizes the entire batch by the single maximum value across all samples and channels. One bright outlier pixel can cause all other samples to be compressed near zero.  
**Fix:** Normalize per-sample, per-channel (min-max or z-score).

#### BUG-010: Mask resizing uses `tf.image.resize` on one-hot masks
**Location:** Cell 33 (DataGenerator)  
**Problem:**
```python
mask_one_hot = tf.one_hot(tf.cast(y_temp, tf.int32), 4)
Y = tf.image.resize(mask_one_hot, (IMG_SIZE, IMG_SIZE))
```
`tf.image.resize` uses bilinear interpolation by default. Resizing a one-hot mask with bilinear interpolation creates soft, non-integer values (e.g., `[0.3, 0.4, 0.3, 0.0]`) at boundaries. These are not valid one-hot labels.  
**Fix:** Use `method='nearest'` for label masks: `tf.image.resize(mask_one_hot, (IMG_SIZE, IMG_SIZE), method='nearest')`.

#### BUG-011: `simple_modality_synthesis` is not a validated recovery method
**Location:** Cell 89  
**Problem:** `proxy = flair_channel ** 2` is used as the recovered T1ce channel. There is no physiological basis for this mapping, no ablation comparing it to a constant-zero channel, and no reported SSIM/PSNR between the synthesized and real T1ce channels.

#### BUG-012: Inpainter U-Net trained on same split as segmenter
**Location:** Cell 92  
**Problem:** The inpainter is trained using `training_generator[i]` batches. The training generator uses `train_slice_ids`. When the recovered T1ce is used in the ablation (Cell 94), the segmentation model evaluates on `test_generator`. However, the **inpainter was trained on training data** — the segmentation model then predicts on inpainter-recovered test samples. The inpainter test-time FLAIR→T1ce quality is not reported before being plugged into the segmentation pipeline.

---

### 🟢 MINOR — Code Quality and Clarity Issues

- Cell 2: `Model Per Class E...` output is truncated — the full path to `modelperclasseval` is not confirmed.
- Cell 15: `gif_your_nifti` installation via `git+https://...` in a notebook cell is fragile and unreproducible.
- Cell 38: `plt.legend()` generates a warning "No artists with labels" — minor code quality issue.
- Cell 41: Class weight variable named `weighted_class_weights` but later replaced by `STRICT_WEIGHTS_TENSOR` (Cell 48). There are now two competing weight systems.
- Cell 50: Comment says `"Expect Dice: WT=0.905, TC=0.865, ET=0.885"` — these are aspirational/cited values, **not measured results**. They must not be presented as achieved metrics.
- Cell 90 (MD): Claims this implements "SOTA" — no literature comparison is provided in code.
- Cells 95, 96 (MD): Describe results and interpretations for experiments that have no output cells.

---

## SECTION 5: COMPONENT STATUS SUMMARY

### 5.1 Data Pipeline
| Sub-component | Status | Notes |
|---|---|---|
| Dataset loading (NIfTI) | ✅ VERIFIED | nibabel, correct paths |
| Modality selection | ⚠️ CONCERN | 4 shown, 2 used (FLAIR + T1ce); T1, T2 silently dropped |
| Slice extraction | ✅ INSPECTABLE | Slices 22–121 from each volume |
| Resizing | ⚠️ BUG (BUG-010) | Mask interpolation incorrect |
| Normalization | ⚠️ BUG (BUG-009) | Batch-level max, not per-sample |
| Label remapping (4→3) | ✅ CORRECT | `y_temp[y_temp == 4] = 3` |
| One-hot encoding | ✅ CORRECT | `tf.one_hot(y_temp, 4)` |
| Patient-level split | ✅ CORRECT | Split on patient IDs, not slices |
| Class imbalance | ✅ ACKNOWLEDGED | Background >> tumor classes; weights calculated |
| Modality dropout | ⚠️ UNVERIFIED | Implemented in `DataGenerator`, not confirmed used in training |

### 5.2 Model Architecture
| Component | Status | Notes |
|---|---|---|
| Standard U-Net | ✅ VERIFIED | Architecture correct, 4-level, 32→64→128→256→512 filters |
| Evidential U-Net | ✅ DEFINED | Has softplus output; summary printed; **never trained in later cells** |
| `perfect_balance_model` | ⚠️ UNVERIFIED | Standard U-Net compiled; training call has undefined `aug_train_generator` |
| Skip connections | ✅ CORRECT | `concatenate` used correctly |
| Output activation | ⚠️ MISMATCH | Softmax in trained model; evidential formulas applied everywhere else |
| External pretrained models | ❓ UNKNOWN | `rastislav/model-x80-dcs65` loaded but never explicitly used |

### 5.3 Training
| Component | Status | Notes |
|---|---|---|
| Loss function design | ⚠️ IMPLEMENTED | Dice + Focal + Tversky; combinations defined |
| Evidential loss | ⚠️ UNVERIFIED | `evidential_loss()` defined; not confirmed used in any training call |
| Training execution | ❌ CANNOT VERIFY | `aug_train_generator` undefined; no saved logs |
| Callbacks (EarlyStopping, ReduceLR, Checkpoint) | ⚠️ DEFINED | Correct setup; no evidence they ran |
| Reported metrics in comments | ❌ UNVERIFIED | "Expect Dice: WT=0.905..." is aspirational |

### 5.4 Evaluation
| Component | Status | Notes |
|---|---|---|
| Dice coefficient | ⚠️ IMPLEMENTED | Includes background — inflates scores |
| Per-region metrics (WT, TC, ET) | ⚠️ IMPLEMENTED | Correct region definitions |
| HD95 | ❌ BUG | Actually computes HD100 (max Hausdorff) |
| Confusion matrix | ⚠️ IMPLEMENTED | Code correct; no output |
| Classification report | ⚠️ IMPLEMENTED | Code correct; no output |
| ROC / PR curves | ❌ BUG | Applies evidential formula to softmax output |

### 5.5 Uncertainty Estimation
| Component | Status | Notes |
|---|---|---|
| Shannon entropy (softmax) | ✅ CORRECTLY USED | Cells 84, 86 use `-sum(p*log(p))` correctly |
| Vacuity (Dirichlet) | ❌ BUG | Applied to softmax output (invalid) |
| MC-Dropout | ⚠️ IMPLEMENTED | Limited by single Dropout layer |
| Aleatoric vs. epistemic | ❌ BUG | Decomposition invalid for softmax model |
| Calibration (ECE, Brier) | ❌ BUG | Built on invalid evidential transformation |
| Temperature scaling | ❌ BUG | Applied incorrectly to softmax |

### 5.6 Safety Gate
| Component | Status | Notes |
|---|---|---|
| Entropy threshold gate | ✅ CONCEPTUALLY VALID | Entropy correctly computed in Cells 84, 86 |
| `ClinicalSafetyGate` class | ✅ CONCEPTUALLY VALID | Shannon entropy used correctly |
| Learnable MLP gate | ⚠️ UNVERIFIED | Trained on MC-Dropout variance (limited); no output |
| Threshold selection methodology | ❌ MISSING | `uncertainty_threshold=0.15` is hardcoded without justification |
| Gate evaluation metrics | ❌ MISSING | False accept rate, false reject rate not computed |

### 5.7 Modality Recovery
| Component | Status | Notes |
|---|---|---|
| Missing modality simulation | ✅ CONCEPTUALLY VALID | Zero-out channel is standard approach |
| Heuristic recovery (`FLAIR²`) | ❌ UNSUPPORTED | No physiological basis; no quality metric |
| U-Net inpainter | ⚠️ IMPLEMENTED | 5-epoch training on ~240 slices; quality not evaluated |
| Recovery evaluation | ⚠️ UNVERIFIED | Pipeline code written; no output confirmed |

---

## SECTION 6: WHAT IS GENUINELY NOVEL

These components, if properly implemented, represent reasonable research contributions for a student group project:

1. **Modality dropout training** — training the segmenter with randomly zeroed channels to build inherent robustness.
2. **Learned safety gate** — training an MLP classifier on uncertainty features to distinguish clean vs. corrupted inputs.
3. **Detect-Reject-Recover pipeline** — the end-to-end design of: predict → gate → recover if rejected.
4. **Uncertainty at tumor boundaries** — comparing model uncertainty at boundaries vs. interior is a valid and publishable analysis.

These are **not novel** (well-established prior work exists):
- Standard U-Net for BraTS segmentation (baseline from 2015).
- Evidential deep learning (Sensoy et al., 2018).
- MC-Dropout uncertainty (Gal & Ghahramani, 2016).
- Temperature scaling calibration (Guo et al., 2017).

---

## SECTION 7: MOST URGENT ISSUES TO FIX

| Priority | Issue | Fix Required |
|---|---|---|
| 🔴 1 | BUG-001: Softmax model treated as evidential everywhere | Either train `evidential_model` OR use only Shannon entropy for uncertainty |
| 🔴 2 | BUG-002: `aug_train_generator` undefined — training can't run | Define the augmentation generator |
| 🔴 3 | BUG-003: HD95 is actually HD100 | Replace with percentile-based implementation |
| 🟡 4 | BUG-010: Mask resizing uses bilinear interpolation | Add `method='nearest'` |
| 🟡 5 | BUG-009: Batch-level normalization | Normalize per-sample, per-channel |
| 🟡 6 | BUG-006: MC-Dropout with single Dropout layer | Add Dropout layers throughout decoder |
| 🟡 7 | BUG-007: Background included in Dice metric | Separate tumor-only Dice from overall Dice |
| 🟢 8 | BUG-011: No quality evaluation for heuristic recovery | Add SSIM/PSNR vs. real T1ce |
| 🟢 9 | Missing environment file | Create `requirements.txt` |
| 🟢 10 | No README | Create `README.md` with honest limitations |

---

## SECTION 8: WHAT CAN BE CLAIMED HONESTLY

### Can claim:
- "We implemented a U-Net-based brain tumor segmentation pipeline using BraTS 2020."
- "We designed and implemented a `DataGenerator` supporting on-the-fly modality dropout for robustness training."
- "We defined and explored three loss functions: Dice-Focal combination, Tversky loss with class-specific alpha/beta, and Evidential Deep Learning loss."
- "We designed a two-stage safety pipeline: an entropy-based threshold gate and a learned MLP gate trained on MC-Dropout uncertainty features."
- "We designed a Detect-Reject-Recover pipeline with a heuristic and a learned (U-Net) modality synthesis fallback."
- "We identified and documented a critical inconsistency between the model's output activation (softmax) and the uncertainty formulas (Dirichlet evidential) applied to it."

### Cannot claim:
- Any specific Dice score (WT=0.905, TC=0.865, ET=0.885) — training was never confirmed to run.
- "We implemented evidential deep learning uncertainty" — the evidential model was defined but not trained.
- "Our safety gate achieves X% detection rate" — no output exists.
- "HD95 of Y" — the implementation computes HD100.
- Calibration metrics (ECE, Brier) — built on invalid evidential transformation.

---

## SECTION 9: NEXT STEPS (ORDERED)

1. **Fix the workspace:** Create `requirements.txt`. Set up environment.
2. **Fix `aug_train_generator`** in Cell 50 — define it or replace with `training_generator`.
3. **Fix BUG-001** — decide: use `evidential_model` or consistently use Shannon entropy.
4. **Fix BUG-003** — replace `robust_hd95()` with correct percentile implementation.
5. **Fix BUG-010** — mask resizing nearest-neighbor.
6. **Run a tiny forward-pass test** — confirm shapes without data.
7. **Document pretrained model usage** — clarify what `rastislav/model-x80-dcs65` provides.
8. **Begin Learning Modules** — teach each component systematically.

---

*Audit conducted by automated inspection of notebook code and saved cell outputs. No execution was performed in the current environment. All "UNVERIFIED" items require a GPU environment with BraTS 2020 data to confirm.*
