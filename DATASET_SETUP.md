# FailSafeAI: Dataset Setup & Preprocessing Specification

---

## 1. Dataset Origin & Ground Truth

The local dataset at `Dataset/BraTS2020_training_data/content/data` contains pre-sliced 2D HDF5 files from the **BraTS 2020 (Brain Tumor Segmentation Challenge)**.

### File Inventory:
- **Total Files:** 57,195 `.h5` files (~7.4 GB)
- **Subject Count:** 369 distinct brain volumes (155 slices per patient volume)
- **Tumor-Bearing Slices:** 24,422 slices
- **Empty / Background-Only Slices:** 32,773 slices

---

## 2. H5 Internal Data Schema

Each `.h5` slice file contains two HDF5 datasets:

```python
with h5py.File("volume_100_slice_70.h5", "r") as f:
    img = f["image"][:]  # Shape: (240, 240, 4), dtype: float64
    mask = f["mask"][:]  # Shape: (240, 240, 3), dtype: uint8
```

### Image Channels (Modality Ordering):
- `Channel 0`: **FLAIR** (Fluid-Attenuated Inversion Recovery) — High intensity in peritumoral edema.
- `Channel 1`: **T1** (Native T1-weighted) — High contrast between gray and white matter.
- `Channel 2`: **T1ce** (T1 Contrast-Enhanced) — Hyperintense active enhancing tumor margins.
- `Channel 3`: **T2** (T2-weighted) — Hyperintense cerebrospinal fluid and edema.

### Mask Channels (Mutually Exclusive Sub-Regions):
- `Mask Channel 0`: **Peritumoral Edema (ED)** — Class 1
- `Mask Channel 1`: **Necrotic & Non-Enhancing Tumor Core (NCR/NET)** — Class 2
- `Mask Channel 2`: **Active Enhancing Tumor (ET)** — Class 3
- Non-Tumor Healthy Parenchyma / Background: Inferred as `1.0 - sum(channels)` — Class 0

### BraTS Composite Regions:
- **Whole Tumor (WT):** `ED + NCR/NET + ET` (Classes 1, 2, 3)
- **Tumor Core (TC):** `NCR/NET + ET` (Classes 2, 3)
- **Enhancing Tumor (ET):** `ET` (Class 3)

---

## 3. Preprocessing & Normalization Pipeline

1. **Spatial Rescaling:** Slices are resized from $240 \times 240$ to $128 \times 128$ for optimal GPU memory and training speed.
   - Images are resized via bilinear interpolation (`cv2.INTER_LINEAR`).
   - Masks are strictly resized via nearest-neighbor interpolation (`cv2.INTER_NEAREST`) to prevent non-integer label artifacts.
2. **Channel Selection:** Two diagnostic channels are selected: FLAIR (Channel 0) and T1ce (Channel 2).
3. **Per-Slice Normalization:** Each modality channel is individually normalized to the range $[0.0, 1.0]$:
   $$\hat{X}_c = \frac{X_c - \min(X_c)}{\max(X_c) - \min(X_c) + \epsilon}$$
   *(Resolves BUG-009 where batch-wide maximum suppressed low-intensity slices).*

---

## 4. Subject-Stratified Splitting Protocol

To prevent **patient-level data leakage** (where adjacent slices of the same subject appear in both training and test sets), splits are strictly partitioned by patient volume ID:

| Split Partition | Patient Volumes | Slices (Tumor-Positive) | Purpose |
|:---|:---:|:---:|:---|
| **Training Set** | 258 volumes (70%) | 17,151 | Parameter optimization & backpropagation |
| **Validation Set** | 55 volumes (15%) | 3,570 | Hyperparameter tuning & threshold calibration |
| **Test Set** | 56 volumes (15%) | 3,701 | Unbiased benchmark evaluation |
| **Total** | **369 volumes** | **24,422** | Zero patient overlap between splits |
