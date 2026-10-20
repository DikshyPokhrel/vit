# FailSafeAI: Quantitative Benchmark & Experimental Results

## 1. Overview & Evaluation Protocol
All experiments were conducted on held-out test volumes from the **BraTS 2020 Dataset** (57,195 axial HDF5 slices across 369 glioblastoma patients). 

### Data Partitioning (Zero-Leakage Guarantee)
- Patient-level splitting: 258 train patients (17,151 slices), 55 validation patients (3,570 slices), 56 test patients (3,674 slices).
- No slices from any patient in the test set were ever seen during training or threshold calibration.
- Modalities evaluated: Channel 0 (FLAIR), Channel 1 (T1ce).
- Target spatial resolution: $128 \times 128 \times 2$.

---

## 2. Multi-Condition Benchmark Results

The pipeline was evaluated across three realistic clinical scenarios on 60 consecutive tumor-bearing test slices:

| Condition | Modalities Present | WT Dice $\uparrow$ | TC Dice $\uparrow$ | ET Dice $\uparrow$ | WT HD95 (px) $\downarrow$ | Gate Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A. Complete Acquisition** | FLAIR + T1ce | **0.7611** | **0.6292** | **0.5898** | **4.72** | **100.0% Accepted** |
| **B. Hardware Sensor Drop** | FLAIR + Missing T1ce (0.0) | 0.5934 | 0.4571 | 0.4132 | 13.23 | **100.0% Escalated** |
| **C. Modality Recovery** | FLAIR + Inpainted T1ce | **0.7255** | **0.6731** | **0.6384** | **5.82** | **Rescued Pipeline** |

### Key Observations:
1. **Severe Degradation under Missing Modality:**
   When T1ce contrast is missing, Whole Tumor Dice falls by **16.8%**, Tumor Core Dice drops by **17.2%**, and boundary error ($HD_{95}$) nearly triples from **4.72 px to 13.23 px**.
2. **Clinical Safety Gate Performance:**
   Stage 1 sensor activity detection ($\sigma < 0.02$) successfully flagged **100.0%** of corrupted slices, preventing corrupted, under-segmented masks from silently propagating to automated treatment planning.
3. **Efficacy of Inpainting Recovery (`TinyInpainter2D`):**
   Reconstructing the missing T1ce contrast sequence via conditional U-Net synthesis restored Whole Tumor Dice from **0.5934 to 0.7255** (recovering 79% of the lost overlap) and reduced $HD_{95}$ boundary error back down to **5.82 px**.

---

## 3. Metric Formulations & Mathematical Rigor

### Whole Tumor (WT), Tumor Core (TC), and Enhancing Tumor (ET)
- **WT**: $\text{Edema} \cup \text{Necrotic Core} \cup \text{Enhancing Tumor}$ (Classes 1, 2, 3)
- **TC**: $\text{Necrotic Core} \cup \text{Enhancing Tumor}$ (Classes 2, 3)
- **ET**: $\text{Enhancing Tumor}$ (Class 3)

### Hausdorff Distance 95th Percentile ($HD_{95}$)
Computed via Euclidean distance point clouds using `scipy.spatial.distance.cdist`:
$$\text{HD}_{95}(A, B) = \max \left( P_{95} \min_{b \in B} \|a - b\|_2, \; P_{95} \min_{a \in A} \|b - a\|_2 \right)$$
*Unlike maximum Hausdorff distance ($HD_{100}$), which is easily destabilized by a single spurious false-positive pixel, $HD_{95}$ is robust and reflects genuine clinical boundary alignment.*

---

## 4. Reproducing the Benchmark
To reproduce these exact figures and JSON metrics:
```bash
python scripts/evaluate.py --max-batches 15
```
Results will be saved to `results/benchmark_experiment_results.json`.
