# FailSafeAI: Comprehensive Project Walkthrough & Technical Guide

This guide details the complete end-to-end architecture, mathematics, failure analysis, and interview talking points for **FailSafeAI: A Safety-Gated Pipeline for Brain Tumor Segmentation with Missing MRI Modalities**.

---

## 1. How an MRI Sample Enters the System

1. **Storage & Ingestion:**
   Data is stored in HDF5 format (`.h5`), where each file represents a single 2D axial slice extracted from a 3D multi-modal MRI volume (e.g. BraTS 2020).
2. **Key Inspection:**
   Each `.h5` file contains:
   - `image`: shape `(240, 240, 4)` float64 containing 4 aligned modalities:
     - Channel 0: **FLAIR** (Fluid Attenuated Inversion Recovery — highlights peritumoral edema)
     - Channel 1: **T1** (Native T1 — structural baseline)
     - Channel 2: **T1ce** (T1 Contrast-Enhanced / Gadolinium — highlights hyper-vascular active enhancing tumor)
     - Channel 3: **T2** (T2-weighted — highlights fluid and general tissue structure)
   - `mask`: shape `(240, 240, 3)` uint8 containing mutually exclusive categorical labels:
     - Channel 0: **Edema** (Class 1)
     - Channel 1: **Necrotic / Non-Enhancing Tumor Core** (Class 2)
     - Channel 2: **Enhancing Tumor** (Class 3)
     - *Background (Class 0)* is implicit and inferred as $1 - \sum_{k=0}^{2} \text{mask}_k$.
3. **Selected Input Subset:**
   In our baseline, we select `(FLAIR, T1ce)` (indices 0 and 2), providing the critical biological contrast cues for tumor boundaries.

---

## 2. Input Normalization and Tensor Shaping

1. **Spatial Resampling:**
   The `(240, 240, 2)` slice is bilinearly downsampled to `(128, 128, 2)` to optimize memory and CPU compute efficiency while preserving anatomical detail.
2. **Intensity Scaling:**
   Each modality channel is independently normalized to $[0, 1]$ via min-max scaling:
   $$X_{c, \text{norm}} = \frac{X_c - \min(X_c)}{\max(X_c) - \min(X_c) + \epsilon}$$
3. **PyTorch Tensor Formatting:**
   The tensor is transposed from channel-last `(H, W, C)` to channel-first `(C, H, W)` and batched:
   $$\text{Input Shape} = (B, 2, 128, 128), \quad \text{dtype} = \text{float32}$$

---

## 3. How the U-Net Produces a Segmentation

1. **Encoder-Decoder Topology (`UNet2D` in `src/models/unet.py`):**
   - **Encoder:** 4 downsampling stages with $3 \times 3$ double convolutions, BatchNorm, and ReLU activations, followed by $2 \times 2$ MaxPool. Feature channels expand from $2 \rightarrow 32 \rightarrow 64 \rightarrow 128 \rightarrow 256 \rightarrow 512$.
   - **Bottleneck:** Features at $8 \times 8$ resolution with Spatial Dropout ($p = 0.2$) for regularization.
   - **Decoder:** 4 upsampling stages using ConvTranspose2d ($2 \times 2$, stride 2) and skip connections concatenated from corresponding encoder stages, followed by DoubleConv blocks.
   - **Output Projection:** $1 \times 1$ convolution reducing 32 channels to 4 output logits:
     $$\text{Logits Shape} = (B, 4, 128, 128)$$
2. **Probability & Label Generation:**
   Softmax produces class probability maps $P \in [0, 1]^{(B, 4, 128, 128)}$:
   $$P(y=k \mid x) = \frac{\exp(z_k)}{\sum_{j=0}^{3} \exp(z_j)}$$
   The hard categorical segmentation mask is obtained via $\hat{y} = \arg\max_k P(y=k \mid x)$.

---

## 4. How Dice and HD95 Are Calculated

### Dice Similarity Coefficient (DSC)
Measures volumetric spatial overlap between binary ground truth $Y$ and prediction $\hat{Y}$:
$$\text{Dice}(Y, \hat{Y}) = \frac{2 |Y \cap \hat{Y}| + \epsilon}{|Y| + |\hat{Y}| + \epsilon}$$
- **Whole Tumor (WT):** Evaluates all tumor classes ($Y \ge 1$ vs $\hat{Y} \ge 1$).
- **Tumor Core (TC):** Evaluates core regions ($Y \in \{2, 3\}$ vs $\hat{Y} \in \{2, 3\}$).
- **Enhancing Tumor (ET):** Evaluates active tumor ($Y = 3$ vs $\hat{Y} = 3$).

### 95th Percentile Hausdorff Distance ($HD_{95}$)
Measures the maximum distance from a point in one contour to the nearest point in the other, evaluated at the 95th percentile to eliminate outlier sensitivity:
$$\text{HD}_{95}(A, B) = \max \left( P_{95} \min_{b \in B} \|a - b\|_2, \; P_{95} \min_{a \in A} \|b - a\|_2 \right)$$
Implemented in `src/metrics.py` via `scipy.spatial.distance.cdist`. When one mask is empty while the other contains points, a bounded penalty of 50.0 pixels is assigned.

---

## 5. How Missing Modalities Are Simulated

In clinical workflows, scanners may fail, motion artifacts can corrupt sequences, or patients with renal insufficiency may be unable to receive Gadolinium contrast.
In our evaluation pipeline (`scripts/evaluate.py`), this is simulated by zeroing out the T1ce channel:
$$\tilde{X}[:, 1, :, :] = 0.0$$
This simulates complete contrast sequence loss while preserving native anatomical structure in FLAIR.

---

## 6. How the Safety Gate Decides What to Do

### The "Overconfidence Failure Mode" Discovery
Initial assumptions held that missing modalities would produce high Shannon predictive entropy across the image. 
**Actual finding:** When T1ce is zeroed, the U-Net does *not* produce high entropy across the background; instead, it collapses into predicting Background (Class 0) with 99%+ confidence! Global pixel entropy actually drops by 9%.

### The Solution: `MultiSignalClinicalSafetyGate` (`src/pipeline/safety_gate.py`)
1. **Stage 1 (Hardware Sensor Integrity Check):**
   Computes the spatial variance / standard deviation across each modality channel:
   $$\sigma_c = \text{std}(X_c)$$
   If $\sigma_c < 0.02$, the gate detects a dead scanner channel or unacquired sequence, immediately issuing:
   $$\text{REJECT \& ROUTE TO RECOVERY}$$
2. **Stage 2 (Predictive Foreground Entropy Check):**
   To catch anatomical ambiguities and boundary errors without being drowned out by millions of trivial background pixels, entropy is calculated strictly over predicted foreground pixels ($k > 0$):
   $$H_{\text{norm}}(p) = -\frac{1}{\ln(4)} \sum_{k=0}^{3} p_k \ln(p_k + 1e-12)$$
   If mean foreground entropy $H_{\text{fg}} > 0.95$, the gate issues:
   $$\text{REJECT \& ESCALATE TO RADIOLOGIST}$$
3. **Acceptance:**
   If both stages pass, the gate issues:
   $$\text{ACCEPT PREDICTION: Safe for Autonomous Diagnostic Pipeline}$$

---

## 7. How Modality Recovery Works

1. **Architecture (`TinyInpainter2D` in `src/models/inpainter.py`):**
   A lightweight 2-level conditional U-Net (32k parameters) that learns the non-linear translation from FLAIR intensity patterns to T1ce contrast enhancement.
   - Input: $(B, 1, H, W)$ [FLAIR]
   - Output: $(B, 1, H, W)$ [Synthesized T1ce] bounded in $[0, 1]$ via Sigmoid.
2. **Training & Convergence:**
   Trained with MSE loss against paired ground truth T1ce slices. Loss converged from $0.136 \rightarrow 0.040$.
3. **Re-segmentation Step:**
   The synthesized T1ce channel is concatenated with the available FLAIR scan to form a reconstructed input:
   $$\hat{X} = [\text{FLAIR}, \; \hat{T}_{\text{1ce}}] \in \mathbb{R}^{B \times 2 \times 128 \times 128}$$
   This reconstructed volume is passed back through `UNet2D`, restoring Whole Tumor Dice from **0.59 to 0.72** and cutting $HD_{95}$ boundary error from **13.23 px to 5.82 px**.

---

## 8. How the Experiments Are Evaluated

The evaluation harness (`scripts/evaluate.py`) benchmarks held-out patient slices under three conditions:
1. **Clean Baseline:** Full input $(FLAIR + T1ce)$.
2. **Sensor Failure:** Missing $T1ce$ modality ($T1ce = 0.0$).
3. **Inpainting Recovery:** Missing $T1ce$ replaced by $\hat{T}_{\text{1ce}}$ synthesized from FLAIR.

Metrics recorded per slice:
- WT Dice, TC Dice, ET Dice
- WT $HD_{95}$ boundary distance
- Safety gate acceptance and escalation decisions

---

## 9. What the Project Currently Cannot Prove (Honest Research Limitations)

When discussing this project in technical interviews, maintain absolute scientific integrity by presenting these clear limitations:
1. **2D Slice Approximation:** The pipeline processes 2D axial slices rather than 3D volumetric convolutions. Inter-slice spatial continuity is not modeled.
2. **Modality Subset:** The baseline evaluates FLAIR + T1ce rather than all 4 BraTS sequences simultaneously.
3. **Fine Micro-Vascular Detail:** Synthesized T1ce channels capture gross lesion morphology but cannot replicate micro-vascular enhancement details that only true intravenous Gadolinium contrast can resolve.
4. **Safety Gating is Heuristic:** The two-stage safety gate provides empirical error detection for a research prototype, not a certified clinical guarantee. Clinical deployment requires rigorous prospective multi-center validation.
