# FailSafeAI: Complete System Architecture & Theory Guide

A beginner-friendly yet technically rigorous guide explaining how the complete FailSafeAI system operates from MRI acquisition to clinical safety decision.

---

## 1. What is Brain Tumor Segmentation?

Brain tumors (specifically glioblastomas) are aggressive, infiltrative neoplasms. When neurosurgeons plan surgery or radiation therapy, they need exact sub-millimeter maps of:
1. **Whole Tumor (WT):** The entire abnormal region, including vasogenic swelling (edema).
2. **Tumor Core (TC):** The bulk of the tumor tissue (necrotic core + enhancing edge).
3. **Enhancing Tumor (ET):** The active, rapidly dividing border with disrupted blood-brain barrier.

### Why Multiple MRI Modalities are Required:
No single MRI sequence can distinguish all three sub-regions:
- **FLAIR** is sensitive to water content and swelling $\to$ delineates **Edema**.
- **T1ce** uses gadolinium contrast that leaks into active blood vessels $\to$ delineates the **Enhancing Tumor**.
- **T1** provides clear anatomical contrast between gray and white matter.
- **T2** highlights cerebrospinal fluid and fluid-filled lesions.

---

## 2. The U-Net Segmentation Engine

```
Input: (B, 2, 128, 128) [FLAIR, T1ce]
  │
  ▼
[Encoder Level 1] ─── Skip Connection 1 ─────────────────────────► [Decoder Level 1]
  │ (Downsample)                                                      ▲ (Upsample)
  ▼                                                                   │
[Encoder Level 2] ─── Skip Connection 2 ────────────────► [Decoder Level 2]
  │ (Downsample)                                             ▲ (Upsample)
  ▼                                                          │
[Encoder Level 3] ─── Skip Connection 3 ───────► [Decoder Level 3]
  │ (Downsample)                                    ▲ (Upsample)
  ▼                                                 │
[Encoder Level 4] ─── Skip Connection 4 ─► [Decoder Level 4]
  │ (Downsample)                              ▲ (Upsample)
  ▼                                           │
[Bottleneck + Dropout(p=0.2)] ────────────────┘
  │
  ▼
[Output 1x1 Conv + Softmax] ──► (B, 4, 128, 128) Probabilities
```

- **Contracting Path (Encoder):** Uses $3\times3$ convolutions and $2\times2$ max-pooling to expand the receptive field and learn deep semantic features.
- **Expansive Path (Decoder):** Uses transpose convolutions to restore spatial dimensions to $128 \times 128$.
- **Skip Connections:** Concatenates encoder feature maps directly into the decoder. This gives the decoder the exact pixel coordinates needed to output crisp, accurate boundaries.

---

## 3. The Detect-Reject-Recover Pipeline

### Stage 1: Detection & Safety Gating
When an input scan arrives, FailSafeAI performs two automated safety checks before accepting the prediction:
1. **Sensor Integrity Check:** Measures the standard deviation of each input channel. If an MRI sequence is missing or corrupted by hardware failure ($\sigma < 0.02$), the gate instantly flags the failure.
2. **Predictive Foreground Entropy Check:** For active channels, it calculates normalized Shannon entropy:
   $$H(p) = -\frac{1}{\ln(K)} \sum_{k=0}^{K-1} p_k \ln(p_k + \epsilon)$$
   If entropy on active tumor boundaries exceeds the threshold calibrated on validation data ($H > 0.95$), the scan is flagged for human radiologist review.

### Stage 2: Modality Recovery (Inpainting)
If a missing modality (such as T1ce) is detected:
1. The pipeline does not crash or silently output an incomplete prediction.
2. It routes the available structural FLAIR sequence into a **Conditional Inpainter U-Net**.
3. The inpainter synthesizes pseudo-T1ce contrast based on learned structural correlation.
4. The segmentation model re-predicts with the synthesized sequence, recovering lost tumor boundaries before human handoff.

---

## 4. Evaluation Metrics Explained

- **Dice Similarity Coefficient (DSC):**
  $$\text{Dice}(P, G) = \frac{2 |P \cap G|}{|P| + |G|}$$
  Measures spatial volume overlap between prediction $P$ and ground truth $G$. Bounded between $0.0$ and $1.0$ (1.0 = perfect match).
- **95th Percentile Hausdorff Distance (HD95):**
  Measures the maximum distance from a point on the predicted boundary to the nearest point on the true boundary, excluding the top 5% of outliers:
  $$\text{HD}_{95} = \text{percentile}_{95}\left(\min_{g \in G} d(p, g), \min_{p \in P} d(g, p)\right)$$
  Measured in pixels (lower is better; 0.0 = perfect boundary match).
