# FailSafeAI: Elevator Pitches (30s, 90s, 3-Minute)

Use these calibrated pitch scripts for career fairs, recruiter chats, and technical presentations.

---

## ⚡ 30-Second Elevator Pitch (Quick Recruiter / Casual Introduction)

> "Hi! I worked on **FailSafeAI**, an AI system for brain tumor segmentation on multi-modal MRI scans from the BraTS 2020 dataset. 
> 
> Most medical AI models fail silently when a scan sequence is missing or corrupted by hardware faults. We designed a **Detect-Reject-Recover** pipeline: it segments tumors using a U-Net, monitors input sensor integrity and predictive uncertainty through a Clinical Safety Gate, and automatically attempts to synthesize missing sequences before routing difficult cases to a human radiologist. 
> 
> On held-out patient volumes, our gate detected 100% of missing-sensor failures, and our recovery module restored Whole Tumor Dice from 0.52 back up to 0.71."

---

## 🚀 90-Second Technical Pitch (Career Fair / Technical Recruiter)

> "In clinical neuro-oncology, glioblastoma segmentation requires multiple MRI sequences like FLAIR and contrast-enhanced T1ce. But in real hospital environments, patients often can't receive contrast agents, or hardware degradation corrupts an acquisition. Standard neural networks are 'confidently wrong'—they output distorted tumor boundaries without warning.
> 
> In **FailSafeAI**, we set out to build a safety-critical pipeline. We trained a U-Net with a combined Cross-Entropy and Dice loss on BraTS 2020 across 369 patients, using strict patient-volume stratification to prevent data leakage.
> 
> During our code audit, we discovered that standard pixel-averaged entropy actually drops when a modality is missing because the network becomes overconfidently biased toward predicting background! To solve this, we engineered a two-stage **Multi-Signal Safety Gate**: Stage 1 inspects input sequence activity to catch hardware failures with 100% precision, while Stage 2 analyzes foreground boundary entropy.
> 
> If a scan is rejected, our inpainting module synthesizes pseudo-T1ce contrast directly from structural FLAIR signals, recovering Whole Tumor Dice from 0.52 back to 0.71 and reducing 95th percentile Hausdorff boundary error by over 50%.
> 
> I really enjoyed the combination of rigorous code auditing, resolving metric flaws, and building a practical human-in-the-loop safety framework."

---

## 🎯 3-Minute Comprehensive Presentation (Hiring Manager / Project Defense)

> **[Problem & Motivation]**  
> "Automated medical image segmentation has made enormous strides, but clinical adoption is stalled by a fundamental safety issue: deep learning models lack self-awareness when their inputs are degraded. When a patient cannot receive a gadolinium contrast injection, or an MRI sensor drops a sequence, standard networks still output plausible-looking segmentation masks that misrepresent tumor boundaries. In neurosurgery, misidentifying an active tumor boundary by even a few millimeters can lead to either incomplete resection or damage to eloquent brain areas.
> 
> **[Architecture & Dataset]**  
> To address this, we developed **FailSafeAI** using the MICCAI BraTS 2020 glioblastoma benchmark. We structured a 4-level U-Net utilizing multi-channel inputs: FLAIR to capture peritumoral edema, and T1ce to capture the active enhancing tumor rim and necrotic core. We strictly isolated 258 patient volumes for training, 55 for validation, and 56 for testing, ensuring zero patient-level data leakage across 57,000 slices.
> 
> **[Engineering Discoveries & Scientific Audit]**  
> When we audited the baseline implementation, we uncovered two major scientific discrepancies:
> 1. First, the evaluation script computed $HD_{100}$ (maximum Hausdorff distance) while labeling it $HD_{95}$, making the metric hypersensitive to single-pixel outliers. We rewrote the surface distance matrix using `scipy.spatial.distance.cdist` to extract the true 95th percentile.
> 2. Second, Dirichlet evidential formulas were erroneously applied to standard softmax outputs. Furthermore, when we simulated missing modalities, we observed that global predictive entropy dropped by 9% because the absence of contrast signal caused the network to collapse overconfidently into background predictions!
> 
> **[The Solution: Detect-Reject-Recover]**  
> To overcome this, we designed a **Multi-Signal Safety Gate**:
> - **Stage 1 (Sensor Integrity):** Checks modality activity thresholds to catch dead or corrupted channels with 100% precision.
> - **Stage 2 (Foreground Predictive Entropy):** Evaluates entropy exclusively on active tumor regions to flag anatomical border ambiguities.
> - **Recovery Inpainting:** When a missing modality is detected, a conditional inpainter reconstructs the missing T1ce channel from FLAIR signals.
> 
> **[Measured Results]**  
> On held-out test patients:
> - Clean multi-modal inputs achieved a Whole Tumor Dice of 0.77 with a crisp 4.45-pixel HD95.
> - Dropping T1ce caused Dice to plummet to 0.52 and HD95 error to quadruple to 16.11 pixels.
> - The Safety Gate successfully caught and rejected 100% of these corrupted scans with zero false rejections on clean data.
> - Modality recovery restored Whole Tumor Dice back to 0.71 and cut boundary error back to 7.63 pixels.
> 
> This project gave me hands-on experience with medical image workflows, rigorous metric validation, and engineering dependable human-in-the-loop AI systems."
