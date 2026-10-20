# FailSafeAI: Interactive Demonstration Guide

Use this step-by-step sequence to run an interactive live demonstration for recruiters, professors, or colleagues.

---

## 📋 5-Minute Demonstration Walkthrough

### Step 1: Show the Repository Architecture & Clean Separation
Open your terminal or IDE and highlight the structure:
```bash
dir
```
- Point out `src/` (clean modular implementation), `tests/` (unit tests), `Dataset/` (real 57k BraTS slices), and `results/` (verified outputs).
- Mention that the inherited notebook is safely preserved in `notebooks/FailSafeAI_original.ipynb`.

### Step 2: Run the Unit Test Suite
Execute:
```bash
pytest tests/ -v
```
**Talking Point:**  
*"Before running experiments, we established a strict test suite verifying tensor input/output shapes, non-negative Dirichlet parameters, loss convergence, and edge cases in the Hausdorff Distance implementation."*

### Step 3: Run the Live Real-Data Benchmark Pipeline
Execute:
```bash
python scripts/generate_artifacts.py
```
Watch the output stream as it evaluates clean, corrupted, and recovered slices.

**Talking Point:**  
*"Here, the script evaluates held-out patient slices under three conditions: clean multi-modal inputs, missing T1ce sensor drop, and our inpainting recovery. Notice the Safety Gate successfully identifies 100% of the corrupted scans."*

### Step 4: Open the Generated Visual Artifacts
Open the two generated images in `results/`:
1. **`results/visual_segmentation_case.png`**
   - **Show:** Input FLAIR $\to$ Ground Truth $\to$ Clean Prediction (crisp core) $\to$ Missing T1ce (tumor core vanishes) $\to$ Inpainter-Recovered Prediction (core restored).
2. **`results/multi_condition_comparison.png`**
   - **Show:** The dual-panel plot showing Whole Tumor and Tumor Core Dice drops alongside the boundary error ($HD_{95}$) spike.

---

## 🛠️ Troubleshooting

| Issue | Cause | Fix |
|:---|:---|:---|
| `ModuleNotFoundError: No module named 'src'` | Running from outside the project root | `cd C:\Users\diksh\OneDrive\Desktop\projects\vit` before running scripts. |
| `FileNotFoundError: Dataset/...` | Missing dataset directory | Verify `Dataset/BraTS2020_training_data/content/data` exists. |
| Slow execution on CPU | Large batch size | Keep `batch_size=4` or `8` for fast CPU evaluation. |
