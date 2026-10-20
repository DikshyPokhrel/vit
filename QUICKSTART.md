# FailSafeAI: Quickstart Guide & Commands

---

## 1. Environment Setup

From the repository root (`C:\Users\diksh\OneDrive\Desktop\projects\vit`):

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Install fail-safe AI package in editable mode
pip install -e .
```

---

## 2. Verify with Unit Tests

Run automated tests to verify model shapes, loss functions, metric edge cases, and safety gate logic:

```bash
pytest tests/ -v
```

---

## 3. Run the Autonomous Real-Data Benchmark

Execute the complete benchmark on the local BraTS 2020 dataset:

```bash
python scripts/generate_artifacts.py
```

### What this runs:
1. Loads real HDF5 slice data using strict patient-volume stratification.
2. Evaluates the trained U-Net baseline on held-out test volumes.
3. Simulates missing-modality sensor failure ($T1ce = 0.0$).
4. Evaluates the Multi-Signal Clinical Safety Gate.
5. Applies pseudo-T1ce inpainting recovery.
6. Generates publication figures in `results/`:
   - `results/multi_condition_comparison.png`
   - `results/visual_segmentation_case.png`
   - `results/benchmark_experiment_results.json`

---

## 4. Run the 5-Second Synthetic Demo (No Dataset Required)

If demonstrating on a laptop without access to the full dataset:

```bash
python scripts/run_synthetic_demo.py
```
