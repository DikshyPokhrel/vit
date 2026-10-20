# FailSafeAI: Automated Test Execution Report

**Date of Execution:** 2026-10-20  
**Test Framework:** `pytest 9.1.1` on Python 3.13.14 (win32)  
**Execution Command:** `python -m pytest tests/ -v`  
**Overall Result:** **16 PASSED, 0 FAILED, 0 SKIPPED (100% Success)**  

---

## 1. Test Suite Results Breakdown

| Module | Test Name | Status | Verified Behavior |
|---|---|:---:|---|
| `tests/test_demo.py` | `test_segmentation_checkpoint_loads` | **PASSED** | Verifies `baseline_unet_checkpoint.pt` exists and produces `(1, 4, 128, 128)` output. |
| `tests/test_demo.py` | `test_inpainter_checkpoint_loads` | **PASSED** | Verifies `tiny_inpainter_checkpoint.pt` exists and synthesizes single-channel T1ce in $[0, 1]$. |
| `tests/test_demo.py` | `test_synthetic_demo_cli_execution` | **PASSED** | Subprocess CLI test of `python scripts/demo.py --mode synthetic` with exit code 0. |
| `tests/test_demo.py` | `test_real_demo_cli_execution` | **PASSED** | Subprocess CLI test of `python scripts/demo.py --mode real` with exit code 0. |
| `tests/test_losses_metrics.py` | `test_dice_identical_masks` | **PASSED** | Verifies identical masks yield $Dice = 1.0000$. |
| `tests/test_losses_metrics.py` | `test_dice_disjoint_masks` | **PASSED** | Verifies non-overlapping masks yield $Dice \approx 0.0$. |
| `tests/test_losses_metrics.py` | `test_hd95_identical_masks` | **PASSED** | Verifies identical boundaries yield $HD_{95} = 0.00\text{ px}$. |
| `tests/test_losses_metrics.py` | `test_hd95_empty_mask_handling` | **PASSED** | Edge cases: one empty mask penalizes $50.0\text{ px}$; both empty yields $0.0\text{ px}$. |
| `tests/test_losses_metrics.py` | `test_per_region_metrics` | **PASSED** | Validates composite extraction of Whole Tumor (WT), Tumor Core (TC), and Enhancing (ET). |
| `tests/test_losses_metrics.py` | `test_combined_loss_backward` | **PASSED** | Verifies gradient backpropagation flow through CrossEntropy + Dice loss. |
| `tests/test_models.py` | `test_standard_unet_shapes` | **PASSED** | Validates U-Net $(B, 4, 128, 128)$ output and softmax sum-to-1 constraint. |
| `tests/test_models.py` | `test_evidential_unet_shapes` | **PASSED** | Validates Evidential U-Net outputs strictly positive Dirichlet evidence ($e_k > 0$). |
| `tests/test_models.py` | `test_tiny_inpainter_shapes` | **PASSED** | Validates Inpainter U-Net $(B, 1, 128, 128)$ output in $[0, 1]$ via Sigmoid. |
| `tests/test_safety_pipeline.py` | `test_predictive_entropy_bounds` | **PASSED** | Asserts $H=0$ on one-hot confidence and $H=1.0$ on uniform uncertainty. |
| `tests/test_safety_pipeline.py` | `test_multi_signal_safety_gate_sensor_drop` | **PASSED** | Asserts 100% rejection on missing/zeroed sensor channel ($\sigma < 0.02$). |
| `tests/test_safety_pipeline.py` | `test_multi_signal_safety_gate_high_uncertainty` | **PASSED** | Asserts rejection on active scans when foreground entropy exceeds threshold ($H > 0.50$). |

---

## 2. CLI Execution Instructions

To reproduce these tests at any time from the project root:
```powershell
python -m pytest tests/ -v
```
