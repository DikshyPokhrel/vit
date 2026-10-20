# FailSafeAI: Repository Repair & Verification Plan

**Branch:** `repair-and-verify`  
**Date:** 2026-10-20  
**Role:** Senior ML Engineer & Research Auditor  

---

## 1. Problem Classification & Error Inventory

| Area | Issue Identified | Severity | Root Cause | Proposed Fix | Verification Method |
|---|---|---|---|---|---|
| **Recovery Module** | `run_pipeline_step` fell back to `flair ** 1.5` if inpainter checkpoint was absent | Medium | Inpainter was trained in a script run but its weights were not permanently serialized to `results/tiny_inpainter_checkpoint.pt`. | Train and serialize dedicated `tiny_inpainter_checkpoint.pt` (MSE < 0.08); load weights in `run_pipeline_step`. | Load checkpoint in PyTorch, verify forward pass and metric re-segmentation. |
| **Demo Modes** | `scripts/demo.py` auto-switched between real and synthetic without explicit CLI flags | Low | Single auto-detection path rather than explicit `--mode synthetic` vs `--mode real`. | Add explicit `--mode synthetic` (deterministic, fast, zero-dataset) and `--mode real` (loads test volumes). | Run both commands and verify exact outputs. |
| **Safety Gate Documentation** | Previous notebook claimed Dirichlet vacuity for softmax models | High | Mathematical misconception in inherited notebook. | Standardize strictly on Multi-Signal Gate: Stage 1 Sensor drop detection ($\sigma < 0.02$) + Stage 2 Foreground Predictive Entropy ($H > 0.95$). | Run test suite asserting 100% detection of missing channels and proper clean acceptance. |
| **Test Coverage** | 12 tests passing, but missing explicit synthetic demo execution test and checkpoint load/save test | Medium | Gap in end-to-end integration test suite. | Add `tests/test_demo.py` testing both `--mode synthetic` and `--mode real`. | `pytest tests/ -v` must execute and pass all 13+ tests. |
| **Documentation Discrepancies** | Need standardized `DATASET_AUDIT.md`, `TEST_REPORT.md`, `REPAIR_LOG.md` | Low | Missing comprehensive auditing deliverables. | Create detailed reports documenting verified numbers only. | Trace all metrics directly to JSON and execution logs. |

---

## 2. Action Items & Execution Order

1. **[Active]** Train and permanently serialize `results/tiny_inpainter_checkpoint.pt` on real BraTS slices.
2. Upgrade `src/pipeline/safety_gate.py` to seamlessly load `results/tiny_inpainter_checkpoint.pt`.
3. Enhance `scripts/demo.py` with explicit `--mode synthetic` and `--mode real` flags.
4. Add comprehensive integration test `tests/test_demo.py` ensuring both demo modes and checkpoints are continually tested.
5. Generate `DATASET_AUDIT.md`, `TEST_REPORT.md`, `REPAIR_LOG.md`.
6. Run the entire test suite and both demo modes from project root.
7. Verify all results and commit to `repair-and-verify`.
