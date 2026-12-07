---
name: baseline-repro
description: >-
  Reproduce a reference JEPA or LeWorldModel baseline (`lucas-maes/le-wm`) on
  TwoRoom, Push-T, Reacher, or OGBench-Cube, run latent diagnostics, lock the
  frozen evaluation harness, and record canonical baseline metrics. Use when
  setting up or verifying a baseline before running new research hypotheses.
---

# Baseline Reproduction

Reproduce reference baselines cleanly before testing novel hypotheses so every downstream gain is measured against an authentic, compute-matched anchor.

## Procedure

1. **Ground the Reference:** Verify the upstream repository (`lucas-maes/le-wm`), Hugging Face dataset/checkpoint (`quentinll/lewm`), and target paper metrics using `literature-search-arxiv` if needed.
2. **Verify Environment & Determinism:** Confirm Python, CUDA visibility (`nvidia-smi`), package versions, and fixed random seeds before training or evaluation.
3. **Run Baseline Training / Checkpoint Eval:**
   - Execute the baseline command on a clean git commit (`git status --short` must be empty for canonical baselines).
   - Record wall-clock time, peak VRAM, parameter count, and hardware name (e.g., `RTX 5060 Ti 16GB`).
4. **Run Diagnostics (`jepa_forge.diagnostics`):**
   - Compute `isotropy_metrics` (`effective_rank`, `rank_ratio`, `off_diag_cov_norm`), `sliced_gaussianity` (checking `blind_spot_gap` across principal/minor axes), `rollout_drift_metrics`, and `planning_shortcut_metrics`.
5. **Lock `eval/` & Record Metrics:**
   - Record the run using `jepa_forge.ledger.record_run(..., require_clean_git=True)`.
   - Append the verified baseline entry to [results/baselines.json](../../../results/baselines.json) and confirm schema compliance against [eval/schema.json](../../../eval/schema.json).

## Validation Gate

- `load_and_validate_run` passes on the saved `metrics.json`.
- `results/baselines.json` parses cleanly and reproduces upstream trends within expected seed variance.
- `eval/` is frozen; no experiment branch may modify `eval/` from this point forward.
