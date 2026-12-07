---
name: hypothesis-screen
description: >-
  Formulate a falsifiable JEPA or LeWorldModel hypothesis from baseline
  diagnostics and execute a fast 15-30 minute subset screen on the local
  GPU to prune weak ideas early. Use when proposing and testing a new research
  idea after baselines are locked.
---

# Hypothesis Formulation & Subset Screening

Mirror ScientistTwo's subset-screening gate: diagnose a concrete bottleneck, commit to a falsifiable pass/fail criterion in writing *before* coding, and fail fast locally on the RTX 5060 Ti.

## Procedure

1. **Diagnose a Concrete Bottleneck:** Inspect baseline `metrics.json` and `jepa_forge.diagnostics` outputs (e.g., `blind_spot_gap` on unsampled axes, `drift_ratio` growth, or high `shortcut_ratio` in `TwoRoom` CEM planning).
2. **Write `hypothesis.md` First:**
   - Create `experiments/<exp_id>/hypothesis.md` from [experiments/_template/hypothesis.md](../../../experiments/_template/hypothesis.md).
   - Define the exact **Screening Gate** (15–30 min subset metric threshold) and **Promotion Gate** before editing model or planner code.
3. **Implement Minimal Isolated Change:**
   - Keep `eval/` untouched.
   - Save the exact experiment configuration alongside `experiments/<exp_id>/`.
   - Keep parameter count and training FLOPs matched to the baseline.
4. **Run Local Subset Screen (15–30 min):**
   - Execute the single-seed subset run on the local RTX 5060 Ti.
   - Log results via `jepa_forge.ledger.record_run`.
5. **Apply Screening Gate:**
   - **Pass:** Document observed deltas and promote to `ablation-evolve`.
   - **Fail:** Record the negative result and verdict in `experiments/<exp_id>/hypothesis.md`, revert experimental code if dead-end, and do not promote.

## Validation Gate

- `hypothesis.md` exists and predates `metrics.json`.
- `git diff eval/` is empty.
- Screening verdict (`PROMOTE` or `PRUNE`) is explicitly recorded with wall-clock time and VRAM.
