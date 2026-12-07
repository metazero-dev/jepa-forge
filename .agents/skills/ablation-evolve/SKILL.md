---
name: ablation-evolve
description: >-
  Promote a screened hypothesis to full compute-matched multi-seed evaluation
  and run systematic one-factor-at-a-time ablations to isolate causal gains.
  Use after a hypothesis passes the `hypothesis-screen` gate.
---

# Multi-Seed Evaluation & Ablation Evolution

Verify that a promising screening signal holds across seeds, full datasets, and systematic ablations—matching ScientistTwo's evolver and ablation stage.

## Procedure

1. **Commit & Tag Code State:** Ensure all experimental changes are cleanly committed (`git status --short` empty) before multi-seed runs.
2. **Run Compute-Matched Multi-Seed Evaluation (3–5 seeds):**
   - Run full training/evaluation on the same parameter budget, training steps, and planner budget as the locked baseline in [results/baselines.json](../../../results/baselines.json).
   - For heavy multi-seed or 3D (`OGBench-Cube`) sweeps, burst to Colab L4 via [scripts/colab_run.sh](../../../scripts/colab_run.sh) pinned to the exact git commit SHA.
   - Log each seed with `jepa_forge.ledger.record_run(..., require_clean_git=True)`.
3. **Run One-Factor-At-A-Time Ablations:**
   - Strip or toggle each proposed component individually (e.g., regularizer term vs. planner penalty vs. hyperparameter) under identical seeds to confirm which mechanism causes the improvement and prune redundant complexity.
4. **Aggregate & Compare:**
   - Compute **mean ± std** across seeds for success rate, `rollout_drift_metrics`, `sliced_gaussianity`, `planning_shortcut_metrics`, wall-clock time, and peak VRAM.
   - Check for regressions across *all* tracked environments (`TwoRoom`, `Push-T`, `Reacher`, `OGBench-Cube`), not just the target environment.

## Validation Gate

- At least 3 seeds recorded on a clean git commit for both the candidate and ablations.
- Candidate beats baseline mean ± std without hidden regressions or increased compute budget (unless explicitly accounted for).
- Every ablation has its own `metrics.json` validated by `load_and_validate_run`.
