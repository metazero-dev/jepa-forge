---
license: mit
task_categories:
  - robotics
  - reinforcement-learning
tags:
  - world-models
  - jepa
  - lewm
  - quasimetric
  - planning
pretty_name: Max-CQ-LeWM Multi-Seed Evaluation Ledger
---

# Max-CQ-LeWM Evaluation Dataset (`jepa-forge`)

**Author:** [`metazero-dev`](https://github.com/metazero-dev/jepa-forge) (Hugging Face: [`metazero`](https://huggingface.co/metazero))  
**Related:** [Model (`metazero/max-cq-lewm`)](https://huggingface.co/metazero/max-cq-lewm) · [Interactive Space (`metazero/max-cq-lewm-demo`)](https://huggingface.co/spaces/metazero/max-cq-lewm-demo) · [GitHub (`metazero-dev/jepa-forge`)](https://github.com/metazero-dev/jepa-forge)

Consolidated clean-git evaluation ledger containing all **86** validated benchmark runs (`dirty: false`) across `TwoRoom`, `Push-T`, and `OGBench-Cube`:
- `71` clean-git Phase 3 multi-seed & OFAT ablation runs (`seeds = 42, 43, 44`),
- `13` non-floor locked `seed=42` baseline runs (`results/baselines.json`),
- `2` `Push-T OOD` baseline runs (`seed=42`, documenting the `0.00` visual-encoder shift floor).

## Files

- `eval_runs.parquet` & `eval_runs.jsonl` — flat schema-validated table (86 rows × 24 columns) across every run.
- `summary.json` — aggregated 3-seed `mean ± std` main benchmark & OFAT ablation statistics (`84` non-floor runs).
- `scaling_benchmark.json` — `O(1)` vs `O(M)` per-call criterion latency & memory benchmark (`M = 1,024 .. 65,536`).
- `perturbation_audit.json` — 3-seed off-manifold Gaussian perturbation & directional asymmetry audit (`100` pairs × `1,000` samples).
