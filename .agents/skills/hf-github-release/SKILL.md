---
name: hf-github-release
description: >-
  Package audited JEPA checkpoints, evaluation datasets, model cards, and
  interactive demos for GitHub and Hugging Face release. Use only after
  `integrity-audit` passes cleanly.
---

# GitHub & Hugging Face Release Packaging

Ship reproducible, community-ready artifacts—not just PDFs—once all results have passed `integrity-audit`.

## Procedure

1. **Verify Audit Clearance:** Confirm `integrity-audit` completed cleanly on the target commit SHA and all `metrics.json` files are up to date.
2. **Export Safe Weights & Artifacts:**
   - Convert model weights to `.safetensors` (avoid raw pickle `.pt` for public weights where practical).
   - Collect verified `metrics.json` and diagnostic summaries into an exportable JSONL/Parquet table for Hugging Face Datasets.
3. **Generate Data-Driven Documentation:**
   - Populate the Hugging Face `README.md` model card and GitHub `README.md` tables directly from verified `metrics.json` and `results/baselines.json` (include compute budget, seeds, mean ± std, and known limitations/negative results).
   - Provide a single-command reproduction snippet (`uv sync && ...`) pinned to the release tag.
4. **Build Lightweight Interactive Demo (Optional HF Space):**
   - Package a minimal Gradio Space visualizing latent rollout trajectories, `TwoRoom` / `Push-T` CEM plans, and `sliced_gaussianity` / `planning_shortcut_metrics` diagnostics.
5. **Fresh-Clone Smoke Test & Publish:**
   - Test installation and the reproduction eval command in a fresh temp clone/venv before pushing tags via `gh` and uploading artifacts via `hf`.

## Validation Gate

- Fresh-clone smoke test succeeds end-to-end.
- Every metric shown in model cards and READMEs matches a committed `metrics.json` / `results/baselines.json`.
- Release tag matches the audited git commit SHA.
