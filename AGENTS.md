# jepa-forge Research Rules (`AGENTS.md`)

## Mission & Focus
This workspace conducts open-source research on **Joint-Embedding Predictive Architectures (JEPAs)** under **Track B**: diagnosing and improving **long-horizon planning**, **rollout stability**, and **SIGReg latent geometry** in **LeWorldModel (`lucas-maes/le-wm`)** (datasets and reference checkpoints: `quentinll/lewm`) across `TwoRoom`, `Push-T`, `Reacher`, and `OGBench-Cube`.

## Hardware & Compute Policy
- **Primary (Local):** `NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)` for baseline reproduction, latent geometry diagnostics, 15–30 minute hypothesis subset screening, and targeted ablations.
- **Burst (Google Colab L4, 24 GB VRAM):** Strictly for final multi-seed verification runs (3–5 seeds for mean ± std error bars) or runs exceeding 16 GB VRAM (e.g., larger-batch `OGBench-Cube`).
- **No Notebook-Only Experiments:** Every Colab run must execute a reproducible, git-SHA-pinned CLI command via `scripts/colab_run.sh` and emit `metrics.json` through `jepa_forge.ledger`.

## ScientistTwo Scientific Invariants (Anti-Reward-Hacking)
1. **Frozen Evaluation Harness (`eval/`):** Once baselines are locked, `eval/` is immutable inside experiment branches. Never alter evaluation splits, metric formulas, planner budgets, or environment seeds to boost scores. Changes to `eval/` require a major schema version bump and re-running all baselines.
2. **Hypothesis Before Code:** Every experiment must reside in `experiments/<exp_id>/` with `hypothesis.md` written *before* running training/eval, an explicit saved config, and `metrics.json` recorded via `jepa_forge.ledger`.
3. **No Unverified Claims:** Never cite numbers in READMEs, summaries, model cards, or `paper/` drafts unless directly produced by a reproducible command on a clean git commit and backed by saved `metrics.json` (and `results/baselines.json` for baselines).
4. **Compute-Matched Baselines:** Always compare variants under matched parameter counts, training budgets (steps/GPU-hours), planner compute, and seeds. Promoted results must report **mean ± std** across at least 3 seeds.
5. **Citation Grounding:** Never fabricate citations or rely on memory for arXiv IDs, authors, or claims. Verify every reference using the Scientific Literature skills (`literature-search-arxiv`, `literature-search-openalex`, `citation-checker`) before adding it to `paper/references.bib`.
6. **Staged Promotion Gates:** Follow the workspace skill pipeline in order:
   `baseline-repro` -> `hypothesis-screen` (15–30 min subset screen) -> `ablation-evolve` (multi-seed + one-factor-at-a-time ablations) -> `integrity-audit` (fresh-context adversarial review + clean re-execution) -> `hf-github-release`.

## Workspace Structure
- `src/jepa_forge/` — Core diagnostics, experiment ledger, and model/planner extensions.
- `eval/` — Frozen evaluation contract (`schema.json`, `README.md`) and benchmark runners.
- `experiments/` — One directory per hypothesis (`hypothesis.md`, config, `metrics.json`).
- `results/` — Locked canonical baseline registry (`baselines.json`).
- `paper/` — Technical reports, figures, and verified `references.bib`.
- `scripts/` — Reproducible CLI wrappers including `colab_run.sh`.
- `.agents/skills/` — Progressive-disclosure workflow runbooks (`SKILL.md`).
