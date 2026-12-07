# jepa-forge

Open-source research workspace focused on **diagnosing and improving long-horizon planning, rollout stability, and SIGReg latent geometry** in **LeWorldModel (`lucas-maes/le-wm`)** across `TwoRoom`, `Push-T`, `Reacher`, and `OGBench-Cube`.

## Research Workflow (ScientistTwo-Inspired)

Every hypothesis follows a gated, artifact-coupled progression enforced by `AGENTS.md` and `.agents/skills/`:

1. **`baseline-repro`** — Reproduce upstream baselines (`lucas-maes/le-wm` / `quentinll/lewm`), run latent geometry & rollout diagnostics, and lock `eval/`.
2. **`hypothesis-screen`** — Write a falsifiable `hypothesis.md` *before* coding, then run a 15–30 minute subset screen locally to fail fast.
3. **`ablation-evolve`** — Promote passing candidates to compute-matched multi-seed runs (3–5 seeds) and one-factor-at-a-time ablations.
4. **`integrity-audit`** — Run a fresh-context adversarial audit checking `eval/` immutability, code-vs-claim alignment, clean re-execution, and citation verification.
5. **`hf-github-release`** — Export `.safetensors` weights, dataset logs, model cards, and interactive demos.

## Hardware Split

- **Primary (Local):** `NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)` for diagnostics, baseline checks, fast screening, and targeted ablations.
- **Burst (Google Colab L4, 24 GB VRAM):** Multi-seed verification sweeps and >16 GB VRAM runs via git-SHA-pinned CLI commands (`scripts/colab_run.sh`).

## Repository Layout

```text
jepa-forge/
├── AGENTS.md                 # Always-on scientific & anti-hacking rules
├── .agents/skills/           # ScientistTwo-style workflow skills
├── eval/                     # Frozen evaluation schema & contract
├── experiments/              # One folder per hypothesis (hypothesis.md, config, metrics.json)
├── paper/                    # Technical reports & verified references.bib
├── results/                  # Locked baseline registry (baselines.json)
├── scripts/                  # Reproducible CLI & Colab burst runners
├── src/jepa_forge/           # Diagnostics (RankMe, Epps-Pulley, drift, shortcuts) & ledger
└── tests/                    # Offline unit tests
```

## Quickstart

Run unit tests (core diagnostics & ledger require only Python + NumPy + PyYAML):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

With `uv` (when installing full optional environments):

```bash
uv sync --extra dev
uv run pytest
```
