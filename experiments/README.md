# Experiments Directory

Each experiment gets its own directory `experiments/<exp_id>/` (e.g., `experiments/001_worst_slice_sigreg/`).

## Required Contents

1. `hypothesis.md` — Written **before** running any experiment code, copied from `experiments/_template/hypothesis.md`.
2. `config.yaml` (or `.json`) — Exact hyperparameters and seed specification.
3. `metrics.json` — Recorded via `jepa_forge.ledger.record_run`.

Failed or pruned hypotheses stay documented in `experiments/` so negative results are never silently lost or re-tested blindly.
