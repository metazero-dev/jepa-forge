# jepa-forge — `Max-CQ-LeWM`

**Author:** [`metazero-dev`](https://github.com/metazero-dev) (Hugging Face: [`metazero`](https://huggingface.co/metazero))  
**Links:** [GitHub Repository](https://github.com/metazero-dev/jepa-forge) · [HF Model Weights](https://huggingface.co/metazero/max-cq-lewm) · [HF Evaluation Dataset](https://huggingface.co/datasets/metazero/max-cq-lewm-eval) · [Interactive Gradio Space](https://huggingface.co/spaces/metazero/max-cq-lewm-demo) · [Technical Paper](paper/q_lewm.md)

Open-source research repository diagnosing and solving the **Folding–Asymmetry–OOD Trilemma** in pixel-based **LeWorldModel (`lucas-maes/le-wm`)** across `TwoRoom`, `Push-T`, and `OGBench-Cube`.

**`Max-CQ-LeWM`** attaches a lightweight (`+371,842` params, `+2.06%`) spectral-normalized quasimetric planning head ($q_\psi^{\mathrm{SN\text{-}IQE}}$) with graph-free empirical local-ball gating ($r_{\mathrm{knn90}}$) and off-manifold conservative regularization ($\mathcal{L}_{\mathrm{cons}}$) directly over **frozen** `LeWM` representations (zero state, proprioception, or reward access; zero test-time graph).

## Headline 3-Seed Benchmark (`seeds = 42, 43, 44`, `mean ± std`)

| Split | `LeWM-L2` | `NGC` (`arXiv:2610.25013`) | **`Max-CQ-LeWM` (Ours)** | `Max-CQ` Time |
|---|---|---|---|---|
| `TwoRoom h=25` | `0.853 ± 0.009` | **`1.000 ± 0.000`** | **`1.000 ± 0.000`** | `101.8s` |
| `TwoRoom h=50`\* | `0.573 ± 0.068` | `0.993 ± 0.009` | **`1.000 ± 0.000`** | `116.1s` |
| `TwoRoom OOD`\* | `0.307 ± 0.025` | `0.573 ± 0.025` | **`0.600 ± 0.000`** | `137.6s` |
| `Push-T h=25` | **`0.900 ± 0.033`** | **`0.900 ± 0.059`** | `0.887 ± 0.057` | `111.3s` |
| `Push-T h=50`\* | `0.447 ± 0.074` | `0.593 ± 0.074` | **`0.613 ± 0.068`** | `180.1s` |
| `OGBench-Cube h=25` | `0.680 ± 0.082` | **`0.767 ± 0.025`** | `0.760 ± 0.075` | `154.2s` |
| `OGBench-Cube h=50`\* | `0.547 ± 0.111` | `0.647 ± 0.041` | **`0.660 ± 0.082`** | `198.8s` |
| **7-Split Macro Mean** | `0.615` | `0.782` | **`0.789`** (`+17.3 pp` vs L2) | — |
| **4 Hard Splits\* Mean** | `0.468` | `0.702` | **`0.718`** (**wins 4/4**) | — |

- **$O(1)$ Test-Time Scaling (`M = 65,536`):** `Max-CQ-LeWM` runs in constant **`0.654 ms`** (`1.42 MB` state) vs `NGC` `4.22 ms` cached (`6.45×` slower) and `140.26 ms` cold Dijkstra (`214×` slower, `57.33 MB`).
- **Full Technical Report & Figures:** [paper/q_lewm.md](paper/q_lewm.md) and [paper/figs/](paper/figs/).
- **Documented Negative Results Preserved:** Discrete directed graphs (`Exp 003`: shattered into 3,374 SCCs, `0.52`), unconstrained IQE (`Exp 004`: CEM exploitation, `0.28`), `5%`-capped additive CQ (`Exp 004b`: `0.60`), auxiliary `m_head` (`Exp 004d`: `0.62`), and autoregressive predictor smoothing (`Exp 005/005b`: `-30.7%` rollout MSE yet `-14 pp` `Push-T h=50` CEM paradox).

## Quickstart & Reproduction

```bash
# Run offline unit tests (23 tests)
uv run pytest -v

# Reproduce an archived Phase 3 evaluation on a clean git tree
uv run python -m jepa_forge.run --config experiments/006_multiseed_max_cq/configs/max_cq_tworoom_ood_s42.yaml
uv run python -m jepa_forge.run --config experiments/006_multiseed_max_cq/configs/max_cq_pusht_h50_s42.yaml

# Reproduce criterion scaling & perturbation audits
uv run python scripts/bench_criterion_scaling.py
uv run python scripts/audit_perturbation_robustness.py
MPLCONFIGDIR=/tmp/matplotlib uv run python scripts/generate_paper_figures.py
```

## Staged Release (`release/`)

- `release/weights/` — 9 exported `q_head.safetensors` heads (`TwoRoom`, `Push-T`, `OGBench-Cube`, seeds `42, 43, 44`).
- `release/dataset/` — `eval_runs.parquet` / `eval_runs.jsonl` (`86` clean-git runs), `summary.json`, `scaling_benchmark.json`, `perturbation_audit.json`.
- `release/model_card/README.md` — Hugging Face Model Card.
- `release/space/` — Self-contained Gradio Space demo (`app.py`, `requirements.txt`, `assets/`).

## License

Released under the [MIT License](LICENSE).
