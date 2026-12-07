# Experiment `002_geodesic_latent_cem`: Intrinsic Latent Geodesic CEM Planning on TwoRoom

- **Author / Date:** `jepa-forge` / `2026-12-07`
- **Baseline Anchor:** `lewm_tworoom_seed42` ([results/baselines.json](../../results/baselines.json))
- **Status:** `PROMOTED`

## 1. Target Bottleneck
Diagnosing the 7 failing episodes of the locked `TwoRoom` baseline (`lewm_tworoom_seed42`, `success_rate = 0.86`, 43/50) revealed that **5 of the 7 failures (`env=3, 7, 8, 17, 31`) are long-distance navigation episodes (`init_d = 54–77 px`) where CEM drives the agent in the opposite direction into an outer wall** (whereas `cross-wall` episodes already succeed `10/12` times).

Probing the frozen `quentinll/lewm-tworooms` encoder embeddings ($D = 192$, `N = 4000` frames) against physical agent coordinates exposed **SIGReg Manifold Folding**:
- Ambient squared Euclidean distance $\|z_1 - z_2\|_2^2$ correlates strongly at short range (`phys < 15 px`: `r = +0.711`), but folds and saturates near $2D = 384$ beyond `15 px` (`[15, 30) px`: `r = +0.024`, `[30, 50) px`: `r = +0.118`, `[50, 75) px`: `r = +0.088`, `[110, 200) px`: `r = -0.093`).
- On all 5 opposite-wall failure cases, `||z(wrong_wall) - z(goal)||^2 < ||z(start) - z(goal)||^2` (and even `< ||z(mid) - z(goal)||^2` in 5/5 cases), creating false ambient-space minima.
- Computing shortest-path **geodesic distance** over a purely unsupervised pixel-latent symmetric $k$-NN graph ($k = 10$, $N = 4096$, `connected_components = 1`) unfolds the manifold: global physical-distance correlation jumps from `r = +0.465` to **`r = +0.785`** (`[15, 30) px`: `+0.108 -> +0.524`), and restores strict monotonicity on **5/5** opposite-wall failure cases (`mid << start < wrong_wall`).

## 2. Falsifiable Hypothesis
Replacing ambient terminal MSE $\|\hat{z}_H - z_g\|_2^2$ in `LeWM.criterion` with the **local-anchor geodesic extension** over the unsupervised offline latent $k$-NN graph ($N_{\text{bank}} = 4096$, `bank_seed = 1337`, $k_{\text{graph}} = 10$, $k_q = 5$, zero tunable loss weights):

1. For each goal $z_g$, compute exact single-goal shortest-path distances $D_{\text{geo}}(s_i, z_g)$ over the sparse symmetric $k$-NN graph $\mathcal{G}(\mathcal{S})$ via multi-source Dijkstra seeded from $z_g$'s $k_{\text{graph}} = 10$ nearest anchors in $\mathcal{S}$ (cached per goal).
2. For each CEM candidate terminal latent $\hat{z}_H$, project $\hat{z}_H$ onto its $k_q = 5$ **local** nearest anchors $\mathcal{N}_{k_q}(\hat{z}_H) \subset \mathcal{S}$ with softmax weights $w_j \propto \exp(-\|\hat{z}_H - s_j\|_2 / \sigma)$ ($\sigma = Q_{0.50}$ of offline graph edge lengths):
   $$d_{\text{proj}}(\hat{z}_H, z_g) = \sum_{j \in \mathcal{N}_{k_q}(\hat{z}_H)} w_j \left(D_{\text{geo}}(s_j, z_g) + \|\hat{z}_H - s_j\|_2\right)$$
3. Inside the verified non-folded local goal ball ($\|\hat{z}_H - z_g\|_2 \le r_{\text{local}}$, where $r_{\text{local}} = Q_{0.90}$ of offline graph edge lengths), use exact direct distance $\|\hat{z}_H - z_g\|_2$; outside it, use $d_{\text{proj}}(\hat{z}_H, z_g)$.

Unfolding the SIGReg cost landscape will eliminate opposite-wall false minima and significantly raise `TwoRoom` `success_rate` under identical encoder/predictor weights, matched parameter count (`18,034,478`), matched CEM budget (`300` × `30`), and `<= 20%` wall-clock overhead.

## 3. Mechanism & Minimal Diff
- Add `src/jepa_forge/models/__init__.py` and `src/jepa_forge/models/geodesic_lewm.py` (`GeodesicLeWM` subclassing `stable_worldmodel.wm.lewm.LeWM` with `persistent=False` buffers so `weights.pt` loads unchanged with `strict=True` and `param_count == 18,034,478`).
- Add `scripts/build_geodesic_graph.py` to encode `N_bank = 4096` frames (`bank_seed = 1337`, disjoint from eval/diagnostic `seed = 42`), construct the symmetric $k = 10$ CSR graph, verify `connected_components == 1`, and save `checkpoints/exp002_geodesic_cem/assets/geodesic_graph.pt` + `config.json` + symlinked `weights.pt`.
- Add offline unit tests in `tests/test_geodesic_lewm.py`.
- Confirm `eval/` remains untouched (`git diff eval/` empty).

## 4. Screening Gate (15–30 min Local RTX 5060 Ti)
- **Subset / Budget:** Canonical `TwoRoom`, `seed=42`, `num_eval=50`, `graph_k=10`, `query_k=5`, `N_bank=4096` (`bank_seed=1337`), local RTX 5060 Ti (~2 min).
- **Pass Criterion (`PROMOTE`):** `success_rate >= 0.92` (+6 pp over `0.86`, solving at least 3 of 7 failed baseline episodes) AND `wall_clock_sec <= 135.0s` ($\le 20\%$ overhead over `112.33s`) AND `param_count == 18,034,478`.
- **Kill Criterion (`PRUNE`):** `success_rate <= 0.88` OR wall-clock overhead $> 30\%$ ($> 146.0\text{s}$) OR VRAM overhead $> 25\%$ ($> 2244\text{ MB}$).

## 5. Promotion Gate (Multi-Seed + Ablations)
- **Full Budget:** 3–5 evaluation seeds on `TwoRoom` + regression/transfer evaluation on `Push-T`.
- **Required Ablations:**
  1. `use_geodesic = False` control (exact baseline equivalence).
  2. `graph_k in {6, 10, 15}`.
  3. `query_k in {1, 5, 10}`.
  4. `N_bank in {1024, 2048, 4096}`.
  5. `use_local_ball in {True, False}` and `include_proj_residual in {True, False}`.

## 6. Outcome & Verdict
Recorded via `jepa_forge.ledger.record_run` (`config_hash = 0d17930a05a9`, `git.commit_sha = 23b2fca4937c336cad40bef08f4cf1767554191d`):
- **Metrics Path:** `experiments/002_geodesic_latent_cem/metrics.json`
- **Offline Unsupervised Graph (`bank_seed=1337`, `N=4096`, `graph_k=10`):** `connected_components = 1`, `nnz = 47,134`, `sigma = 5.0818`, `r_local = 7.8399`
- **Observed Result (`TwoRoom`, `seed=42`, `num_eval=50`):**
  - `success_rate`: **`1.00`** (**50/50**; **+14 pp** over `0.86` baseline — all 50 episodes solved in the first 25-step planning horizon, eliminating the second replanning round)
  - `planning_shortcut`: `max_nn_dist = 7.253` (vs. `7.686`), `terminal_nn_dist = 5.991` (vs. `6.773`), `shortcut_ratio = 1.189` (vs. `1.085`), `per_step_nn_dist = [4.911, 5.850, 5.924, 5.360, 5.117, 5.991]`
  - `rollout_drift`: `mean_mse = 0.0954`, `terminal_mse = 0.1447`, `drift_ratio = 2.378` (identical to baseline)
  - `latent_diagnostics`: `effective_rank = 113.84`, `blind_spot_gap = 0.3933` (identical to baseline)
  - `compute`: `wall_clock_sec = 101.92` (**-9.3%** faster than `112.33s` baseline), `peak_vram_mb = 1799.28` (+0.2% vs. `1795.30 MB`), `param_count = 18,034,478`
- **Verdict:** **`PROMOTE`** — Passes every Screening Gate criterion (`1.00 >= 0.92`, `101.92s <= 135.0s`, exact `param_count = 18,034,478`). Proceed to Stage 3 (`ablation-evolve`) for multi-seed verification (3–5 seeds), one-factor-at-a-time ablations, and cross-environment transfer/regression evaluation on `Push-T` / `Reacher`.
