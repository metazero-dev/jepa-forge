# Experiment `001_manifold_anchored_cem`: Manifold-Anchored CEM Planning on TwoRoom

- **Author / Date:** `jepa-forge` / `2026-12-07`
- **Baseline Anchor:** `lewm_tworoom_seed42` ([results/baselines.json](../../results/baselines.json))
- **Status:** `PRUNED`

## 1. Target Bottleneck
In the locked `TwoRoom` baseline (`lewm_tworoom_seed42`), `LeWM` achieves `success_rate = 0.86` (43/50) under CEM planning (`300` samples × `30` steps, `horizon = 5`, `action_block = 5`). Diagnostic evaluation reveals:
- **Off-manifold rollout drift:** Open-loop rollout error grows over the 5-step horizon (`drift_ratio = 2.378`, `per_step_mse`: `0.0609 -> 0.1447`), and CEM-planned latent trajectories drift steadily away from the dataset support manifold (`per_step_nn_dist`: `4.906 -> 5.754 -> 6.773`, `max_nn_dist = 7.686`, `terminal_nn_dist = 6.773`, `shortcut_ratio = 1.085`).
- **Latent anisotropy & blind spots:** `blind_spot_gap = 0.3933` (`minor_max = 0.4091` vs. `random_mean = 0.0158`) and `off_diag_cov_norm = 15.88` (`effective_rank = 113.84 / 192`).

Because unconstrained CEM minimizes only terminal latent MSE $\|\hat{z}_H - z_g\|_2^2$, candidate action sequences that exploit predictor extrapolation errors or cut across the non-convex dividing wall between rooms are never penalized for leaving the empirical data manifold. Note that a global Gaussian density penalty is ill-suited to `TwoRoom` because the global mean lies near the dividing wall; a local non-parametric $k$-NN support distance is required instead.

## 2. Falsifiable Hypothesis
Augmenting `LeWM.criterion` with a margin-hinged local $k$-NN squared-distance penalty computed against an offline support bank $\mathcal{S}$ ($N_{\text{bank}} = 4096$ frames sampled with independent `bank_seed = 1337`, $k = 5$, margin $\tau = Q_{0.75}$ of offline leave-one-out $k$-NN squared distances, $\beta = 1.0$):

$$J_{\text{MAC}}(a_{1:H}) = \|\hat{z}_H - z_g\|_2^2 + \beta \cdot \frac{1}{H} \sum_{t=1}^{H} \max\!\left(0,\, d_k(\hat{z}_t, \mathcal{S}) - \tau\right)$$

where $d_k(\hat{z}_t, \mathcal{S})$ is the mean squared L2 distance from $\hat{z}_t$ to its $k$ nearest neighbors in $\mathcal{S}$, will steer CEM away from off-manifold/wall-cutting latent shortcuts and increase `TwoRoom` planning `success_rate` under identical encoder/predictor weights, matched parameter count (`18,034,478`), and matched CEM sampling budget (`300` × `30`).

## 3. Mechanism & Minimal Diff
- Add `src/jepa_forge/models/__init__.py` and `src/jepa_forge/models/manifold_lewm.py` (`ManifoldAnchoredLeWM` subclassing `stable_worldmodel.wm.lewm.LeWM` with `persistent=False` support-bank buffers so `weights.pt` loads unchanged with `strict=True` and identical `param_count = 18,034,478`).
- Add `scripts/build_support_bank.py` to build the offline `support_bank.pt` (`bank_seed=1337`, disjoint from eval/diagnostic `seed=42`) and instantiate-ready `checkpoints/exp001_manifold_cem/config.json` + symlinked `weights.pt`.
- Add offline unit tests in `tests/test_manifold_lewm.py`.
- Confirm `eval/` remains completely untouched (`git diff eval/` empty).

## 4. Screening Gate (15–30 min Local RTX 5060 Ti)
- **Subset / Budget:** Canonical `TwoRoom`, `seed=42`, `num_eval=50`, `beta=1.0`, `k=5`, `margin_quantile=q75`, `N_bank=4096` (`bank_seed=1337`), local RTX 5060 Ti (~2 min).
- **Pass Criterion (`PROMOTE`):** `success_rate >= 0.90` (+4 pp over `0.86`) AND `max_nn_dist < 7.686` or `terminal_nn_dist < 6.773` AND `wall_clock_sec <= 129.2` ($\le 15\%$ overhead over `112.33s`).
- **Kill Criterion (`PRUNE`):** `success_rate <= 0.86` OR wall-clock overhead $> 25\%$ ($> 140.4\text{s}$) OR peak VRAM overhead $> 25\%$ ($> 2244\text{ MB}$).

## 5. Promotion Gate (Multi-Seed + Ablations)
- **Full Budget:** 3–5 evaluation seeds on `TwoRoom` + regression evaluation on `Push-T`.
- **Required Ablations:**
  1. `beta = 0.0` control (verifies exact equivalence to baseline `LeWM`).
  2. `use_margin = False` (no hinge $\tau = 0$).
  3. Penalty weight sweep $\beta \in \{0.25, 0.5, 1.0, 2.0\}$.
  4. Support bank size $N_{\text{bank}} \in \{1024, 4096\}$.
  5. Intermediate-steps-only penalty ($t = 1 \dots H-1$) vs. all-steps penalty ($t = 1 \dots H$).

## 6. Outcome & Verdict
Recorded via `jepa_forge.ledger.record_run` (`config_hash = 2b93ad9d66e0`, `git.commit_sha = c804b47019def6262d903278df809ce99d4d0a02`):
- **Metrics Path:** `experiments/001_manifold_anchored_cem/metrics.json`
- **Offline Bank Quantiles (`bank_seed=1337`, `N=4096`, `k=5`):** `q50 = 12.903`, `q75 = 19.716`, `q90 = 27.219`
- **Observed Result (`TwoRoom`, `seed=42`, `num_eval=50`):**
  - `success_rate`: **`0.86`** (43/50; unchanged vs. `0.86` baseline)
  - `planning_shortcut`: `max_nn_dist = 7.709` (vs. `7.686`), `terminal_nn_dist = 6.770` (vs. `6.773`), `shortcut_ratio = 1.049` (vs. `1.085`), `per_step_nn_dist = [4.823, 5.709, 5.181, 5.218, 5.451, 6.770]` (intermediate steps 2–4 pulled closer to support vs. `[4.906, 5.703, 5.754, 5.704, 5.531, 6.773]`)
  - `rollout_drift`: `mean_mse = 0.0954`, `terminal_mse = 0.1447`, `drift_ratio = 2.378` (identical to baseline)
  - `latent_diagnostics`: `effective_rank = 113.84`, `blind_spot_gap = 0.3933` (identical to baseline)
  - `compute`: `wall_clock_sec = 111.04` (vs. `112.33s`), `peak_vram_mb = 1798.47` (vs. `1795.30 MB`), `param_count = 18,034,478`
- **Verdict:** **`PRUNE`** — Although the hinged $k$-NN penalty modestly pulled intermediate planned states closer to the support manifold (`shortcut_ratio` `1.085 -> 1.049`, step-2 NN distance `5.754 -> 5.181`) with zero latency/VRAM overhead, it hit the kill criterion (`success_rate == 0.86 <= 0.86`). This indicates the remaining 7/50 TwoRoom failures are not resolved by a mild (`beta=1.0`, `q75` hinge) planner-side manifold penalty on top of frozen representations, pointing instead toward representation/rollout bottlenecks (`blind_spot_gap = 0.3933`, `off_diag_cov_norm = 15.88`, `drift_ratio = 2.378`, or open-loop `receding_horizon = 5` planning error).
