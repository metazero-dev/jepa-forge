# Exp 005 & 005b: Multi-Step Autoregressive Rollout Consistency + Worst-Slice Manifold Regularization (`RC-LeWM`)

**Status:** `PRUNED` (Both `Exp 005 v1` and `Exp 005b v2` failed pre-registered planning gates; documented negative result)  
**Date:** 2026-12-07  
**Track:** Track B (Solving Exposure Bias, Minor-Axis SIGReg Blind Spots, and Compositional Planning)

## 0. Exp 005 v1 & Exp 005b v2 Negative Results (`PRUNED`)
- **`Exp 005 v1`** (`--max-episodes 4000`, `8000` steps, `lr=1e-4`, no 1-step anchor): `Push-T h25 = 0.72` (vs `0.94`), `Push-T h50 = 0.26` (vs `0.54`), `drift_ratio = 8.351`, `terminal_mse = 0.08152`.
- **`Exp 005b v2`** (full 18,685 episodes, `3000` steps, `lr=3e-5`, `--anchor-weight 0.5`): Cut full-dataset open-loop rollout MSE across every step (`0.00608 -> 0.00496` at step 1, `0.05086 -> 0.03526` at step 5 [-30.7%], `mean_mse: 0.02680 -> 0.01899`, `drift_ratio: 8.361 -> 7.106`), **yet planning still degraded** (`Push-T h25 = 0.88`, `Push-T h50 = 0.40`) while `terminal_nn_dist` increased (`9.256 -> 9.616`) and `drift_ratio = 7.106 >= 6.0`.
- **Insight:** Deterministic autoregressive predictor fine-tuning against frozen SIGReg representations reduces mean L2 drift via conditional-expectation smoothing, which attenuates sharp action sensitivity needed by CEM optimization. Downstream planning fixes belong cleanly in the **cost geometry (`Max-CQ / Q-LeWM`)**, keeping `LeWM` encoder + predictor frozen and untouched!

## 1. Empirical Motivation from Locked Phase 1 Baselines (`results/baselines.json`)
All three locked environments in `results/baselines.json` exhibit severe open-loop autoregressive exposure bias and minor-axis SIGReg manifold blind spots under the upstream `LeWM` predictor (`1-step` teacher-forced training only):
1. **`TwoRoom`:** `drift_ratio = 2.378` (`0.0609 -> 0.1447`), `blind_spot_gap = 0.3933` (`minor_max = 0.4091` vs `random_mean = 0.0158`).
2. **`Push-T`:** **`drift_ratio = 8.361`** (`0.00608 -> 0.05086`), `blind_spot_gap = 0.4044` (`minor_max = 0.4080` vs `random_mean = 0.00369`). `LeWM-L2` drops `0.94 (h25) -> 0.54 (h50)`, `NGC` drops `0.98 (h25) -> 0.68 (h50)`, and `CQ-LeWM` achieves `0.80 (h25) -> 0.60 (h50)`.
3. **`OGBench-Cube`:** **`drift_ratio = 8.590`** (`0.00389 -> 0.03346`), `blind_spot_gap = 0.4053` (`minor_max = 0.4085` vs `random_mean = 0.00319`). `LeWM-L2` drops `0.68 (h25) -> 0.50 (h50)`, while `NGC` gets `0.76 (h25) -> 0.64 (h50)`.

## 2. Hypothesis
Fine-tuning **only** the `LeWM` dynamics predictor (`predictor`, `pred_proj`, `action_encoder`) while keeping the SIGReg `encoder` and `projector` frozen under:
1. **Horizon-weighted multi-step autoregressive rollout consistency (`L_roll`, `h = 1..5`)** with noisy initial history (`σ = 0.05` on `50%` of batches) to eliminate open-loop exposure bias, AND
2. **Worst-Slice / Minor-Axis Manifold Regularization (`L_ws`)** aligning predicted latents onto the empirical bottom-8 covariance eigenvectors `V_minor` (the exact `blind_spot_gap` directions) + covariance matching,

both:
- **Directly stabilizes `LeWM` rollouts (`RC-LeWM`, zero extra parameters!)** — cutting `Push-T` `drift_ratio` from `8.361` to `< 4.0` and `terminal_mse` by `>= 30%`, improving `Push-T h50`, `OGBench-Cube h50`, and `TwoRoom OOD` over upstream `LeWM-L2`; AND
- **Composes multiplicatively with smooth local-ball `CQ-LeWM` (`RC-CQ-LeWM`)**, combining accurate local Euclidean precision inside `local_ball_radius`, stabilized 5-step CEM rollouts, and zero-graph conservative quasimetric navigation to **beat BOTH `LeWM-L2` AND undirected `NGC`** across `TwoRoom`, `Push-T`, and `OGBench-Cube`.

## 3. Method Specification (Zero State/Proprio/Reward Leakage)
- Reads ONLY offline pixel latents (via frozen `encoder`) + normalized `action` blocks (`episode_idx`/`ep_idx` + `step_idx` at stride `action_block=5`). Zero access to `state`, `proprio`, `qpos`, `qvel`, or `reward`.
- Fine-tunes `predictor`, `pred_proj`, `action_encoder` (`AdamW`, `lr=1e-4`, cosine schedule, `8,000` steps, `batch_size=512`, `H_hist=3`, `H_roll=5`):
  - `L_roll = sum_{h=1}^5 (h / 15.0) * (mse(z_hat_h, z_true_h) + 0.1 * (1 - cos(z_hat_h, z_true_h)))`
  - `L_ws = mean_{h=1}^5 (mse(z_hat_h @ V_minor, z_true_h @ V_minor) + 0.1 * ||Cov(z_hat_h) - Cov(z_true_h)||_F / D)`
  - `L_total = L_roll + 0.5 * L_ws`
- Composed **`RC-CQ-LeWM`**: trains `CQ-LeWM` (`--mode residual_cq`) on top of `RC-LeWM` with smooth local-ball gating (`local_ball_radius = 1.5 * median_1step_l2`).

## 4. Pre-Registered Pass / Kill Gates
- **Drift Reduction Gate (`RC-LeWM`):** `Push-T` `drift_ratio < 4.0` (from `8.361`) and `terminal_mse` reduced by `>= 30%`, with exact matched `param_count == 18,034,478` (`Push-T` / `TwoRoom`) and `18,034,628` (`OGBench-Cube`).
- **Planning PASS Gate (`RC-LeWM` / `RC-CQ-LeWM`):**
  - Beat BOTH `LeWM-L2` (`0.54`) AND `NGC` (`0.68`) on `Push-T h50` (`>= 0.72`), AND
  - Beat BOTH `LeWM-L2` (`0.50`) AND `NGC` (`0.64`) on `OGBench-Cube h50` (`>= 0.66`), AND
  - Match or beat on `TwoRoom h25 >= 0.98`, `TwoRoom h50 >= 0.98`, `TwoRoom OOD >= 0.58`, `Push-T h25 >= 0.96`, `OGBench-Cube h25 >= 0.76`.
- **KILL / Re-plan Gate:** If `Push-T` `drift_ratio >= 5.0` after fine-tuning or diverges, halt and re-plan.
