# Exp 004b: Residual Conservative Spectral-Normalized IQE (`CQ-LeWM`)

**Status:** `PENDING_SCREEN`  
**Date:** 2026-12-07  
**Track:** Track B (Solving the Folding–Asymmetry–OOD Trilemma + Eliminating CEM Adversarial Quasimetric Exploitation)

## 1. Empirical Diagnosis from Exp 004 v1 (`Q-LeWM`)
In Exp 004 v1 (`experiments/004_q_lewm_iqe/`), zero-graph `Q-LeWM` (`+2.06%` params) achieved **`1.00`** on `TwoRoom h25` (`100.01s`) and **`1.00`** on `TwoRoom h50` (`113.97s`, beating both `NGC` `0.98` and `LeWM-L2` `0.48`), and **`0.54`** on `TwoRoom OOD` (`+20 pp` over `LeWM-L2` `0.34`, vs `NGC` `0.58`).

On `Push-T`, however, even though `Q-LeWM v1` learned a strong on-manifold asymmetric quasimetric (`Spearman(q, dt)=0.9118`, `q(z0->zg)=8.16`, `q(zg->z0)=28.80`, `q(z_over->zg)=15.08`, `q(zg->z_over)=4.89`), CEM planning degraded to **`0.66`** (`h25`) and **`0.28`** (`h50`). Direct perturbation diagnostics (`task-972`) isolated the exact root cause — **CEM Adversarial Quasimetric Exploitation**:
- Adding random Gaussian off-manifold noise (`σ = 0.5`) to `z0` *increased* Euclidean distance to the goal (`L2: 20.28 -> 21.62`) yet **dropped `min q(z0 + δ, zg)` by `-58%` (`8.061 -> 3.384`)**.
- At `σ = 1.0`, `min q = 5.036` (at `L2 = 24.32`) still beat on-manifold `z0` (`8.061`).
- Consequently, CEM's `30 × 300` optimization drove predicted rollouts off-manifold (`terminal_nn_dist` rose from `8.980` in `NGC` to `9.778` in `Q-LeWM v1`), exploiting high-Lipschitz off-manifold directions of the unconstrained MLP head while drowning out `l2_blend=0.05` MSE precision near the goal.

## 2. Hypothesis & Mathematical Formulation (`CQ-LeWM`)
We define the **Residual Conservative Spectral-Normalized Interval Quasimetric (`CQ-LeWM`)** distance:
$$d_{\text{CQ}}(z_a, z_b) = \|z_a - z_b\|_2 + q_\psi^{\text{SN-IQE}}(z_a, z_b)$$
trained purely from offline frozen-encoder pixel trajectories (zero `state`, `proprio`, or `reward` access; zero test-time graph) with four tightly coupled mechanisms:
1. **Residual Euclidean Lower Bound (`residual_l2=True`):** Preserves non-negativity, identity $d_{\text{CQ}}(z,z)=0$, strict triangle inequality (sum of $\ell_2$ metric and IQE quasimetric), and asymmetry, while guaranteeing $d_{\text{CQ}}(z_a, z_b) \ge \|z_a - z_b\|_2$ everywhere — mathematically blocking adversarial collapse below Euclidean distance and restoring exact local precision near goals.
2. **Spectral Normalization (`use_spectral_norm=True`):** Constrains the Lipschitz constant of every linear layer (`fc1`, `fc2`, `fc_out`, `skip`) in `IQEHead` across all 192 latent dimensions (with a learned positive scale `softplus(log_scale)` initialized to `1.0`).
3. **Arc-Length QRL Dual Objective:** Uses exact cumulative latent trajectory arc-length $L(t \to t+k) = \sum_{j=0}^{k-1} \|z_{t+j+1} - z_{t+j}\|_2 \ge \|z_{t+k} - z_t\|_2$ as the multi-step upper bound and `q_head(z_t, z_{t+1}) <= 0.05 * ||z_{t+1} - z_t||_2` as the 1-step transition constraint under the smooth concave QRL dual push `E[exp(-d_CQ(z_a, z_b) / beta_arc)]`, recovering the intrinsic directed Riemannian geodesic detour excess without forcing noisy trajectory durations to match `k`.
4. **Conservative Off-Manifold Regularization (`L_cons`):** Penalizes `ReLU(d_CQ(z_a, z_b).detach() - d_CQ(z_a + δ, z_b))^2` for random off-manifold perturbations `σ ~ Uniform(0.2, 1.5)` so drifting off-manifold never lowers predicted planning cost.

## 3. Pre-Registered Pass / Kill Gates
- **Compute & Parameter Budget:** Zero test-time graph, zero CPU Dijkstra, `< 3%` parameter overhead over `18,034,478`, identical CEM solver budget (`num_samples=300, n_steps=30, topk=30`).
- **Adversarial Robustness Gate (checked before CEM eval):** On `Push-T` `noise ∈ {0.5, 1.0, 2.0}`, `min d_CQ(z0 + noise, zg) >= 0.90 * d_CQ(z0, zg)`.
- **Planning PASS Gate:**
  - `Push-T h25 >= 0.96` AND `Push-T h50 >= 0.72` (beating both `LeWM-L2` `0.54` and `NGC` `0.68`),
  - `TwoRoom h25 >= 0.98`, `TwoRoom h50 >= 0.98`, `TwoRoom OOD >= 0.60` (beating `LeWM-L2` `0.34` and `NGC` `0.58`).
- **KILL / Re-plan Gate:** If adversarial robustness fails (`< 0.90` at `noise=0.5`) or `q_head` collapses (`detour_ratio < 0.02` on TwoRoom), halt and re-plan before running CEM.
