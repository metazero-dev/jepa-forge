# Exp 004d: Manifold-Anchored Exact-Quasimetric LeWorldModel (`MAQ-LeWM`)

**Status:** `PENDING_SCREEN`  
**Date:** 2026-12-07  
**Track:** Track B (Solving the Folding–Asymmetry–OOD Trilemma without Graphs)

## 1. Empirical Motivation from `Exp 004c` Diagnostics (`task-1344`)
- `Exp 004c` (`Max-CQ-LeWM`) learned strong long-horizon metricity & irreversible asymmetry (`k=5: q_fwd=16.49 vs L2=14.03`, `k=10: q_fwd=31.73, q_rev=60.82` while `L2` saturates at `19.48..20.00`), lifting Push-T from `0.80 / 0.60` (`Exp 004b`) to `0.90 / 0.60` (`LeWM-L2` = `0.94 / 0.54`, `NGC` = `0.98 / 0.68`).
- Two remaining failure modes prevented `Max-CQ-LeWM` from matching or beating `NGC`:
  1. **Short-Horizon Local Distortion:** `q > L2` occurred on `78.4%` of `k=1` pairs (`0.752 vs 0.616`), slightly perturbing local goal attraction (`0.94 -> 0.90` at `h25`). `GeodesicLeWM` (`NGC`) explicitly avoids this via `d_direct <= r_local`.
  2. **Missing Off-Manifold Projection Penalty:** `NGC` includes `top_dists` (`+ d(z_t, bank)` projection residual), keeping CEM rollouts close to the learned latent manifold.

## 2. Causal Hypothesis (`MAQ-LeWM`)
Combining **three** complementary components over frozen offline pixel latents (zero graph at test time, zero state/proprio/reward):
1. **Smooth Local Euclidean Ball (`local_ball_radius = 10.0`):** Zero local gradient distortion (`d == L2` cleanly inside local contact neighborhoods).
2. **Exact-Quasimetric Max-CQ (`d = max(L2, q_psi)` with tight `--dual-eps 0.002` and `--cons-weight 5.0`):** Captures folded multi-step detours & irreversible contact barriers outside the local ball while preserving `>= L2` monotonicity.
3. **Parametric Off-Manifold Energy Head (`m_phi(z)`):** Spectral-norm MLP regressing off-manifold distance `ReLU(d_NN(z, ref_bank) - r0_med)` across real, noisy, and cross-episode interpolated latents, eliminating off-manifold CEM hallucination (`terminal_nn_dist <= 9.0`) without storing or querying a k-NN graph at test time.

## 3. Pre-Registered Pass / Kill Gates (Push-T Screen)
- **PASS Gate:** `Push-T h25 >= 0.94` AND `Push-T h50 >= 0.70` (beating BOTH `LeWM-L2` `0.54` AND `NGC` `0.68`), with `Spearman(m_phi, target) >= 0.85` and adversarial `min_ratio >= 0.90`.
- **KILL Gate:** `Push-T h25 < 0.92` OR `Push-T h50 <= 0.64`.
