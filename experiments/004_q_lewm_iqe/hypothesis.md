# Exp 004: Zero-Graph Distilled Interval Quasimetric World-Model Head (`Q-LeWM`)

**Status:** `PENDING_SCREEN`  
**Date:** 2026-12-07  
**Track:** Track B (Solving the Folding–Asymmetry–OOD Trilemma in Pixel-Based JEPA World Models)

## 1. Empirical Motivation from Phase 1 Baselines & Diagnostics
Non-parametric undirected k-NN geodesic planning (`NGC`, `arXiv:2610.25013`) resolves SIGReg manifold folding on static, in-distribution 2D navigation (`TwoRoom h25`: `0.86 -> 1.00`, `h50`: `0.48 -> 0.98`), yet Phase 1 benchmarks and diagnostics expose **two fundamental failures of non-parametric k-NN graphs**:
1. **OOD Collapse (`TwoRoom door.position`):** `TwoRoom` training trajectories (`data/tworoom.h5`) have fixed `door_y = 49.0`. Under OOD `door_y ∈ [2.0, 223.0]`, mean NN distance to the `4,096`-node bank doubles (`2.419 -> 4.822` for starts, `3.268 -> 5.560` for goals, with `18.0%` of OOD goals outside `r_local = 7.840`). Consequently, `NGC` collapses **-42 pp** from `1.00` (`h25`) / `0.98` (`h50`) down to **`0.58`** (`TwoRoom OOD`).
2. **Asymmetry & Cross-Contact Shortcuts (`Push-T`):** `35.07%` of undirected k-NN edges in `checkpoints/ngc_pusht` teleport across contact boundaries (`|Δblock_pos| > 30 px` or `> 15 px` far from the agent), degrading intra-episode `Spearman(|Δt|, dist)` from `0.8000` (ambient `L2`) down to `0.7158` (`NGC`) and leaving `Push-T h50` at `0.68` (`LeWM-L2` at `0.54`). Meanwhile, forward-predictor residuals show **>2x asymmetry** (`1.806` forward vs `3.754` reverse).

## 2. Hypothesis
Replacing test-time non-parametric k-NN graphs + CPU Dijkstra (`NGC` / `DPG-LeWM`) with a lightweight, parametric **Interval Quasimetric Embedding (`IQE`)** distance head (`q_psi(z_a, z_b)`, Wang & Isola 2022) trained purely from offline frozen-encoder trajectory latents via **Quasimetric Reinforcement Learning (`QRL`) dual + multi-step horizon bounds + latent jitter augmentation** (`Wang et al. 2023`, **zero state, proprio, or reward supervision**):
1. **Unfolds SIGReg manifolds** without an explicit bank (`d_IQE(z_a, z_b)` learned from `Δt` temporal reachability across trajectories),
2. **Enforces asymmetric causal directionality & triangle inequality** architecturally (`d(a,b) != d(b,a)`, `d(a,c) <= d(a,b) + d(b,c)`), eliminating impossible cross-contact shortcuts, and
3. **Generalizes parametrically across OOD variations (`TwoRoom door.position`) and noisy rollouts** via smooth neural extrapolation trained with latent Gaussian jitter (`σ = 0.08`) while cutting planning compute (single batched GPU forward pass vs CPU Dijkstra).

## 3. Method Specification (Zero State/Proprio/Reward Leakage)
- **Architecture (`IQEHead` + `QLeWM`):**
  - Frozen `LeWM` encoder (`ViT-tiny`), `predictor`, `action_encoder`, `projector`, `pred_proj` (`18,034,478` params).
  - Lightweight trainable `IQEHead` (`ResidualMLP: 192 -> 384 -> 384 -> K*M` with `K=32, M=8`, `LayerNorm + SiLU`, `~380K` params = **2.1% overhead**):
    `diff = F.relu(u - v).view(..., K, M)`
    `q(a, b) = alpha * diff.max(dim=-1).values.mean(dim=-1) + (1 - alpha) * diff.mean(dim=(-1, -2))`
  - Test-time CEM criterion: `q_psi(z_T, z_g) + l2_blend * mse(z_T, z_g)` (`l2_blend = 0.05` default for local precision, ablated to `0.0` in Phase 3).
- **Pure Offline Pixel Training (`scripts/train_q_lewm.py`):**
  - Uses ONLY `pixels`, `episode_idx`/`ep_idx`, and `step_idx` at stride `action_block = 5`.
  - Loss combines:
    1. 1-step transition bound `ReLU(q(z_t, z_{t+1}) - 1)^2` (+ mild calibration),
    2. Multi-step intra-episode consistency `ReLU(q(z_t, z_{t+k}) - k)^2` (`k ~ Uniform{1..12}`) + short-horizon (`k <= 4`) calibration,
    3. Cross-episode QRL dual pushing loss `-log1p(q(z_a, z_b) / scale)` modulated by dual Lagrange multiplier `λ` keeping 1-step slack `<= 0.02`,
    4. Latent Gaussian jitter augmentation (`σ = 0.08` on `50%` of batches) for OOD and drift robustness.

## 4. Pre-Registered Pass / Kill Gates
- **Compute & Parameter Budget:** Zero test-time graph, zero CPU Dijkstra, `< 3%` parameter overhead over `18,034,478` (`<= 18,575,000` params), identical CEM solver budget (`num_samples=300, n_steps=30, topk=30`).
- **PASS Gate (must beat BOTH `LeWM-L2` AND undirected `NGC`):**
  1. `Push-T h50` `success_rate >= 0.72` (beating `LeWM-L2` `0.54` and `NGC` `0.68`), AND
  2. `TwoRoom OOD (door.position)` `success_rate >= 0.64` (beating `LeWM-L2` `0.34` and `NGC` `0.58`), AND
  3. `TwoRoom h25 >= 0.96`, `TwoRoom h50 >= 0.96`, `Push-T h25 >= 0.96`, AND planning wall-clock `<= NGC`.
- **KILL Gate:**
  - If `Q-LeWM` fails to achieve `Spearman(q, Δt) > 0.85` on validation trajectories or fails both headline Pass targets (`Push-T h50 < 0.72` and `TwoRoom OOD < 0.64`), diagnose or mark `PRUNED`.
