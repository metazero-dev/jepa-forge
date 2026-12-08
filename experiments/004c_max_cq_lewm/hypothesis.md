# Exp 004c: Exact-Quasimetric Conservative Max-CQ-LeWM (`Max-CQ-LeWM`)

**Status:** `PROMOTED -> Exp 006 (Multi-Seed Verification)`  
**Date:** 2026-12-07  
**Track:** Track B (Solving the Folding–Asymmetry–OOD Trilemma without Graphs)

## 1. Root-Cause Diagnosis of Exp 004b (`CQ-LeWM`) Bottleneck
Exp 004b (`d(a, b) = ||a - b||_2 + q_psi^SN-IQE(a, b)`) eliminated off-manifold CEM adversarial exploitation (`min_ratio = 0.95..1.58`) and lifted Push-T to `0.80 (h25) / 0.60 (h50)`, beating `LeWM-L2` (`0.54`) at `h50`, while maintaining `0.98 / 0.98 / 0.58` on `TwoRoom`. However, two mathematical bottlenecks limited Exp 004b:
1. **Artificial 5% Triangle-Inequality Cap:** `train_q_lewm.py` constrained `q_1 <= 0.05 * ||z_{t+1} - z_t||_2`. Because `IQEHead` obeys exact triangle inequality (`q(z_0, z_k) <= sum_t q(z_t, z_{t+1}) <= 0.05 * arc_k`), `q_psi` was mathematically capped to at most 5% of true geodesic arc length, preventing it from representing large folded detours or steep irreversible barriers.
2. **Local Neighborhood Distortion:** Even near local goals inside Euclidean neighborhoods, adding residual `q_psi` slightly perturbed gradients (`Push-T h25`: `0.94 -> 0.80`).

## 2. Exact-Quasimetric Hypothesis (`Max-CQ-LeWM`)
Define the planning cost over frozen `LeWM` latents as the **pointwise maximum** of ambient Euclidean distance and a Spectral-Norm Interval Quasimetric Embedding (`IQEHead`):
$$d_{\mathrm{CQ}}(z_a, z_b) = \max\big(\|z_a - z_b\|_2,\ q_\psi^{\mathrm{SN\text{-}IQE}}(z_a, z_b)\big)$$
Because both $\|z_a - z_b\|_2$ (metric) and $q_\psi$ (IQE quasimetric) satisfy non-negativity, identity of indiscernibles ($d(z,z)=0$), and triangle inequality, their pointwise maximum $d_{\mathrm{CQ}}$ is **provably an exact quasimetric**:
1. **Zero Local Euclidean Distortion:** Trained with exact 1-step arc upper bound `q(z_t, z_{t+1}) <= ||z_{t+1} - z_t||_2` (no `0.05` cap!), `q <= ||.||_2` inside straight local neighborhoods, so `max(||.||_2, q) == ||.||_2` automatically with zero `r_local` tuning.
2. **Full Geodesic & Asymmetric Capacity:** Multi-step folded or irreversible contact pairs obey `q(z_0, z_k) <= arc_k` (full trajectory arc length), allowing `q > ||.||_2` whenever Euclidean L2 takes a folded/irreversible shortcut.
3. **Hard-Negative & Irreversible Barrier Contrast:** Mixture push-up (`0.50` random cross-episode + `0.25` hard L2-near cross-episode pairs + `0.25` time-reversed intra-episode pairs) concentrates capacity specifically on folded shortcuts and irreversible dynamics.
4. **Provable Off-Manifold CEM Lower Bound:** $d_{\mathrm{CQ}}(z_a, z_b) \ge \|z_a - z_b\|_2$ everywhere, reinforced by Spectral Norm + Conservative penalty `L_cons`.
5. **Unbiased Full-Dataset Training:** `--max-episodes 0` caches all offline trajectories (18,685 Push-T / 10,000 TwoRoom / 10,000 OGBench-Cube episodes) using pixels + trajectory structure only (zero state/proprio/reward).

## 3. Pre-Registered Pass / Kill Gates
- **Compute / Architecture Match:** Same frozen ViT-tiny encoder/predictor, `+371k` parameter IQE head (`~2.06%`), identical CEM budgets/horizons (`eval/` immutable).
- **PASS Gate:** Beat BOTH `LeWM-L2` AND `NGC` on:
  - `Push-T h50 >= 0.70` (vs `LeWM-L2 0.54`, `NGC 0.68`)
  - `OGBench-Cube h50 >= 0.66` (vs `LeWM-L2 0.50`, `NGC 0.64`)
  - `TwoRoom OOD >= 0.60` (vs `LeWM-L2 0.34`, `NGC 0.58`)
  while matching/beating short/standard horizons (`TwoRoom h25 >= 0.98`, `TwoRoom h50 >= 0.98`, `Push-T h25 >= 0.94`, `OGBench-Cube h25 >= 0.76`).
- **KILL Gate (Fail-First on Push-T):** If `Push-T h25 < 0.90` OR `Push-T h50 <= 0.62`, OR `q > L2` fraction `< 0.05`, OR adversarial perturbation `min_ratio < 0.85`, halt and re-plan before running TwoRoom/Cube.
