# Exp 006: Compute-Matched Multi-Seed Verification & OFAT Ablations (`Max-CQ-LeWM`)

**Status:** `COMPLETED` (`require_clean_git: true`, `84 validated runs`, `dirty: false`)  
**Date:** 2026-12-07  
**Track:** Track B (`ablation-evolve`)

## 1. Unified Method Specification (`Max-CQ-LeWM`)
Over frozen `LeWM` encoder + predictor parameters (zero graph at test time, zero state/proprio/reward access):
$$d_{\mathrm{CQ}}(z_a, z_b) = \|z_a - z_b\|_2 + g(z_a, z_b)\,\mathrm{ReLU}\!\left(q_\psi^{\mathrm{SN\text{-}IQE}}(z_a, z_b) - \|z_a - z_b\|_2\right)$$
where:
- $q_\psi^{\mathrm{SN\text{-}IQE}}$ adds `+371,842` parameters (`+2.06%`) using a Spectral-Norm Residual MLP into Interval Quasimetric Coordinates ($K=32, M=8$),
- $g(z_a, z_b) = \operatorname{clamp}((\|z_a - z_b\|_2 - r_{\mathrm{knn90}}) / r_{\mathrm{knn90}}, 0, 1)$ switches smoothly to exact Euclidean distance inside the graph-free empirical local-ball threshold $r_{\mathrm{knn90}}$ (90th percentile of 10-NN latent distances across 4,096 random offline frames; `--local-ball-radius -1`: `7.5429` TwoRoom, `11.5207` Push-T, `10.3961` OGBench-Cube at `seed=42`),
- Trained for `25,000` AdamW steps (`bs=1024`, `lr=3e-4`, `cons_weight=2.0`, `dual_eps=0.01`, `beta_push=12.0`) with exact 1-step arc upper bound $q_1 \le \|z_{t+1}-z_t\|_2$, multi-step arc upper bound $q_k \le \mathrm{arc}_k$, mixture push-up (`0.50` random + `0.25` L2-hard-negative + `0.25` reversed intra-episode), and off-manifold conservative regularizer $L_{\mathrm{cons}}$.

## 2. Multi-Seed Verification Protocol (`seeds = 42, 43, 44`)
- **Benchmarks (7 non-floor locked splits under frozen `eval/`):**
  - `TwoRoom`: `h25`, `h50` (`goal_offset=50, eval_budget=100`), `OOD` (`variation=[agent.position, target.position, door.position]`).
  - `Push-T`: `h25`, `h50`.
  - `OGBench-Cube`: `h25`, `h50`.
- **Baselines Compared Compute-Matched across ALL 3 seeds:**
  1. `LeWM-L2` (`checkpoints/lewm-{tworooms,pusht,cube}`),
  2. `NGC` (`checkpoints/ngc_{tworoom,pusht,cube}`, arXiv:2610.25013 spatial k-NN geodesic),
  3. `Max-CQ-LeWM` (`checkpoints/exp006_max_cq_{tworoom,pusht,cube}_s{42,43,44}`).
- All Phase 3 runs execute on a clean git tree (`require_clean_git: true`, `dirty: false`) into `outputs/exp006_multiseed/<run_id>` (and archived into `experiments/006_multiseed_max_cq/results/`).

## 3. One-Factor-at-a-Time (OFAT) Ablations (`seeds = 42, 43, 44`)
1. **`ablat_no_local_ball`** (`--local-ball-radius 0.0`): strips smooth local Euclidean ball gating across `Push-T h25/h50` and `TwoRoom h50/OOD`.
2. **`ablat_symmetric`** (`--symmetrize`): replaces asymmetric IQE $q_\psi(a, b)$ with $\frac{1}{2}(q_\psi(a, b) + q_\psi(b, a))$ on `Push-T h50` to isolate directional asymmetry.
3. **`ablat_no_hard_neg`** (`--no-hard-negatives`): removes L2-near hard-negative & reversed-pair terms from `l_push` on `Push-T h50`.
4. **`ablat_no_cons`** (`--cons-weight 0.0`): removes conservative off-manifold monotonicity regularizer $L_{\mathrm{cons}}$ on `Push-T h50` (measuring both CEM planning & adversarial perturbation `min_ratio`).
