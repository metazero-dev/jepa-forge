# Exp 003: Directed Predictor-Verified Quasimetric Graph (`DPG-LeWM`)

**Status:** `PRUNED` (Killed on `Push-T h50` screen: `0.52 < 0.72` Pass Gate; documented negative result)  
**Date:** 2026-12-07  
**Track:** Track B (Latent Geometry, Asymmetry & Long-Horizon Planning in LeWorldModel)

## Screen Result & Root-Cause Diagnosis (`2026-12-07`)
- **Command:** `uv run python -m jepa_forge.run --config experiments/003_directed_pred_graph/config_pusht_h50.yaml`
- **Graph Build Stats (`N=4096`):** `temporal=3840`, `accepted_stitch=4998`, `rejected_stitch=60538` (`92.4%` rejection at `tau_pred=1.933`), `weak_comp=79`, **`strong_comp=3374`** (`sigma=4.600`, `r_local=8.547`).
- **Screen Metric (`Push-T h50`, `seed=42`):** `success_rate = 0.52` (`wall_clock_sec = 211.55s`, `param_count = 18,034,478`), failing the pre-registered Pass Gate (`>= 0.72`) and underperforming both `NGC` (`0.68`) and `LeWM-L2` (`0.54`).
- **Root Cause (Connectivity–Validity Dilemma of Discrete Graphs):** Rejecting spurious cross-contact edges via the 1-step forward predictor fragments a `4,096`-node offline directed graph into `3,374` strongly connected components (`79` weak components). With almost no multi-trajectory directed paths reaching arbitrary goals, planning reverts to unreachable fallback (`cap + L2`), matching `LeWM-L2` (`0.52` vs `0.54`). This empirically establishes why **parametric continuous quasimetric generalization (`Q-LeWM`, Exp 004)** is required instead of sparse discrete graphs.
- **Action Taken:** Hypothesis `PRUNED`; dead-end `DPG-LeWM` model/script code removed, `hypothesis.md`, `config_pusht_h50.yaml`, and `metrics.json` preserved as a negative result.

## 1. Empirical Motivation from Phase 1 Baselines & Diagnostics
In Phase 1 (`results/baselines.json` and `diag_phase1.py`), undirected spatial k-NN geodesic planning (`NGC`, `arXiv:2610.25013`) improves `Push-T h50` (`goal_offset=50`, `eval_budget=100`) from `0.54` (`LeWM-L2`) to `0.68`, yet still leaves `32%` failure and shows clear structural distortion on asymmetric contact-rich manipulation:
1. **Cross-contact / teleport shortcuts:** In `checkpoints/ngc_pusht` (`N=4096`, `k=10`), **99.58%** of undirected edges cross episode boundaries, and **35.07%** jump across large block displacements (`|Δblock_pos| > 30 px` or `> 15 px` far from agent).
2. **Metric degradation vs. ambient L2:** On intra-episode pairs in `Push-T`, undirected `NGC` reduces Spearman correlation with temporal offset `|Δt|` from **`0.8000`** (`L2`) down to **`0.7158`** (`NGC_geo`), and with physical position distance from **`0.4906`** to **`0.3556`**.
3. **Predictor feasibility separates causal edges & directionality:** Evaluating 1-step forward predictor residual `r(z_u -> z_v) = min_a ||P(z_u, a) - z_v||_2` (purely self-supervised from the pretrained `LeWM` predictor, zero state/proprio/rewards) separates clean intra-episode edges from spurious cross-contact edges at **`0.9428` ROC-AUC** (`1.885` vs `9.810` median residual), and exhibits **>2x directional asymmetry** (`1.806` forward `z_t -> z_{t+1}` vs `3.754` reversed `z_{t+1} -> z_t`).

## 2. Hypothesis
Replacing the undirected symmetric k-NN graph with a **directed temporal-transition + forward-predictor-verified stitching graph (`DPG-LeWM`)** and planning with **directed reverse-Dijkstra quasimetric distances `d_dir(z_T -> z_g)`**:
1. Eliminates impossible cross-contact and reversed-physics shortcuts in asymmetric manipulation (`Push-T`),
2. Preserves local geodesic unfolding along dynamically reachable paths without touching `state`, `proprio`, or `reward`, and
3. Improves long-horizon `Push-T h50` success rate over *both* `LeWM-L2` (`0.54`) and undirected `NGC` (`0.68`) under identical `param_count` (`18,034,478`), bank size (`N=4096`), and CEM compute budget (`num_samples=300, n_steps=30, topk=30`).

## 3. Method Specification (Zero Leakage)
- **Contiguous Trajectory Bank (`N=4096`):** Sample `256` episodes × `16` consecutive frames at stride `action_block=5` (pure offline `pixels` + `action` only; zero state/proprio/reward access during graph building).
- **Directed Temporal Backbone:** Add strictly forward edges `(u_t -> u_{t+1})` with weight `||z_{t+1} - z_t||_2`.
- **Forward-Predictor-Verified Directed Stitching:** For each node `u` (using its offline 3-frame latent history and history actions), test top `k_cand=16` cross-snippet latent L2 neighbors `v` using `K=64` sampled offline action blocks: keep directed edge `u -> v` iff residual `< tau_pred` (75th percentile of true 1-step forward predictor residual on the snippets) and residual `< 0.85 * ||z_u - z_v||_2`, weighted by `||z_v - z_u||_2 + alpha_pred * residual`.
- **Directed CEM Cost (`DirectedGeodesicLeWM`):** Compute reverse shortest paths `d_dir(node -> z_g)` via directed Dijkstra on `G^T` (cached per goal), with smooth finite fallback `finite_cap + ||z_T - z_g||_2` on unreachable pairs so CEM avoids `inf`/`NaN`.

## 4. Pre-Registered Pass / Kill Gates
- **Compute & Parameter Budget:** `param_count == 18,034,478`, `N == 4096`, `eval_budget == 100` (`h50`), `eval_budget == 50` (`h25`), identical CEM hyperparameters.
- **PASS Gate:**
  - `Push-T h50` `success_rate >= 0.72` (beating both `LeWM-L2` `0.54` and undirected `NGC` `0.68` by `>= +4 pp`), AND
  - `Push-T h25` `success_rate >= 0.96`.
- **KILL Gate:**
  - If `Push-T h50 < 0.72`, mark `PRUNED`, retain `metrics.json` as a documented negative result, and proceed to Exp 004 (`Q-LeWM`) without promoting `DPG-LeWM`.
