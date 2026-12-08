# Max-CQ-LeWM: Graph-Free Conservative Quasimetric Planning for Pixel-Based JEPA World Models

**Author:** `metazero-dev` ([GitHub: metazero-dev/jepa-forge](https://github.com/metazero-dev/jepa-forge) | [Hugging Face: metazero](https://huggingface.co/metazero))  
**Release:** [HF Model (`metazero/max-cq-lewm`)](https://huggingface.co/metazero/max-cq-lewm) | [HF Dataset (`metazero/max-cq-lewm-eval`)](https://huggingface.co/datasets/metazero/max-cq-lewm-eval)  
**Code & Artifacts:** `src/jepa_forge/models/q_lewm.py`, `results/baselines.json`, `experiments/006_multiseed_max_cq/`

---

## Abstract

Pixel-based Joint-Embedding Predictive Architectures such as **LeWorldModel (LeWM)** learn compact latent dynamics via the Sketched-Isotropic-Gaussian Regularizer (SIGReg), yet ambient Euclidean ($\ell_2$) Cross-Entropy Method (CEM) planning degrades severely across longer horizons (`TwoRoom h=50`: `0.573 ± 0.068`; `Push-T h=50`: `0.447 ± 0.074`) and out-of-distribution (OOD) layout shifts (`TwoRoom OOD`: `0.307 ± 0.025`). Recent manifold-graph planning (**NGC**, You et al., 2026) improves planning on `TwoRoom` and contact-rich manipulation by computing shortest paths over an offline mutual $k$-NN latent graph, but relies on undirected edges that cannot express irreversible contact asymmetry, degrades under unseen OOD layout shifts, and incurs $O(M)$ test-time graph-query and memory scaling in node-bank size $M$ (`N` in NGC).

We diagnose this **Folding–Asymmetry–OOD Trilemma** and systematically test discrete directed graphs (`Exp 003`), unconstrained quasimetrics (`Exp 004`), additive residual quasimetrics (`Exp 004b`), auxiliary manifold-energy heads (`Exp 004d`), and multi-step autoregressive predictor fine-tuning (`Exp 005/005b`) before promoting **Max-CQ-LeWM**: a lightweight (`+371,842` parameters, `+2.06%`), zero-graph planning head trained purely from frozen-encoder offline pixels and trajectory structure (zero state, proprioception, or reward supervision). `Max-CQ-LeWM` combines a spectral-normalized maxmean ReLU quasimetric head, graph-free empirical local-ball gating ($r_{\mathrm{knn90}}$), and an off-manifold conservative regularizer ($\mathcal{L}_{\mathrm{cons}}$) via a gated max-Euclidean quasimetric cost $d_{\mathrm{CQ}}$. Across compute-matched 3-seed evaluations (`seeds 42, 43, 44`) on seven non-floor benchmarks spanning `TwoRoom`, `Push-T`, and `OGBench-Cube`, `Max-CQ-LeWM` improves aggregate 7-split success rate from `0.615` (`LeWM-L2`) and `0.782` (`NGC`) to **`0.789`**, wins **4/4 hard long-horizon & OOD splits** (`0.718` vs `0.702` `NGC` and `0.468` `LeWM-L2`), cuts planning wall-clock time on every split (`180.1s` vs `194.1s` `NGC` on `Push-T h=50`), and eliminates test-time graph lookups with constant **`0.654 ms`** latency and **`1.42 MB`** state memory—**`214×` faster** than cold `NGC` Dijkstra queries (`140.26 ms`) and **`40.4×` smaller** (`57.33 MB`) at $M = 65{,}536$.

---

## 1. Introduction

Latent-space Model Predictive Control (MPC) over learned visual world models plans by unrolling an action-conditioned latent dynamics predictor and minimizing latent goal costs over the horizon or at the terminal step (Zhou et al., 2025; Sobal et al., 2025; Maes et al., 2026). **LeWorldModel (LeWM)** (Maes et al., 2026) trains an end-to-end ViT-tiny pixel encoder and transformer dynamics predictor stably using 1-step prediction plus the Sketched-Isotropic-Gaussian Regularizer (SIGReg), achieving strong standard-horizon control using simple ambient $\ell_2$ CEM terminal costs.

However, our systematic Phase 1 diagnostics expose three intertwined limitations when moving from standard in-distribution horizons (`h=25`) to hard long-horizon (`h=50`), asymmetric contact-rich manipulation (`Push-T`, `OGBench-Cube`), and OOD variation shifts:

1. **SIGReg Manifold Folding:** Global $\ell_2$ distances cut through obstacle walls and folded curved manifolds (`TwoRoom h=25 -> h=50`: `0.853 -> 0.573`).
2. **Undirected Latent Graph Shortcuts & Non-Parametric Fragility:** Replacing ambient $\ell_2$ with shortest paths along an offline mutual $k$-NN graph constructed over $N$ encoded training latents (**NGC**, You et al., 2026) improves performance on all four LeWM tasks (`TwoRoom h=50`: `0.993`), yet has key structural limitations observed in our benchmarks:
   - Undirected mutual $k$-NN edges cannot express irreversible contact transitions (`35.07%` of `Push-T` k-NN edges jump large block displacements, reducing intra-episode `Spearman(|Δt|, dist)` from `0.8000` (`L2`) down to `0.7158` (`NGC`) at `seed=42`, as logged in `experiments/003_directed_pred_graph/hypothesis.md`).
   - Non-parametric bank attachment degrades under OOD geometric layout shifts (`TwoRoom OOD` `door.position` shifts double latent NN distance to the `4,096`-frame bank from `2.419 -> 4.822` for starts and `3.268 -> 5.560` for goals per `experiments/004_q_lewm_iqe/hypothesis.md`, dropping `NGC` to `0.573 ± 0.025`).
   - Maintaining and attaching to an $M$-node latent graph scales linearly to superlinearly with node count $M$: while You et al. (2026) precompute all-pairs shortest paths offline (`Cached` mode: `4.22 ms` at $M=65{,}536$), constructing/querying dynamic or novel-goal shortest paths (`Cold Dijkstra`) reaches `140.26 ms` per query alongside `57.33 MB` of extra graph state at $M = 65{,}536$.
3. **Exposure Bias & Off-Manifold CEM Exploitation:** Open-loop latent rollout MSE grows by `2.38×` (`TwoRoom`), `8.36×` (`Push-T`), and `8.59×` (`OGBench-Cube`) over just 5 rollout steps (`seed=42`), while minor-eigenvalue latent directions exhibit large SIGReg Epps–Pulley blind spots (`blind_spot_gap = 0.393` to `0.405`). Worse, replacing $\ell_2$ with a naive unconstrained learned quasimetric (`Exp 004`) allows CEM's `30 × 300` optimizer to exploit off-manifold holes (`8.061 -> 3.384`, `-58%` at $\sigma=0.5$ in `experiments/004b_cq_lewm/hypothesis.md`, collapsing `Push-T h=50` to `0.28`).

We show that **Max-CQ-LeWM** resolves these bottlenecks without modifying the frozen `LeWM` encoder or predictor weights and without building or querying any test-time graph. Through controlled **one-factor-at-a-time (OFAT)** ablations and perturbation robustness audits, we also establish an unexpected mechanistic finding: while `Max-CQ-LeWM` preserves `1.97×` directional quasimetric asymmetry on `Push-T`, **5-step receding-horizon CEM shows equal planning performance under a symmetrized variant (`0.627` vs `0.613`)**; instead, the dominant causal drivers of planning improvement and optimization stability are **spectral-normalized metric unfolding (`max(L2, q)`)**, **graph-free $r_{\mathrm{knn90}}$ local-ball preservation**, and **conservative off-manifold regularization ($\mathcal{L}_{\mathrm{cons}}$)**.

---

## 2. Related Work

- **Pixel-Based Latent World Models:** DINO-WM (Zhou et al., 2025) demonstrates zero-shot latent-space MPC using frozen pre-trained DINOv2 visual features and a ViT transition model, while PLDM (Sobal et al., 2025) trains JEPA latent dynamics from reward-free offline pixel data for horizon-wise latent MPC with ensemble uncertainty penalties. LeWorldModel (Maes et al., 2026) introduces stable end-to-end pixel JEPA training using 1-step prediction and SIGReg regularization paired with ambient $\ell_2$ CEM planning. Recent representation-level studies analyze the content–geometry tradeoff when JEPAs learn latent maps (Ren et al., 2026), apply temporally centered SIGReg across concatenated dual-view CLS projections for robot policy learning (Liu et al., 2026), and decompose latent progression and content coordinates (Thil et al., 2026). Rather than retraining the underlying encoder or projector, `Max-CQ-LeWM` leaves frozen LeWM representations intact and upgrades the planning metric geometry directly.
- **Manifold-Distance Planning:** You et al. (2026) propose Neighborhood Graph Cost (**NGC**), showing that latent world models benefit from replacing ambient Euclidean terminal costs with shortest-path distances along an undirected mutual $k$-NN graph constructed over $N$ training latents. Our Phase 1–3 benchmarks confirm NGC's large gains over `LeWM-L2` while quantifying its cross-contact distortion, OOD sensitivity, and $O(M)$ bank memory and query scaling.
- **Quasimetric Learning:** Interval Quasimetric Embeddings (IQE; Wang & Isola, 2022) construct embeddings satisfying non-negativity, zero self-distance, and the exact triangle inequality while permitting directional asymmetry ($q(a,b) \neq q(b,a)$), unlike symmetric metrics. Quasimetric Reinforcement Learning (QRL; Wang et al., 2023) introduces dual constrained optimization of quasimetrics from offline transitions. Building on these foundations, our `Max-CQ-LeWM` head learns a spectral-normalized residual projection with a max-mean ReLU quasimetric reduction tailored to **self-supervised pixel JEPA CEM planning**, adding a strict Euclidean lower-bound gate ($r_{\mathrm{knn90}}$) and conservative off-manifold monotonicity regularization ($\mathcal{L}_{\mathrm{cons}}$) essential to prevent adversarial CEM exploitation.

---

## 3. Baseline Diagnostics & Failure Analysis

Before proposing new planning heads, we locked `eval/` (`eval/tworoom.py`, `eval/benchmark.py`, `eval/schema.json`) and established 15 canonical `seed=42` baseline runs in `results/baselines.json` across `LeWM-L2` and `NGC`. Key empirical findings (`Figure 4`):

1. **Autoregressive Rollout Exposure Bias (`Figure 4a`):** On 5-step open-loop evaluation (`action_block=5`), latent rollout MSE grows rapidly from step 1 to step 5: `TwoRoom` `0.0609 -> 0.1447` (`drift_ratio = 2.38`), `Push-T` `0.00608 -> 0.05086` (`drift_ratio = 8.36`), and `OGBench-Cube` `0.00389 -> 0.03346` (`drift_ratio = 8.59`).
2. **SIGReg Minor-Axis Blind Spots (`Figure 4b`):** Across all three environments, Epps–Pulley non-Gaussianity stays near zero along random slices (`0.0158` TwoRoom, `0.00369` Push-T, `0.00319` Cube), yet spikes along the minor empirical covariance eigenvectors (`0.4091`, `0.4080`, `0.4085`), yielding `blind_spot_gap` values of `0.393` (`TwoRoom`), `0.404` (`Push-T`), and `0.405` (`OGBench-Cube`).
3. **Asymmetry & Graph Fragmentation (`Push-T`):** In `TwoRoom`, forward (`z_t -> z_{t+1}`) and reverse (`z_{t+1} -> z_t`) 1-step predictor residuals are nearly symmetric. In contrast, on `Push-T`, forward predictor residuals have `1.806` median norm vs `3.754` reversed (`> 2×` causal asymmetry), and 1-step predictor feasibility separates clean intra-episode transitions from spurious cross-episode k-NN edges at `0.9428` ROC-AUC (`experiments/003_directed_pred_graph/hypothesis.md`).
4. **Frozen-Encoder Visual OOD Floor (`Push-T OOD`):** On `Push-T` visual layout/appearance shifts (`variation` splits), both `LeWM-L2` and `NGC` scored `0.00` at `seed=42` (`terminal_nn_dist = 10.249` and `9.551`). Because planning-criterion heads cannot fix frozen pixel encoder collapse under severe visual texture/color domain shifts, multi-seed Phase 3 benchmarking focused on the **7 non-floor splits** (`TwoRoom h25, h50, OOD`, `Push-T h25, h50`, `OGBench-Cube h25, h50`).

![Open-Loop Exposure Bias and SIGReg Minor-Axis Blind Spots](figs/fig4_diagnostics_and_paradox.png)
*Figure 4: (a) 5-step open-loop rollout MSE across environments alongside the Exp 005b (`RC-LeWM`) MSE-vs-CEM paradox (`-30.7%` terminal MSE reduction vs `0.54 -> 0.40` `Push-T h=50` success drop). (b) Epps–Pulley non-Gaussianity along random slices vs principal and minor empirical covariance eigenvectors.*

---

## 4. Method: `Max-CQ-LeWM`

Let $z_a, z_b \in \mathbb{R}^D$ ($D = 192$) be latent goal/state embeddings produced by a **frozen** pretrained `LeWM` ViT-tiny encoder and transformer predictor. `Max-CQ-LeWM` leaves the `18.03M`-parameter dynamics backbone completely untouched and attaches only an IQE-inspired max-mean quasimetric head $q_\psi^{\mathrm{SN\text{-}IQE}}(z_a, z_b)$ (`371,842` parameters, `+2.06%` overhead).

### 4.1 Spectral-Normalized Quasimetric Head (`IQEHead`)

Inspired by the max–mean multi-component quasimetric reduction of Interval Quasimetric Embeddings (Wang & Isola, 2022; Wang et al., 2023), our `IQEHead` projects any latent vector $z \in \mathbb{R}^D$ through a trainable spectral-normalized residual MLP (`LayerNorm -> Linear_SN(192, 384) -> SiLU -> Residual_SN(384) -> Linear_SN(384, 256) + skip_SN(192, 256)`) into coordinates $u(z) \in \mathbb{R}^{K \times M}$ ($K = 32, M = 8$) and evaluates:

$$q_\psi^{\mathrm{SN\text{-}IQE}}(z_a, z_b) = s_\psi \left[ \alpha_\psi \frac{1}{K} \sum_{k=1}^{K} \max_{m=1..M} \mathrm{ReLU}\!\left(u_{k,m}(z_a) - u_{k,m}(z_b)\right) + (1 - \alpha_\psi) \frac{1}{KM} \sum_{k,m} \mathrm{ReLU}\!\left(u_{k,m}(z_a) - u_{k,m}(z_b)\right) \right]$$

where $\alpha_\psi = \sigma(\alpha_{\mathrm{logit}}) \in (0, 1)$ and $s_\psi = \mathrm{softplus}(\log s) > 0$. Because each coordinate difference $\mathrm{ReLU}(u(z_a)-u(z_b))$ satisfies non-negativity ($q_\psi \ge 0$), zero self-distance ($q_\psi(z,z)=0$), and subadditivity ($a-c \le \mathrm{ReLU}(a-b)+\mathrm{ReLU}(b-c)$, preserved under non-negative convex combinations and elementwise maxima), $q_\psi$ satisfies the exact triangle inequality while permitting directional asymmetry ($q_\psi(a, b) \ne q_\psi(b, a)$). At CEM planning time, $u(z_g)$ is encoded **once per goal**, reducing scoring of all $B \times S$ candidate rollouts to a single vectorized difference/reduction pass on GPU (`0.654 ms` at $B=1, S=300, T=5$).

### 4.2 Gated Max-Euclidean Criterion ($d_{\mathrm{CQ}}$) & Graph-Free Local Ball ($r_{\mathrm{knn90}}$)

Direct replacement of $\|z_a - z_b\|_2$ with $q_\psi$ distorts local Euclidean gradients inside convex neighborhoods (which dropped `Push-T h=25` from `0.90` to `0.66` in `Exp 004` and `0.80` in `Exp 004b`). Conversely, capping 1-step residuals at `0.05 * ||z_{t+1}-z_t||_2` (`Exp 004b`) mathematically limits multi-step $q_\psi$ below 5% of arc length. We therefore define the **gated pointwise-maximum distance**:

$$d_{\mathrm{CQ}}(z_a, z_b) = \|z_a - z_b\|_2 + g(z_a, z_b)\,\mathrm{ReLU}\!\left(q_\psi^{\mathrm{SN\text{-}IQE}}(z_a, z_b) - \|z_a - z_b\|_2\right)$$

with smooth local-ball gating $g(z_a, z_b) = \operatorname{clamp}\!\big((\|z_a - z_b\|_2 - r_{\mathrm{knn90}}) / r_{\mathrm{knn90}},\, 0,\, 1\big)$. When $r_{\mathrm{knn90}} = 0$, $d_{\mathrm{CQ}} = \max(\|\cdot\|_2, q_\psi)$ is strictly a quasimetric everywhere (as the pointwise maximum of a metric and a quasimetric). When $r_{\mathrm{knn90}} > 0$, $d_{\mathrm{CQ}} \equiv \|\cdot\|_2$ identically inside $\|z_a - z_b\|_2 \le r_{\mathrm{knn90}}$ and equals the exact quasimetric $\max(\|\cdot\|_2, q_\psi)$ for $\|z_a - z_b\|_2 \ge 2 r_{\mathrm{knn90}}$, acting as a smooth gated semi-quasimetric across the transition band $[r_{\mathrm{knn90}}, 2 r_{\mathrm{knn90}}]$.

Critically, $r_{\mathrm{knn90}}$ is computed **once offline during training** from `4,096` randomly sampled offline latent frames (`90`th percentile of 10-NN $\ell_2$ distances: `7.51 ± 0.03` TwoRoom, `11.53 ± 0.04` Push-T, `10.36 ± 0.03` Cube) and stored as a single scalar hyperparameter—zero frames or graphs are retained at test time.

### 4.3 Self-Supervised Offline Training Objective

`scripts/train_q_lewm.py` (`--mode max_cq --steps 25000 --max-episodes 0 --local-ball-radius -1 --cons-weight 2.0 --dual-eps 0.01 --beta-push 12.0`; exact multi-seed CLI provenance in `scripts/train_phase3_heads.sh`) trains $q_\psi$ purely from cached frozen-encoder latents and episode/step indices (`25,000` AdamW steps, `batch_size=1024`, `lr=3e-4`, `~110s` per head on RTX 5060 Ti; **zero access to `state`, `proprio`, or `reward`**). Let $m_1 = \operatorname{median}(\|z_{t+1} - z_t\|_2)$ denote the empirical median 1-step latent displacement across 10,000 sampled intra-episode transitions, used to make all hinge penalties and push-up temperature $\beta_{\mathrm{arc}} = 12.0\,m_1$ dimensionally invariant across environments:

1. **Normalized 1-Step & Multi-Step Arc-Length Upper Bounds:** Sample consecutive steps $(z_t, z_{t+1})$ and trajectory sub-segments $(z_t, z_{t+k})$ ($k \sim \mathcal{U}\{1..12\}$) with cumulative Euclidean latent arc length $L(t \to t+k) = \sum_{j=0}^{k-1} \|z_{t+j+1} - z_{t+j}\|_2$. Enforce slack-bounded normalized dual constraints:
   $$\mathcal{L}_{\mathrm{bound},1} = \mathbb{E}\!\left[\left(\frac{\mathrm{ReLU}(q_\psi(z_t, z_{t+1}) - \|z_{t+1} - z_t\|_2)}{m_1}\right)^2\right], \qquad \mathcal{L}_{\mathrm{bound},k} = \mathbb{E}\!\left[\left(\frac{\mathrm{ReLU}(q_\psi(z_t, z_{t+k}) - L(t \to t+k))}{m_1}\right)^2\right]$$
   combined as $\mathcal{L}_{\mathrm{trans}} = \mathcal{L}_{\mathrm{bound},1} + 0.25\,\mathcal{L}_{\mathrm{bound},k}$ under adaptive Lagrange multiplier $\lambda \in [1, 200]$ targeting $\mathcal{L}_{\mathrm{bound},1} \le \epsilon_{\mathrm{dual}}$ ($\epsilon_{\mathrm{dual}} = 0.01$, `dual_lr = 0.05`). Unlike `Exp 004b` (`0.05` multiplier), using the **exact** 1-step arc bound allows $q_\psi$ to expand up to true geodesic arc length without violating the triangle inequality.
2. **Mixture Geodesic & Irreversible Barrier Push-Up ($\mathcal{L}_{\mathrm{push}}$):** Maximize separation on raw $q_\psi$ via
   $$\mathcal{L}_{\mathrm{push}} = 0.50\,\mathbb{E}\!\left[e^{-q_\psi(z_r^{(a)}, z_r^{(b)}) / \beta_{\mathrm{arc}}}\right] + 0.25\,\mathbb{E}\!\left[e^{-q_\psi(z_r^{(a)}, z_{\mathrm{hard}}^{(b)}) / \beta_{\mathrm{arc}}}\right] + 0.25\,\mathbb{E}\!\left[e^{-q_\psi(z_{t+k}, z_t) / \beta_{\mathrm{arc}}}\right]$$
   combining **`50%` random cross-episode pairs**, **`25%` L2-hard-negative cross-episode pairs** (nearest non-identical Euclidean pairs in the mini-batch targeting folded shortcuts), and **`25%` time-reversed intra-episode pairs** $(z_{t+k}, z_t)$ (targeting irreversible transitions).
3. **Conservative Off-Manifold Regularizer ($\mathcal{L}_{\mathrm{cons}}$):** Define $d_{\max}(a, b) = \max(\|a - b\|_2,\, q_\psi(a, b))$. Sample off-manifold perturbations $\delta \sim \mathcal{N}(0, \sigma^2 I)$ with $\sigma \sim \mathcal{U}(0.15, 1.5)$ around intra-episode anchors $z_t$ and penalize downward cost drift:
   $$\mathcal{L}_{\mathrm{cons}} = w_{\mathrm{cons}}\,\mathbb{E}\!\left[\left(\frac{\mathrm{ReLU}\!\left(d_{\max}(z_t, z_{t+k})_{\mathrm{sg}} - d_{\max}(z_t + \delta, z_{t+k})\right)}{m_1}\right)^2\right], \qquad w_{\mathrm{cons}} = 2.0$$
   with total objective $\mathcal{L} = \mathcal{L}_{\mathrm{push}} + \lambda\,(\mathcal{L}_{\mathrm{trans}} - \epsilon_{\mathrm{dual}}) + \mathcal{L}_{\mathrm{cons}}$. Notice $r_{\mathrm{knn90}}$ is never needed during training and enters only at inference in $d_{\mathrm{CQ}}$.

---

## 5. Experimental Setup

- **Environments & Splits:** `TwoRoom` (`h=25`, `h=50`, `OOD` with randomized `agent.position`, `target.position`, `door.position`), `Push-T` (`h=25`, `h=50`), and `OGBench-Cube` (`h=25`, `h=50`). Each evaluation runs 50 episodes under the **immutable `eval/` harness** (`plan_config`: `horizon=5`, `receding_horizon=5`, `action_block=5`; CEM `num_samples=300`, `n_steps=30`, `topk=30`, `var_scale=1.0`).
- **Compute-Matched Baselines:** Upstream `LeWM-L2` (`18,034,478` / `18,034,628` params), undirected `NGC` (latent mutual $k$-NN geodesic graph, `18,034,478` / `18,034,628` params with $k=10$ and $N=4{,}096$ frames using per-goal cached Dijkstra; note You et al., 2026 use $k=15$ with offline all-pairs shortest paths and $N_4$ attachment), and `Max-CQ-LeWM` (`18,406,320` / `18,406,470` params, zero graph). All 84 evaluation runs (`71` Phase 3 clean-git runs + `13` locked `seed=42` baselines) are recorded on a single `NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)` with `require_clean_git=True` (`dirty: false`) and schema-validated in `experiments/006_multiseed_max_cq/summary.json`.

---

## 6. Main 3-Seed Results (`seeds = 42, 43, 44`)

`Table 1` and `Figure 1` report 3-seed mean ± std planning success rates, terminal latent NN distances (to the training manifold), wall-clock runtimes, and peak VRAM.

**Table 1:** Three-seed (`42, 43, 44`) CEM planning success rates (`mean ± std`) and mean wall-clock runtimes across all seven non-floor splits.

| Split | `LeWM-L2` Success (Time) | `NGC` Success (Time) | **`Max-CQ-LeWM` Success (Time)** | Best Method |
|---|---|---|---|---|
| `TwoRoom h=25` | `0.853 ± 0.009` (`116.2s`) | **`1.000 ± 0.000`** (`102.1s`) | **`1.000 ± 0.000`** (`101.8s`) | **Tie (`NGC` / `Max-CQ`)** |
| `TwoRoom h=50`\* | `0.573 ± 0.068` (`197.2s`) | `0.993 ± 0.009` (`120.3s`) | **`1.000 ± 0.000`** (`116.1s`) | **`Max-CQ-LeWM`** |
| `TwoRoom OOD`\* | `0.307 ± 0.025` (`145.8s`) | `0.573 ± 0.025` (`140.5s`) | **`0.600 ± 0.000`** (`137.6s`) | **`Max-CQ-LeWM`** |
| `Push-T h=25` | **`0.900 ± 0.033`** (`113.0s`) | **`0.900 ± 0.059`** (`111.9s`) | `0.887 ± 0.057` (`111.3s`) | `LeWM-L2` / `NGC` |
| `Push-T h=50`\* | `0.447 ± 0.074` (`206.8s`) | `0.593 ± 0.074` (`194.1s`) | **`0.613 ± 0.068`** (`180.1s`) | **`Max-CQ-LeWM`** |
| `OGBench-Cube h=25` | `0.680 ± 0.082` (`160.5s`) | **`0.767 ± 0.025`** (`155.6s`) | `0.760 ± 0.075` (`154.2s`) | `NGC` (`+0.007`) |
| `OGBench-Cube h=50`\* | `0.547 ± 0.111` (`219.9s`) | `0.647 ± 0.041` (`204.1s`) | **`0.660 ± 0.082`** (`198.8s`) | **`Max-CQ-LeWM`** |
| **7-Split Macro Mean** | `0.615` | `0.782` | **`0.789`** | **`Max-CQ-LeWM` (`+17.3 pp` vs L2)** |
| **4 Hard Splits\* Mean** | `0.468` | `0.702` | **`0.718`** | **`Max-CQ-LeWM` (wins 4/4)** |

\*Hard splits comprise long-horizon `h=50` stress tests and `TwoRoom OOD`.

![Compute-Matched Multi-Seed Planning Benchmark](figs/fig1_main_benchmark.png)
*Figure 1: Three-seed (`42, 43, 44`) CEM planning success rates across all seven benchmark splits. `Max-CQ-LeWM` matches `NGC` at short horizons without any graph (`1.000` on `TwoRoom h=25`, `0.887` vs `0.900` on `Push-T h=25`, `0.760` vs `0.767` on `Cube h=25`), wins all **4/4 hard splits** (`TwoRoom h=50`: `1.000`, `TwoRoom OOD`: `0.600`, `Push-T h=50`: `0.613`, `Cube h=50`: `0.660`), and achieves lower wall-clock time on every split.*

Key observations from `summary.json`:
- **Consistent Hard-Split Advantage Without Graphs:** On `TwoRoom OOD` (`door.position` shifts), `Max-CQ-LeWM` achieves `0.600 ± 0.000` across all 3 seeds (zero variance) vs `0.573 ± 0.025` for `NGC` and `0.307 ± 0.025` for `LeWM-L2`. On `OGBench-Cube h=50`, `Max-CQ-LeWM` achieves `0.660 ± 0.082` (`terminal_nn_dist = 8.368 < NGC 8.386 < LeWM 9.147`).
- **Peak VRAM Parity:** `Max-CQ-LeWM` uses `1,796.8 MB` across all three environments (`TwoRoom`/`Push-T`: `1,796.80 MB`; `Cube`: `1,796.83 MB`), essentially identical to `LeWM-L2` (`1,795.3 MB`) and slightly below `NGC` (`1,799.3 MB`).

---

## 7. OFAT Ablations & Mechanistic Audit

To isolate which ingredients of `Max-CQ-LeWM` drive planning accuracy, asymmetry, and optimization stability, we evaluated four 3-seed **one-factor-at-a-time (OFAT)** ablations (`experiments/006_multiseed_max_cq/summary.json`) alongside a deterministic perturbation & asymmetry audit over 2,048 validation pairs and 100 start–goal perturbation pairs × 1,000 Gaussian samples (`experiments/006_multiseed_max_cq/perturbation_audit.json`, `Figure 2`).

**Table 2:** Three-seed OFAT ablations (`Push-T h=50`) alongside directional asymmetry and worst-case off-manifold perturbation ratios.

| Variant | `Push-T h=50` Success | `asym_q` ($\mathrm{rev}/\mathrm{fwd}$) | `n0.5` `d_min_ratio` (`frac < 0.95`) | `n1.0` `d_min_ratio` |
|---|---|---|---|---|
| **Full `Max-CQ-LeWM`** | `0.613 ± 0.068` (`180.1s`) | **`1.968 ± 0.029`** | `0.912 ± 0.052` (`0.010`) | **`1.077 ± 0.024`** |
| `ablat_sym` (`--symmetrize`) | `0.627 ± 0.050` (`180.1s`) | `1.000 ± 0.000` | `0.828 ± 0.015` (`0.157`) | `0.974 ± 0.003` |
| `ablat_nohn` (`--no-hard-negatives`) | `0.613 ± 0.034` (`180.5s`) | `1.475 ± 0.017` | `0.935 ± 0.025` (`0.007`) | `1.030 ± 0.029` |
| `ablat_nolb` (`r_local = 0.0`) | `0.600 ± 0.043` (`191.0s`) | — | — | — |
| `ablat_nocons` (`w_cons = 0.0`) | `0.593 ± 0.052` (`183.5s`) | `2.071 ± 0.022` | **`0.539 ± 0.033`** (**`0.823`**) | **`0.507 ± 0.004`** |

Additional `ablat_nolb` (`r_local = 0.0`) 3-seed splits confirm local-ball importance: dropping $r_{\mathrm{knn90}}$ degrades `Push-T h=25` (`0.887 -> 0.860 ± 0.028`), slows `Push-T h=50` (`180.1s -> 191.0s`), and drops `TwoRoom h=50` (`1.000 -> 0.993 ± 0.009`) while yielding `0.607 ± 0.025` on `TwoRoom OOD`.

![OFAT Ablations and Off-Manifold Perturbation Robustness](figs/fig2_ofat_and_robustness.png)
*Figure 2: (a) 3-seed OFAT ablations on `Push-T h=50`. (b) Worst-case off-manifold adversarial perturbation ratio across 100 validation pairs × 1,000 samples. Removing $\mathcal{L}_{\mathrm{cons}}$ triggers severe off-manifold collapse (`min_ratio = 0.539` at $\sigma=0.5$, `82.3%` of pairs dropping below `0.95`), whereas Full `Max-CQ` keeps `99.0%` of pairs safe (`d_p05_ratio = 1.006`, `d_median_ratio = 1.138`).*

### Honest Mechanistic Conclusion from OFAT Ablations
A naive hypothesis would attribute `Max-CQ-LeWM`'s entire `Push-T h=50` gain over `LeWM-L2` (`0.447 -> 0.613`) to directional asymmetry alone. Our OFAT data falsifies that strong claim and clarifies the true mechanism:
- On **5-step receding-horizon Push-T CEM**, `ablat_sym` (`0.627 ± 0.050`) and `ablat_nohn` (`0.613 ± 0.034`) perform within 1-seed noise of Full `Max-CQ` (`0.613 ± 0.068`). Because CEM only rolls out 5 steps forward toward a nearby subgoal or final state ($h_{\mathrm{roll}}=5$) and re-plans every step, local metric unfolding dominates short-step action ranking.
- Instead, the causal drivers established by the ablations are:
  1. **Conservative Off-Manifold Monotonicity ($\mathcal{L}_{\mathrm{cons}}$):** Without $\mathcal{L}_{\mathrm{cons}}$, `82.3%` of $\sigma=0.5$ perturbations lower predicted distance by `>5%` (ratio `< 0.95`, `min_ratio = 0.539`), hurting `Push-T h=50` (`0.593`). With $\mathcal{L}_{\mathrm{cons}}=2.0$ + SN-IQE, the 3-seed mean `d_p05_ratio` at $\sigma=0.5$ reaches `1.006 ± 0.008` (`99.0%` of pairs `>= 0.95`; single seeds `0.998–1.016`), whereas small perturbations inside the local ball and below the training $\sigma \ge 0.15$ range ($\sigma=0.1$) remain gentler (`d_p05_ratio = 0.919 ± 0.002`). Notably, Full asymmetric `Max-CQ` is also markedly more perturbation-stable at $\sigma=0.5$ than `ablat_sym` (`1.0%` vs `15.7%` pairs `< 0.95`).
  2. **Graph-Free Local Euclidean Ball ($r_{\mathrm{knn90}}$):** Protects local precision (`Push-T h=25`: `0.887` vs `0.860`) and avoids unnecessary head curvature inside local neighborhoods (`Push-T h=50` runtime `180.1s` vs `191.0s`).
  3. **Mixture Hard Negatives:** Doubles directional asymmetry separation (`asym_q`: `1.475 -> 1.968`) for asymmetric dynamics (`Push-T`) while remaining neutral on symmetric (`TwoRoom` `asym_q = 1.039`) and block-pushing (`Cube` `asym_q = 1.002`) manifolds.

---

## 8. Test-Time Compute & Memory Scaling ($O(1)$ vs $O(M)$)

To quantify test-time deployment scaling beyond $M=4{,}096$, `scripts/bench_criterion_scaling.py` benchmarked per-call criterion latency (`B=1, S=300, T=5, D=192`) and extra state memory on RTX 5060 Ti across support bank sizes $M \in \{1{,}024,\, 4{,}096,\, 16{,}384,\, 65{,}536\}$ (`experiments/006_multiseed_max_cq/scaling_benchmark.json`, `Figure 3`).

**Table 3:** Per-call criterion latency (`ms`) and extra state memory (`MB`) vs offline support bank size $M$ (`B=1, S=300, T=5, D=192`).

| Criterion | $M = 1{,}024$ | $M = 4{,}096$ | $M = 16{,}384$ | $M = 65{,}536$ | Extra RAM ($M=65{,}536$) |
|---|---|---|---|---|---|
| `LeWM-L2` | `0.024 ms` | `0.024 ms` | `0.024 ms` | `0.024 ms` | `0.000 MB` |
| **`Max-CQ-LeWM` ($O(1)$)** | **`0.654 ms`** | **`0.654 ms`** | **`0.654 ms`** | **`0.654 ms`** | **`1.418 MB`** |
| `NGC (Cached)` | `0.180 ms` | `0.446 ms` | `0.789 ms` | `4.219 ms` (**6.45× slower**) | `57.326 MB` (**40.4× larger**) |
| `NGC (Cold Dijkstra)` | `1.842 ms` | `6.568 ms` | `28.930 ms` | **`140.263 ms` (214× slower)** | `57.326 MB` (**40.4× larger**) |

![Criterion Latency and Memory Scaling](figs/fig3_criterion_scaling.png)
*Figure 3: Log-log scaling of criterion latency and extra state memory on RTX 5060 Ti. While `NGC` scales linearly/superlinearly with offline bank size $M$, `Max-CQ-LeWM` remains strictly constant ($O(1)$).*

---

## 9. Documented Negative Results & Dead Ends

Preserving failed experiments clarifies why simpler or seemingly intuitive remedies fail (`Table 4` & `Figure 4a`):

**Table 4:** Documented Phase 2 negative results and failure modes pruned under pre-registered gates (`experiments/`).

| Experiment | Method Tested | Key Result (`Push-T`) | Root-Cause Failure Mode |
|---|---|---|---|
| `Exp 003` (`DPG-LeWM`) | Predictor-filtered directed k-NN graph ($N=4{,}096$, `92.4%` edge rejection) | `h=50`: `0.52` | **Graph Shattering:** Rejecting cross-contact edges fragments the graph into `3,374` SCCs (`79` weak comps), collapsing to fallback L2. |
| `Exp 004` (`Q-LeWM v1`) | Unconstrained IQE + QRL dual (`Spearman=0.912` logged in `experiments/004b_cq_lewm/hypothesis.md`) | `h=25`: `0.66`, `h=50`: `0.28` | **CEM Adversarial Exploitation:** Off-manifold $\sigma=0.5$ noise drops $q$ by `-58%` (`8.06 -> 3.38`), driving rollouts off-manifold (`nn=9.778`). |
| `Exp 004b` (`CQ-LeWM`) | Additive `L2 + q` with `0.05 * l2_1` bound & SN + $\mathcal{L}_{\mathrm{cons}}$ | `h=25`: `0.80`, `h=50`: `0.60` | **Triangle Inequality Cap:** `q_1 <= 0.05 * l2_1` mathematically caps multi-step $q_k \le 0.05\,\mathrm{arc}_k$; additive $q$ perturbs `h=25`. |
| `Exp 004d` (`MAQ-LeWM`) | `Max-CQ` + auxiliary spectral-norm `ManifoldEnergyHead` (`m_head`) | `h=25`: `0.96`, `h=50`: `0.62` (`nn=9.205`) | Auxiliary `m_head` failed to improve over the local-ball `Max-CQ` screen (`0.98 / 0.66` in `experiments/004c_max_cq_lewm/pusht_r10_h{25,50}/metrics.json`). |
| `Exp 005 / 005b` (`RC-LeWM`) | Autoregressive rollout + minor-axis predictor fine-tuning (`+0` params) | `v1`: `0.72 / 0.26`; `v2`: `0.88 / 0.40` | **MSE-vs-CEM Paradox (`Figure 4a`):** `v2` cuts open-loop 5-step rollout MSE by **`-30.7%`** (`0.0509 -> 0.0353`), yet smooths conditional expectations, dulling CEM action sensitivity (`nn: 9.256 -> 9.616`). |

---

## 10. Limitations & Reproducibility

1. **Seed Variance on Contact-Rich Manipulation:** `Push-T h=50` (`±0.068`) and `OGBench-Cube h=50` (`±0.082`) exhibit non-trivial 3-seed variance (`50` eval episodes per seed), so single-split improvements over `NGC` (`+0.7 pp` on `TwoRoom h=50` and aggregate 7-split mean, `+1.3` to `+2.7 pp` on `Cube h=50`, `Push-T h=50`, and `TwoRoom OOD`) lie within 3-seed overlap even though `Max-CQ-LeWM` leads on 4/4 hard splits and consistently beats `LeWM-L2` (`+16.7 pp` `Push-T h=50`, `+11.3 pp` `Cube h=50`) without using a graph.
2. **Offline Data Coverage Asymmetry & Trilemma Scope:** Under test-time compute-matched comparison with `N = 4,096` graph nodes, `Max-CQ-LeWM` trains `q_psi` across all available offline `.h5` trajectories (`--max-episodes 0`), and `eval_mode == "dataset"` samples initial/goal states from the same `.h5` files (unlike `TwoRoom OOD`, which evaluates newly generated geometric layouts). Evaluating `NGC` at larger graph sizes ($N \ge 16{,}384$) and strictly held-out manipulation episodes remains important follow-up work. Moreover, while `Max-CQ-LeWM` resolves manifold folding and `TwoRoom` geometric layout OOD without a graph, visual texture OOD (`Push-T OOD = 0.00` for both `LeWM-L2` and `NGC`) and short-horizon asymmetry remain open.
3. **Visual-Shift Encoder Floor:** When appearance/texture variations collapse the frozen pixel encoder (`Push-T OOD = 0.00` for both `LeWM-L2` and `NGC`), post-hoc planning metrics cannot recover invariant goals; solving visual OOD manipulation requires representation-level regularization during world-model training (Liu et al., 2026; Thil et al., 2026; Ren et al., 2026).
4. **Short-Horizon Planner Coupling:** `eval/` fixes `horizon=5` receding-horizon CEM. Testing longer planning lookaheads ($H \ge 15$) or one-shot open-loop trajectory optimization where asymmetric detours matter most remains open.
5. **Reproducibility:** Every figure (`scripts/generate_paper_figures.py`), perturbation check (`scripts/audit_perturbation_robustness.py`), scaling curve (`scripts/bench_criterion_scaling.py`), head training recipe (`scripts/train_phase3_heads.sh`), and checkpoint evaluation (`experiments/006_multiseed_max_cq/configs/*.yaml`) is seed-pinned and reproducible on clean git commits (`dirty: false`, staged under `release/`): clean-tree re-execution reproduced `TwoRoom OOD s42` bit-identically (`0.60`, `terminal_nn_dist=7.4171`) and `Push-T h50 s42` within `±1/50` episode GPU nondeterminism (`0.62` vs archived `0.64`). Note that while `ablat_*` OFAT checkpoints (`--local-ball-radius -1`) record full float64 `r_knn90` values in `config.json`, `exp006_max_cq_{tworoom,pusht}_s42` store 4-decimal rounded values (`7.5429`, `11.5207`) and symlink `Exp 004c` trained weights (mathematically valid since `r_knn90` is unused during `is_max_cq` training).

---

## References

1. Liu, C., Suo, F., Jin, Y., Ping, Z., Iwasawa, Y., Matsuo, Y., & Zhu, Y. (2026). Temporally Centered SIGReg Improves LeWorldModel Representations for Robot Policy Learning. *arXiv preprint arXiv:2607.26924*. https://arxiv.org/abs/2607.26924
2. Maes, L., Le Lidec, Q., Scieur, D., LeCun, Y., & Balestriero, R. (2026). LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels. *arXiv preprint arXiv:2603.19312*. https://arxiv.org/abs/2603.19312
3. Ren, M., Wang, Y., Hoang, C., Kuang, Y., & LeCun, Y. (2026). The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps. *arXiv preprint arXiv:2611.35007*. https://arxiv.org/abs/2611.35007
4. Sobal, V., Zhang, W., Cho, K., Balestriero, R., Rudner, T. G. J., & LeCun, Y. (2025). Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models. *Advances in Neural Information Processing Systems (NeurIPS)*, 49126–49162 (*arXiv preprint arXiv:2502.14819*). https://doi.org/10.52202/085713-1465
5. Thil, L., Read, J., Kaddah, R., & Doquet, G. (2026). Subspace-Decomposed JEPAs: Disentangling Progression and Content in Latent World Models. *arXiv preprint arXiv:2605.31111*. https://arxiv.org/abs/2605.31111
6. Wang, T., & Isola, P. (2022). Improved Representation of Asymmetrical Distances with Interval Quasimetric Embeddings. *NeurIPS NeurReps Workshop Proceedings Track* (*arXiv preprint arXiv:2211.15120*). https://arxiv.org/abs/2211.15120
7. Wang, T., Torralba, A., Isola, P., & Zhang, A. (2023). Optimal Goal-Reaching Reinforcement Learning via Quasimetric Learning. *International Conference on Machine Learning (ICML)* (*arXiv preprint arXiv:2304.01203*). https://arxiv.org/abs/2304.01203
8. You, Z., Tao, L., Xu, S., Wang, Y., & Xu, C. (2026). Latent World Models Should Plan with Distances Along the Latent Manifold. *arXiv preprint arXiv:2610.25013*. https://arxiv.org/abs/2610.25013
9. Zhou, G., Pan, H., LeCun, Y., & Pinto, L. (2025). DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning. *International Conference on Machine Learning (ICML)* (*arXiv preprint arXiv:2411.04983*). https://arxiv.org/abs/2411.04983
