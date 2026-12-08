#!/usr/bin/env bash
set -euo pipefail

# Exact CLI provenance for Phase 3 promoted Max-CQ-LeWM heads (seeds 42, 43, 44)
# and Push-T/TwoRoom OFAT ablation heads.
#
# Note on seed=42 provenance: because `local_ball_radius` is computed offline and
# is unused in `is_max_cq` training losses (`scripts/train_q_lewm.py`), the
# `exp006_max_cq_{tworoom,pusht,cube}_s42/weights.pt` weights are identical
# symlinks to `exp004c_max_cq_{tworoom,pusht,cube}/weights.pt`, while `r_knn90`
# is stored explicitly in each checkpoint's `config.json` and all 71 Phase 3
# evaluations ran cleanly under `require_clean_git=True`.

for spec in \
  "tworoom checkpoints/lewm-tworooms data/cache/tworoom_latents_full_s5.pt" \
  "pusht checkpoints/lewm-pusht data/cache/pusht_latents_full_s5.pt" \
  "cube checkpoints/lewm-cube data/cache/cube_latents_full_s5.pt"; do
  read -r env_key base_ckpt cache_path <<< "${spec}"
  for seed in 42 43 44; do
    uv run python scripts/train_q_lewm.py \
      --base-checkpoint "${base_ckpt}" \
      --cache-path "${cache_path}" \
      --output-checkpoint "checkpoints/exp006_max_cq_${env_key}_s${seed}" \
      --mode max_cq \
      --steps 25000 \
      --batch-size 1024 \
      --lr 3e-4 \
      --max-episodes 0 \
      --local-ball-radius -1 \
      --cons-weight 2.0 \
      --dual-eps 0.01 \
      --beta-push 12.0 \
      --seed "${seed}"
  done
done

# OFAT ablation heads (`seeds = 42, 43, 44`)
for seed in 42 43 44; do
  # 1. Symmetrized IQE (Push-T)
  uv run python scripts/train_q_lewm.py \
    --base-checkpoint checkpoints/lewm-pusht \
    --cache-path data/cache/pusht_latents_full_s5.pt \
    --output-checkpoint "checkpoints/exp006_ablat_sym_pusht_s${seed}" \
    --mode max_cq --steps 25000 --batch-size 1024 --lr 3e-4 --max-episodes 0 \
    --local-ball-radius -1 --cons-weight 2.0 --dual-eps 0.01 --beta-push 12.0 \
    --symmetrize --seed "${seed}"

  # 2. No Hard Negatives / Reversed Pairs (Push-T)
  uv run python scripts/train_q_lewm.py \
    --base-checkpoint checkpoints/lewm-pusht \
    --cache-path data/cache/pusht_latents_full_s5.pt \
    --output-checkpoint "checkpoints/exp006_ablat_nohn_pusht_s${seed}" \
    --mode max_cq --steps 25000 --batch-size 1024 --lr 3e-4 --max-episodes 0 \
    --local-ball-radius -1 --cons-weight 2.0 --dual-eps 0.01 --beta-push 12.0 \
    --no-hard-negatives --seed "${seed}"

  # 3. No Conservative Off-Manifold Regularizer (Push-T)
  uv run python scripts/train_q_lewm.py \
    --base-checkpoint checkpoints/lewm-pusht \
    --cache-path data/cache/pusht_latents_full_s5.pt \
    --output-checkpoint "checkpoints/exp006_ablat_nocons_pusht_s${seed}" \
    --mode max_cq --steps 25000 --batch-size 1024 --lr 3e-4 --max-episodes 0 \
    --local-ball-radius -1 --cons-weight 0.0 --dual-eps 0.01 --beta-push 12.0 \
    --seed "${seed}"
done
