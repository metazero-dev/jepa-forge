"""Train Zero-Graph IQE Quasimetric Head (Q-LeWM) purely from offline frozen-encoder pixels."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import argparse
import json
from pathlib import Path
import time

import numpy as np
import scipy.stats as st
import stable_worldmodel as swm
import torch
import torch.nn.functional as F

from jepa_forge.models.q_lewm import QLeWM


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _load_or_build_latent_cache(
    *,
    base_ckpt: Path,
    h5_path: Path,
    cache_path: Path,
    frameskip: int,
    max_episodes: int,
    seed: int,
    device: str,
) -> dict[str, torch.Tensor]:
    del seed  # contiguous episode prefix ensures sequential chunk-aligned HDF5 reads
    if cache_path.exists():
        print(f"[train_q_lewm] Loading cached offline latents from {cache_path}")
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = swm.wm.utils.load_pretrained(base_ckpt.name, cache_dir=str(base_ckpt.parent.parent))
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    mdtype = next(model.parameters()).dtype

    # Zero state/proprio/reward access: open HDF5 purely for pixel trajectories + episode bounds.
    dataset = swm.data.HDF5Dataset(path=str(h5_path), keys_to_cache=[])
    dataset._open()
    h5_pix = dataset.h5_file["pixels"]

    n_eps_total = len(dataset.lengths)
    take_eps = n_eps_total if max_episodes <= 0 else min(int(max_episodes), n_eps_total)

    # Determine contiguous prefix row range and exact stride-frameskip global indices per episode.
    ep_starts: list[int] = []
    ep_lens: list[int] = []
    keep_global_indices: list[np.ndarray] = []
    cursor = 0
    max_row_needed = 0
    for ep_i in range(take_eps):
        off = int(dataset.offsets[ep_i])
        ep_len = int(dataset.lengths[ep_i])
        if ep_len < frameskip + 1:
            continue
        rel_steps = np.arange(0, ep_len, frameskip, dtype=np.int64)
        if len(rel_steps) < 2:
            continue
        g_idx = off + rel_steps
        keep_global_indices.append(g_idx)
        ep_starts.append(cursor)
        ep_lens.append(len(g_idx))
        cursor += len(g_idx)
        max_row_needed = max(max_row_needed, int(g_idx[-1]) + 1)

    all_keep_idx = np.concatenate(keep_global_indices, axis=0)
    assert np.all(all_keep_idx[:-1] < all_keep_idx[1:]), "Expected strictly increasing episode row indices."

    print(
        f"[train_q_lewm] Encoding {len(ep_lens)} contiguous episodes ({len(all_keep_idx)} stride-{frameskip} frames "
        f"across rows [0, {max_row_needed})) from {h5_path.name}...",
        flush=True,
    )

    mean_t = torch.tensor(_IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(_IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    all_latents: list[torch.Tensor] = []
    slab_rows = 4000  # chunk-aligned with HDF5 chunks=(100, 224, 224, 3)
    encode_bs = 256
    ptr = 0
    n_keep = len(all_keep_idx)

    for slab_start in range(0, max_row_needed, slab_rows):
        slab_end = min(max_row_needed, slab_start + slab_rows)
        end_ptr = int(np.searchsorted(all_keep_idx, slab_end, side="left"))
        if end_ptr <= ptr:
            continue
        raw_slab = h5_pix[slab_start:slab_end]
        local_idx = all_keep_idx[ptr:end_ptr] - slab_start
        selected = np.ascontiguousarray(raw_slab[local_idx])
        ptr = end_ptr

        t_slab = torch.from_numpy(selected)
        if t_slab.ndim == 4 and t_slab.shape[-1] in (1, 3) and t_slab.shape[1] not in (1, 3):
            t_slab = t_slab.permute(0, 3, 1, 2)

        for b0 in range(0, len(t_slab), encode_bs):
            chunk = t_slab[b0 : b0 + encode_bs].to(device=device, dtype=torch.float32).div_(255.0)
            if chunk.shape[-2] != 224 or chunk.shape[-1] != 224:
                chunk = F.interpolate(chunk, size=(224, 224), mode="bilinear", align_corners=False)
            chunk = (chunk - mean_t) / std_t
            with torch.inference_mode():
                emb = model.encode({"pixels": chunk.to(dtype=mdtype).unsqueeze(1)})["emb"][:, 0]
            all_latents.append(emb.detach().float().cpu())

        if (slab_end % 80000) < slab_rows or ptr == n_keep:
            print(f"  encoded {ptr}/{n_keep} stride-{frameskip} frames ({time.perf_counter() - t0:.1f}s)...", flush=True)

    latents_t = torch.cat(all_latents, dim=0).contiguous()
    assert latents_t.shape[0] == cursor
    payload = {
        "latents": latents_t,
        "ep_starts": torch.tensor(ep_starts, dtype=torch.int64),
        "ep_lens": torch.tensor(ep_lens, dtype=torch.int64),
    }
    torch.save(payload, cache_path)
    print(
        f"[train_q_lewm] Cached {tuple(latents_t.shape)} across {len(ep_lens)} episodes "
        f"in {time.perf_counter() - t0:.1f}s -> {cache_path}",
        flush=True,
    )
    return payload


def _sample_intra_pairs(
    ep_starts: torch.Tensor,
    ep_lens: torch.Tensor,
    ep_pool: torch.Tensor,
    batch_size: int,
    max_k: int,
    fixed_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ep_pick = ep_pool[torch.randint(0, len(ep_pool), (batch_size,), device=ep_pool.device)]
    starts = ep_starts[ep_pick]
    lens = ep_lens[ep_pick]
    if fixed_k is not None:
        k = torch.full((batch_size,), fixed_k, device=ep_pool.device, dtype=torch.int64)
        k = torch.minimum(k, lens - 1)
    else:
        max_avail = torch.clamp(lens - 1, min=1, max=max_k)
        k = (torch.rand((batch_size,), device=ep_pool.device) * max_avail.float()).long().clamp_min(1)
    max_t = (lens - 1 - k).clamp_min(0)
    t0 = (torch.rand((batch_size,), device=ep_pool.device) * (max_t + 1).float()).long()
    idx_a = starts + t0
    idx_b = idx_a + k
    return idx_a, idx_b, k.float()


def main() -> int:
    parser = argparse.ArgumentParser(description="Train zero-graph IQE head for Q-LeWM.")
    parser.add_argument("--base-ckpt", default="checkpoints/lewm-pusht")
    parser.add_argument("--h5-path", default="data/pusht_expert_train.h5")
    parser.add_argument("--cache-path", default="data/cache/pusht_latents_s5.pt")
    parser.add_argument("--out-dir", default="checkpoints/exp004_q_lewm_pusht")
    parser.add_argument("--frameskip", type=int, default=5)
    parser.add_argument("--max-episodes", type=int, default=6000)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-k", type=int, default=12)
    parser.add_argument("--beta-push", type=float, default=12.0)
    parser.add_argument("--dual-eps", type=float, default=0.02)
    parser.add_argument("--dual-lr", type=float, default=0.05)
    parser.add_argument("--calib-weight", type=float, default=0.10)
    parser.add_argument("--jitter-std", type=float, default=0.08)
    parser.add_argument("--l2-blend", type=float, default=0.05)
    parser.add_argument("--mode", choices=["steps", "residual_cq", "max_cq"], default="steps")
    parser.add_argument("--cons-weight", type=float, default=2.0)
    parser.add_argument("--local-ball-radius", type=float, default=0.0)
    parser.add_argument("--q-weight", type=float, default=1.0)
    parser.add_argument("--step-feasibility-weight", type=float, default=0.0)
    parser.add_argument("--symmetrize", action="store_true")
    parser.add_argument("--no-hard-negatives", action="store_true")
    parser.add_argument("--use-manifold-energy", action="store_true")
    parser.add_argument("--energy-weight", type=float, default=1.0)
    parser.add_argument("--energy-steps", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    repo_root = Path(__file__).resolve().parents[1]
    base_ckpt = (repo_root / args.base_ckpt).resolve()
    h5_path = (repo_root / args.h5_path).resolve()
    cache_path = (repo_root / args.cache_path).resolve()
    out_dir = (repo_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cache = _load_or_build_latent_cache(
        base_ckpt=base_ckpt,
        h5_path=h5_path,
        cache_path=cache_path,
        frameskip=args.frameskip,
        max_episodes=args.max_episodes,
        seed=1337,
        device=device,
    )
    latents = cache["latents"].to(device=device)
    ep_starts = cache["ep_starts"].to(device=device)
    ep_lens = cache["ep_lens"].to(device=device)

    n_eps = len(ep_lens)
    perm = torch.randperm(n_eps, generator=torch.Generator().manual_seed(args.seed))
    n_val = max(100, int(0.05 * n_eps))
    val_eps = perm[:n_val].to(device=device)
    train_eps = perm[n_val:].to(device=device)

    # Filter episodes of length >= 2 for 1-step & multi-step sampling
    train_eps = train_eps[ep_lens[train_eps] >= 2]
    val_eps = val_eps[ep_lens[val_eps] >= 4]

    is_cq = args.mode == "residual_cq"
    is_max_cq = args.mode == "max_cq"
    use_sn = is_cq or is_max_cq
    base_cfg = json.loads((base_ckpt / "config.json").read_text(encoding="utf-8"))
    q_cfg = dict(base_cfg)
    q_cfg["_target_"] = "jepa_forge.models.q_lewm.QLeWM"
    q_cfg["iqe_latent_dim"] = int(latents.shape[1])
    q_cfg["iqe_hidden_dim"] = 384
    q_cfg["iqe_num_components"] = 32
    q_cfg["iqe_group_size"] = 8
    q_cfg["l2_blend"] = 0.0 if use_sn else float(args.l2_blend)
    q_cfg["use_quasimetric"] = True
    q_cfg["use_spectral_norm"] = use_sn
    q_cfg["residual_l2"] = is_cq
    q_cfg["combine_mode"] = "max_l2" if is_max_cq else "legacy"
    q_cfg["local_ball_radius"] = float(args.local_ball_radius)
    q_cfg["q_weight"] = float(args.q_weight)
    q_cfg["step_feasibility_weight"] = float(args.step_feasibility_weight)
    q_cfg["symmetrize_iqe"] = bool(args.symmetrize)
    q_cfg["use_manifold_energy"] = bool(args.use_manifold_energy)
    if args.use_manifold_energy:
        q_cfg["energy_hidden_dim"] = 256
        q_cfg["energy_weight"] = float(args.energy_weight)

    base_model = swm.wm.utils.load_pretrained(base_ckpt.name, cache_dir=str(base_ckpt.parent.parent))
    q_model = QLeWM(
        encoder=base_model.encoder,
        predictor=base_model.predictor,
        action_encoder=base_model.action_encoder,
        projector=base_model.projector,
        pred_proj=base_model.pred_proj,
        iqe_latent_dim=q_cfg["iqe_latent_dim"],
        iqe_hidden_dim=q_cfg["iqe_hidden_dim"],
        iqe_num_components=q_cfg["iqe_num_components"],
        iqe_group_size=q_cfg["iqe_group_size"],
        l2_blend=q_cfg["l2_blend"],
        use_quasimetric=True,
        use_spectral_norm=use_sn,
        residual_l2=is_cq,
        local_ball_radius=q_cfg["local_ball_radius"],
        q_weight=q_cfg["q_weight"],
        combine_mode=q_cfg["combine_mode"],
        use_manifold_energy=bool(args.use_manifold_energy),
        energy_hidden_dim=256,
        energy_weight=float(args.energy_weight) if args.use_manifold_energy else 0.0,
        step_feasibility_weight=q_cfg["step_feasibility_weight"],
        symmetrize_iqe=bool(args.symmetrize),
    ).to(device)
    q_model.requires_grad_(False)
    q_model.q_head.requires_grad_(True)
    q_head = q_model.q_head

    total_params = sum(p.numel() for p in q_model.parameters())
    head_params = sum(p.numel() for p in q_head.parameters())
    energy_params = sum(p.numel() for p in q_model.m_head.parameters()) if q_model.m_head is not None else 0
    print(
        f"[train_q_lewm:{args.mode}] total_params={total_params:,}, q_head_params={head_params:,}, "
        f"m_head_params={energy_params:,} ({100.0 * (head_params + energy_params) / (total_params - head_params - energy_params):.2f}% overhead)",
        flush=True,
    )

    cum_raw = torch.zeros(latents.shape[0], device=device, dtype=torch.float32)
    cum_raw[1:] = torch.cumsum(torch.linalg.norm(latents[1:] - latents[:-1], dim=-1), dim=0)
    s1_a, s1_b, _ = _sample_intra_pairs(ep_starts, ep_lens, train_eps, 10000, 1, fixed_k=1)
    mean_step_l2 = float(torch.median(torch.linalg.norm(latents[s1_b] - latents[s1_a], dim=-1)).clamp_min(1e-4).item())
    if float(args.local_ball_radius) < 0.0:
        with torch.inference_mode():
            n_sub = min(4096, len(latents))
            sub_perm = torch.randperm(
                len(latents), generator=torch.Generator().manual_seed(args.seed)
            )[:n_sub]
            sub = latents[sub_perm.to(device=device)].float()
            dmat = torch.cdist(sub, sub)
            dmat.fill_diagonal_(1e6)
            knn_vals = torch.topk(dmat, k=min(10, n_sub - 1), dim=1, largest=False).values
            resolved_r_local = float(torch.quantile(knn_vals.reshape(-1), 0.90).item())
    else:
        resolved_r_local = float(args.local_ball_radius)
    q_cfg["local_ball_radius"] = resolved_r_local
    q_model.local_ball_radius = resolved_r_local
    beta_arc = float(args.beta_push) * mean_step_l2
    dual_eps = 0.01 if (use_sn and abs(args.dual_eps - 0.02) < 1e-12) else float(args.dual_eps)
    if use_sn or float(args.local_ball_radius) != 0.0:
        print(
            f"[train_q_lewm:{args.mode}] mean_step_l2={mean_step_l2:.4f}, resolved_r_local={resolved_r_local:.4f}, "
            f"beta_arc={beta_arc:.3f}, dual_eps={dual_eps}, step_feasibility_weight={q_cfg['step_feasibility_weight']}",
            flush=True,
        )

    optimizer = torch.optim.AdamW(q_head.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    # Dual Lagrange multiplier enforcing transition bound <= dual_eps
    log_lam = torch.tensor(np.log(20.0), device=device, dtype=torch.float32)
    n_total_frames = latents.shape[0]
    bs = int(args.batch_size)
    t_start = time.perf_counter()

    q_head.train()
    for step in range(1, args.steps + 1):
        # 1. Real 1-step forward pairs
        i1_a, i1_b, _ = _sample_intra_pairs(ep_starts, ep_lens, train_eps, bs, args.max_k, fixed_k=1)
        # 2. Multi-step intra-episode pairs k ~ Uniform{1..max_k}
        ik_a, ik_b, k_vals = _sample_intra_pairs(ep_starts, ep_lens, train_eps, bs, args.max_k, fixed_k=None)
        # 3. Cross-episode random pairs
        ir_a = torch.randint(0, n_total_frames, (bs,), device=device)
        ir_b = torch.randint(0, n_total_frames, (bs,), device=device)

        z1_a, z1_b = latents[i1_a], latents[i1_b]
        zk_a, zk_b = latents[ik_a], latents[ik_b]
        zr_a, zr_b = latents[ir_a], latents[ir_b]

        lam = torch.exp(log_lam).clamp(min=1.0, max=200.0)
        if is_max_cq:
            def _q(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                if args.symmetrize:
                    return 0.5 * (q_head(a, b) + q_head(b, a))
                return q_head(a, b)

            l2_1 = torch.linalg.norm(z1_b - z1_a, dim=-1)
            l2_k = torch.linalg.norm(zk_b - zk_a, dim=-1)
            arc_k = cum_raw[ik_b] - cum_raw[ik_a]

            q_1 = _q(z1_a, z1_b)
            q_k = _q(zk_a, zk_b)
            l_bound_1 = (F.relu(q_1 - l2_1) / mean_step_l2).pow(2).mean()
            l_bound_k = (F.relu(q_k - arc_k) / mean_step_l2).pow(2).mean()

            q_rand = _q(zr_a, zr_b)
            if args.no_hard_negatives:
                l_push = torch.exp(-q_rand / beta_arc).mean()
            else:
                n_hard = bs // 4
                pdist = torch.cdist(zr_a[:n_hard].float(), zr_b.float())
                pdist.masked_fill_(pdist < 1e-3, 1e6)
                hard_idx = pdist.argmin(dim=1)
                q_hard = _q(zr_a[:n_hard], zr_b[hard_idx])
                q_rev = _q(zk_b, zk_a)
                l_push = (
                    0.50 * torch.exp(-q_rand / beta_arc).mean()
                    + 0.25 * torch.exp(-q_hard / beta_arc).mean()
                    + 0.25 * torch.exp(-q_rev / beta_arc).mean()
                )

            sigma = torch.empty((bs, 1), device=device).uniform_(0.15, 1.5)
            zk_a_noisy = zk_a + sigma * torch.randn_like(zk_a)
            d_k = torch.maximum(l2_k, q_k)
            d_noisy = torch.maximum(
                torch.linalg.norm(zk_b - zk_a_noisy, dim=-1), _q(zk_a_noisy, zk_b)
            )
            l_cons = (F.relu(d_k.detach() - d_noisy) / mean_step_l2).pow(2).mean()

            loss = l_push + lam * ((l_bound_1 + 0.25 * l_bound_k) - dual_eps) + args.cons_weight * l_cons
        elif is_cq:
            l2_1 = torch.linalg.norm(z1_b - z1_a, dim=-1)
            l2_k = torch.linalg.norm(zk_b - zk_a, dim=-1)
            l2_r = torch.linalg.norm(zr_b - zr_a, dim=-1)
            arc_k = cum_raw[ik_b] - cum_raw[ik_a]

            q_1 = q_head(z1_a, z1_b)
            q_k = q_head(zk_a, zk_b)
            d_k = l2_k + q_k
            d_rand = l2_r + q_head(zr_a, zr_b)

            l_bound_1 = (F.relu(q_1 - 0.05 * l2_1) / mean_step_l2).pow(2).mean()
            l_bound_k = (F.relu(d_k - arc_k) / mean_step_l2).pow(2).mean()
            l_push = torch.exp(-d_rand / beta_arc).mean()

            sigma = torch.empty((bs, 1), device=device).uniform_(0.2, 1.5)
            zk_a_noisy = zk_a + sigma * torch.randn_like(zk_a)
            d_noisy = torch.linalg.norm(zk_b - zk_a_noisy, dim=-1) + q_head(zk_a_noisy, zk_b)
            l_cons = (F.relu(d_k.detach() - d_noisy) / mean_step_l2).pow(2).mean()

            loss = l_push + lam * ((l_bound_1 + 0.25 * l_bound_k) - dual_eps) + args.cons_weight * l_cons
        else:
            if args.jitter_std > 0.0:
                half = bs // 2
                z1_a = z1_a.clone()
                z1_b = z1_b.clone()
                zk_a = zk_a.clone()
                zk_b = zk_b.clone()
                z1_a[:half] = z1_a[:half] + args.jitter_std * torch.randn_like(z1_a[:half])
                z1_b[:half] = z1_b[:half] + args.jitter_std * torch.randn_like(z1_b[:half])
                zk_a[:half] = zk_a[:half] + args.jitter_std * torch.randn_like(zk_a[:half])
                zk_b[:half] = zk_b[:half] + args.jitter_std * torch.randn_like(zk_b[:half])

            q_1 = q_head(z1_a, z1_b)
            q_k = q_head(zk_a, zk_b)
            q_rand = q_head(zr_a, zr_b)

            l_bound_1 = F.relu(q_1 - 1.0).pow(2).mean()
            l_bound_k = F.relu(q_k - k_vals).pow(2).mean()
            l_trans = l_bound_1 + 0.25 * l_bound_k

            l_push = torch.exp(-q_rand / args.beta_push).mean()
            l_calib = (
                F.smooth_l1_loss(q_1, torch.ones_like(q_1))
                + F.smooth_l1_loss(q_k, k_vals)
            )
            loss = l_push + lam * (l_trans - dual_eps) + args.calib_weight * l_calib

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q_head.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            viol = float(l_bound_1.item() - dual_eps)
            log_lam = torch.clamp(log_lam + args.dual_lr * viol, min=0.0, max=np.log(200.0))

        if step % 4000 == 0 or step == args.steps:
            q_head.eval()
            with torch.inference_mode():
                vi_a, vi_b, vk = _sample_intra_pairs(
                    ep_starts, ep_lens, val_eps, 2048, max_k=min(15, args.max_k + 3), fixed_k=None
                )
                vd_fwd = q_model.distance(latents[vi_a], latents[vi_b]).cpu().numpy()
                vd_rev = q_model.distance(latents[vi_b], latents[vi_a]).cpu().numpy()
                vq_fwd = q_head(latents[vi_a], latents[vi_b]).cpu().numpy()
                vl2 = torch.linalg.norm(latents[vi_b] - latents[vi_a], dim=-1).cpu().numpy()
                vk_np = vk.cpu().numpy()
                rho = float(st.spearmanr(vd_fwd, vk_np).statistic)
                rho_q = float(st.spearmanr(vq_fwd, vk_np).statistic)
                v1_a, v1_b, _ = _sample_intra_pairs(ep_starts, ep_lens, val_eps, 1024, 1, fixed_k=1)
                vq1 = q_head(latents[v1_a], latents[v1_b]).cpu().numpy()
                vr_a = torch.randint(0, n_total_frames, (1024,), device=device)
                vr_b = torch.randint(0, n_total_frames, (1024,), device=device)
                vdr = q_model.distance(latents[vr_a], latents[vr_b]).cpu().numpy()
                detour_ratio = float(np.median(vq_fwd / np.clip(vl2, 1e-4, None)))
                q_gt_l2_frac = float((vq_fwd > vl2).mean())
            q_head.train()
            print(
                f"  [step {step:5d}/{args.steps}] lam={float(lam.item()):.1f} "
                f"q1_mean={vq1.mean():.3f} d_rand_med={np.median(vdr):.2f} "
                f"detour/l2={detour_ratio:.3f} q>l2={q_gt_l2_frac:.3f} Spearman(d,dt)={rho:.4f} Spearman(q,dt)={rho_q:.4f} "
                f"asym_rev/fwd={np.median(vd_rev / np.clip(vd_fwd, 1e-3, None)):.3f}",
                flush=True,
            )

    if use_sn:
        q_head.eval()
        with torch.inference_mode():
            long_val = val_eps[ep_lens[val_eps] >= 12][:10]
            if len(long_val) > 0:
                z0s = latents[ep_starts[long_val]]
                zgs = latents[ep_starts[long_val] + 10]
                base_d = q_model.distance(z0s, zgs).cpu().numpy()
                print(
                    f"[train_q_lewm:{args.mode}] Adversarial Perturbation Robustness Check (10 val eps, 1000 samples each):",
                    flush=True,
                )
                for ns in (0.0, 0.5, 1.0, 2.0):
                    ratios = []
                    for bi in range(len(long_val)):
                        zc = z0s[bi : bi + 1] + ns * torch.randn(1000, z0s.shape[1], device=device)
                        dc = q_model.distance(zc, zgs[bi : bi + 1].expand(1000, -1)).min().item()
                        ratios.append(dc / max(float(base_d[bi]), 1e-6))
                    print(f"  noise={ns:.1f}: min_ratio={min(ratios):.4f}, median_ratio={np.median(ratios):.4f}", flush=True)

    if args.use_manifold_energy and q_model.m_head is not None:
        q_head.requires_grad_(False)
        q_head.eval()
        m_head = q_model.m_head
        m_head.requires_grad_(True)
        m_head.train()

        ref_perm = torch.randperm(n_total_frames, generator=torch.Generator().manual_seed(args.seed))[:8192]
        ref_bank = latents[ref_perm.to(device=device)].float()

        with torch.inference_mode():
            r_probe = latents[torch.randint(0, n_total_frames, (2048,), device=device)].float()
            d_probe = torch.cdist(r_probe, ref_bank)
            d_probe.masked_fill_(d_probe < 1e-3, 1e6)
            r0_med = float(torch.median(d_probe.min(dim=1).values).item())

        print(f"[train_q_lewm:m_head] ref_bank={tuple(ref_bank.shape)}, r0_med={r0_med:.4f}", flush=True)
        m_opt = torch.optim.AdamW(m_head.parameters(), lr=1e-3, weight_decay=1e-4)
        m_sched = torch.optim.lr_scheduler.CosineAnnealingLR(m_opt, T_max=args.energy_steps, eta_min=1e-5)

        m_bs = 1024
        n_on = 340
        n_noise = 342
        n_interp = m_bs - n_on - n_noise
        for estep in range(1, args.energy_steps + 1):
            idx_on = torch.randint(0, n_total_frames, (n_on,), device=device)
            z_on = latents[idx_on].float()

            idx_ns = torch.randint(0, n_total_frames, (n_noise,), device=device)
            sig = torch.empty((n_noise, 1), device=device).uniform_(0.15, 2.5)
            z_noise = latents[idx_ns].float() + sig * torch.randn_like(latents[idx_ns].float())

            idx_ia = torch.randint(0, n_total_frames, (n_interp,), device=device)
            idx_ib = torch.randint(0, n_total_frames, (n_interp,), device=device)
            t_mix = torch.empty((n_interp, 1), device=device).uniform_(0.15, 0.85)
            z_interp = (1.0 - t_mix) * latents[idx_ia].float() + t_mix * latents[idx_ib].float()

            z_mix = torch.cat([z_on, z_noise, z_interp], dim=0)
            with torch.no_grad():
                d_all = torch.cdist(z_mix, ref_bank)
                d_all[:n_on].masked_fill_(d_all[:n_on] < 1e-3, 1e6)
                d_nn = d_all.min(dim=1).values
                target = F.relu(d_nn - r0_med).clone()

            pred_e = m_head(z_mix)
            m_loss = F.smooth_l1_loss(pred_e, target)
            m_opt.zero_grad(set_to_none=True)
            m_loss.backward()
            torch.nn.utils.clip_grad_norm_(m_head.parameters(), max_norm=5.0)
            m_opt.step()
            m_sched.step()

            if estep % 2000 == 0 or estep == args.energy_steps:
                m_head.eval()
                with torch.inference_mode():
                    vi = ep_starts[val_eps]
                    v_on = latents[vi[torch.randint(0, len(vi), (682,), device=device)]].float()
                    v_ns = v_on + torch.empty((682, 1), device=device).uniform_(0.15, 2.5) * torch.randn_like(v_on)
                    va = latents[torch.randint(0, n_total_frames, (684,), device=device)].float()
                    vb = latents[torch.randint(0, n_total_frames, (684,), device=device)].float()
                    vt = torch.empty((684, 1), device=device).uniform_(0.15, 0.85)
                    v_interp = (1.0 - vt) * va + vt * vb
                    v_batch = torch.cat([v_on, v_ns, v_interp], dim=0)
                    dv = torch.cdist(v_batch, ref_bank)
                    dv[:682].masked_fill_(dv[:682] < 1e-3, 1e6)
                    v_tgt = F.relu(dv.min(dim=1).values - r0_med)
                    v_pred = m_head(v_batch)
                    e_rho = float(st.spearmanr(v_pred.cpu().numpy(), v_tgt.cpu().numpy()).statistic)
                    e_on_med = float(v_pred[:682].median().item())
                    e_ns_med = float(v_pred[682:1364].median().item())
                    e_mix_med = float(v_pred[1364:].median().item())
                m_head.train()
                print(
                    f"  [m_head {estep:4d}/{args.energy_steps}] loss={float(m_loss.item()):.4f} "
                    f"e_on_med={e_on_med:.3f} e_noise_med={e_ns_med:.3f} e_mix_med={e_mix_med:.3f} "
                    f"Spearman(m_head,tgt)={e_rho:.4f}",
                    flush=True,
                )

    (out_dir / "config.json").write_text(json.dumps(q_cfg, indent=4) + "\n", encoding="utf-8")
    torch.save(q_model.state_dict(), out_dir / "weights.pt")
    print(f"[train_q_lewm] Saved Q-LeWM checkpoint to {out_dir} in {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
