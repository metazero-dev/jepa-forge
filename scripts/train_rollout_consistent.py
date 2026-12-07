"""Fine-tune LeWM predictor with multi-step autoregressive rollout consistency + worst-slice regularization (Exp 005)."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn import preprocessing
import stable_worldmodel as swm
import torch
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from train_q_lewm import _load_or_build_latent_cache  # noqa: E402


def _build_aligned_action_blocks(
    *,
    h5_path: Path,
    frameskip: int,
    max_episodes: int,
    num_latents: int,
    ep_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract normalized action blocks aligned 1-to-1 with cached stride-frameskip latents.

    Zero access to state/proprio/reward: reads ONLY the `action` column and episode bounds.
    """
    dataset = swm.data.HDF5Dataset(path=str(h5_path), keys_to_cache=["action"])
    act_col = dataset.get_col_data("action")
    valid_rows = act_col[~np.isnan(act_col).any(axis=1)]
    scaler = preprocessing.StandardScaler().fit(valid_rows)

    n_eps_total = len(dataset.lengths)
    take_eps = n_eps_total if max_episodes <= 0 else min(int(max_episodes), n_eps_total)
    act_dim = int(act_col.shape[1]) if act_col.ndim > 1 else 1
    block_dim = frameskip * act_dim

    blocks = np.zeros((num_latents, block_dim), dtype=np.float32)
    valid_mask = np.zeros((num_latents,), dtype=bool)
    cursor = 0
    kept_ep = 0

    for ep_i in range(take_eps):
        off = int(dataset.offsets[ep_i])
        ep_len = int(dataset.lengths[ep_i])
        if ep_len < frameskip + 1:
            continue
        rel_steps = np.arange(0, ep_len, frameskip, dtype=np.int64)
        n_s = len(rel_steps)
        if n_s < 2:
            continue
        assert int(ep_lens[kept_ep].item()) == n_s, (
            f"Episode length mismatch at kept_ep={kept_ep}: cached={int(ep_lens[kept_ep])} vs {n_s}"
        )
        for idx_s, rel_t in enumerate(rel_steps):
            if rel_t + frameskip <= ep_len:
                raw_blk = act_col[off + int(rel_t) : off + int(rel_t) + frameskip]
                if not np.isnan(raw_blk).any():
                    blocks[cursor + idx_s] = scaler.transform(raw_blk).reshape(-1)
                    valid_mask[cursor + idx_s] = True
        cursor += n_s
        kept_ep += 1

    assert cursor == num_latents, f"Expected {num_latents} aligned frames, got {cursor}"
    return torch.from_numpy(blocks), torch.from_numpy(valid_mask)


def _collect_valid_windows(
    ep_starts: torch.Tensor,
    ep_lens: torch.Tensor,
    ep_pool: torch.Tensor,
    valid_act_mask: torch.Tensor,
    total_len: int,
) -> torch.Tensor:
    """Return all start indices `s` such that frames `[s, s + total_len)` and their actions are valid."""
    valid_np = valid_act_mask.cpu().numpy()
    starts_out: list[int] = []
    num_acts_needed = total_len - 1
    for ep_i in ep_pool.cpu().tolist():
        st = int(ep_starts[ep_i].item())
        ln = int(ep_lens[ep_i].item())
        if ln < total_len:
            continue
        for local_s in range(0, ln - total_len + 1):
            g = st + local_s
            if valid_np[g : g + num_acts_needed].all():
                starts_out.append(g)
    if not starts_out:
        raise RuntimeError(f"No valid NaN-free windows of length {total_len} found.")
    return torch.tensor(starts_out, dtype=torch.int64)


@torch.inference_mode()
def _eval_open_loop_rollout(
    model: swm.wm.lewm.LeWM,
    latents: torch.Tensor,
    act_blocks: torch.Tensor,
    val_windows: torch.Tensor,
    hist: int,
    roll_steps: int,
    device: str,
    max_eval: int = 1024,
) -> dict[str, float | list[float]]:
    model.eval()
    mdtype = next(model.parameters()).dtype
    n_take = min(max_eval, len(val_windows))
    idx_pick = val_windows[:n_take].to(device=device)
    offsets = torch.arange(hist + roll_steps, device=device).unsqueeze(0)
    win_idx = idx_pick.unsqueeze(1) + offsets  # (N, H+R)

    emb_seq = latents[win_idx].to(device=device, dtype=mdtype)  # (N, H+R, D)
    act_seq = act_blocks[win_idx[:, :-1]].to(device=device, dtype=mdtype)  # (N, H+R-1, A)

    all_act_emb = model.action_encoder(act_seq)
    emb_list = list(emb_seq[:, :hist].unbind(dim=1))

    per_step_mse: list[float] = []
    for h in range(roll_steps):
        emb_win = torch.stack(emb_list[h : h + hist], dim=1)
        act_win = all_act_emb[:, h : h + hist]
        z_hat = model.predict(emb_win, act_win)[:, -1]
        emb_list.append(z_hat)
        mse_h = F.mse_loss(z_hat.float(), emb_seq[:, hist + h].float()).item()
        per_step_mse.append(float(mse_h))

    return {
        "per_step_mse": per_step_mse,
        "terminal_mse": per_step_mse[-1],
        "mean_mse": float(np.mean(per_step_mse)),
        "drift_ratio": per_step_mse[-1] / max(per_step_mse[0], 1e-12),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train RC-LeWM predictor consistency + worst-slice regularization.")
    parser.add_argument("--base-ckpt", required=True)
    parser.add_argument("--h5-path", required=True)
    parser.add_argument("--cache-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--frameskip", type=int, default=5)
    parser.add_argument("--max-episodes", type=int, default=4000)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--roll-steps", type=int, default=5)
    parser.add_argument("--ws-weight", type=float, default=0.5)
    parser.add_argument("--hist-noise-std", type=float, default=0.05)
    parser.add_argument("--anchor-weight", type=float, default=0.5)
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
    ep_starts = cache["ep_starts"]
    ep_lens = cache["ep_lens"]

    act_blocks, valid_act_mask = _build_aligned_action_blocks(
        h5_path=h5_path,
        frameskip=args.frameskip,
        max_episodes=args.max_episodes,
        num_latents=latents.shape[0],
        ep_lens=ep_lens,
    )
    act_blocks = act_blocks.to(device=device)

    model = swm.wm.utils.load_pretrained(base_ckpt.name, cache_dir=str(base_ckpt.parent.parent))
    model = model.to(device)
    model.interpolate_pos_encoding = True
    hist = int(getattr(model.predictor, "num_frames", 3))
    roll_steps = int(args.roll_steps)
    total_len = hist + roll_steps

    n_eps = len(ep_lens)
    perm = torch.randperm(n_eps, generator=torch.Generator().manual_seed(args.seed))
    n_val = max(100, int(0.05 * n_eps))
    val_eps = perm[:n_val]
    train_eps = perm[n_val:]

    train_windows = _collect_valid_windows(ep_starts, ep_lens, train_eps, valid_act_mask, total_len).to(device)
    val_windows = _collect_valid_windows(ep_starts, ep_lens, val_eps, valid_act_mask, total_len).to(device)
    print(f"[train_rc_lewm] train_windows={len(train_windows):,}, val_windows={len(val_windows):,}, dim={latents.shape[1]}")

    # Precompute bottom-8 minor covariance eigenvectors from training latents (zero leakage)
    train_lat_sample = latents[train_windows[: min(20000, len(train_windows))]].float()
    centered = train_lat_sample - train_lat_sample.mean(dim=0, keepdim=True)
    cov_train = (centered.t() @ centered) / max(len(centered) - 1, 1)
    _, eigvecs = torch.linalg.eigh(cov_train)
    v_minor = eigvecs[:, :8].detach()  # (D, 8) smallest-variance directions

    before_stats = _eval_open_loop_rollout(model, latents, act_blocks, val_windows, hist, roll_steps, device)
    print(
        f"[train_rc_lewm] BEFORE: term_mse={before_stats['terminal_mse']:.5f}, "
        f"mean_mse={before_stats['mean_mse']:.5f}, drift_ratio={before_stats['drift_ratio']:.3f}"
    )

    # Freeze encoder & projector; fine-tune ONLY predictor, pred_proj, action_encoder
    model.requires_grad_(False)
    trainable_params = []
    for sub_name in ("predictor", "pred_proj", "action_encoder"):
        sub = getattr(model, sub_name, None)
        if sub is not None:
            sub.requires_grad_(True)
            trainable_params.extend(list(sub.parameters()))

    total_params = sum(p.numel() for p in model.parameters())
    n_train_params = sum(p.numel() for p in trainable_params)
    print(f"[train_rc_lewm] total_params={total_params:,}, trainable_params={n_train_params:,}")

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    # Ensure batchnorm/dropout are in eval mode on frozen encoder; train mode on trainable modules
    model.eval()
    for sub_name in ("predictor", "pred_proj", "action_encoder"):
        sub = getattr(model, sub_name, None)
        if sub is not None:
            sub.train()

    bs = int(args.batch_size)
    n_win = len(train_windows)
    d_dim = float(latents.shape[1])
    h_weights = [(h + 1) / sum(range(1, roll_steps + 1)) for h in range(roll_steps)]
    offsets = torch.arange(total_len, device=device).unsqueeze(0)
    use_bf16 = torch.device(device).type == "cuda"
    t_start = time.perf_counter()

    for step in range(1, args.steps + 1):
        idx = train_windows[torch.randint(0, n_win, (bs,), device=device)]
        win_idx = idx.unsqueeze(1) + offsets  # (B, H+R)
        emb_seq = latents[win_idx].float()  # (B, H+R, D)
        act_seq = act_blocks[win_idx[:, :-1]].float()  # (B, H+R-1, A)

        emb_hist = emb_seq[:, :hist].clone()
        if args.hist_noise_std > 0.0:
            half = bs // 2
            emb_hist[:half] = emb_hist[:half] + args.hist_noise_std * torch.randn_like(emb_hist[:half])

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            all_act_emb = model.action_encoder(act_seq)
        emb_list = list(emb_hist.unbind(dim=1))

        l_anchor = torch.zeros((), device=device)
        if args.anchor_weight > 0.0:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                z_hat_1_clean = model.predict(emb_seq[:, :hist], all_act_emb[:, :hist])[:, -1]
            l_anchor = F.mse_loss(z_hat_1_clean.float(), emb_seq[:, hist])

        l_roll = torch.zeros((), device=device)
        l_ws = torch.zeros((), device=device)
        for h in range(roll_steps):
            emb_win = torch.stack(emb_list[h : h + hist], dim=1)
            act_win = all_act_emb[:, h : h + hist]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                z_hat = model.predict(emb_win, act_win)[:, -1]
            z_hat = z_hat.float()
            emb_list.append(z_hat)

            z_true = emb_seq[:, hist + h]
            mse_h = F.mse_loss(z_hat, z_true)
            cos_h = (1.0 - F.cosine_similarity(z_hat, z_true, dim=-1)).mean()
            l_roll = l_roll + h_weights[h] * (mse_h + 0.1 * cos_h)

            proj_hat = z_hat @ v_minor
            proj_true = z_true @ v_minor
            ws_mse = F.mse_loss(proj_hat, proj_true)

            ch = z_hat - z_hat.mean(dim=0, keepdim=True)
            ct = z_true - z_true.mean(dim=0, keepdim=True)
            cov_hat = (ch.t() @ ch) / max(bs - 1, 1)
            cov_true = (ct.t() @ ct) / max(bs - 1, 1)
            cov_pen = torch.linalg.norm(cov_hat - cov_true) / d_dim
            l_ws = l_ws + (ws_mse + 0.1 * cov_pen) / float(roll_steps)

        loss = l_roll + args.ws_weight * l_ws + args.anchor_weight * l_anchor
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step % 2000 == 0 or step == args.steps:
            after_stats = _eval_open_loop_rollout(model, latents, act_blocks, val_windows, hist, roll_steps, device)
            for sub_name in ("predictor", "pred_proj", "action_encoder"):
                sub = getattr(model, sub_name, None)
                if sub is not None:
                    sub.train()
            print(
                f"  [step {step:4d}/{args.steps}] loss={float(loss.item()):.4f} | "
                f"term_mse={after_stats['terminal_mse']:.5f} (vs {before_stats['terminal_mse']:.5f}), "
                f"drift_ratio={after_stats['drift_ratio']:.3f} (vs {before_stats['drift_ratio']:.3f})",
                flush=True,
            )

    cfg_text = (base_ckpt / "config.json").read_text(encoding="utf-8")
    (out_dir / "config.json").write_text(cfg_text, encoding="utf-8")
    torch.save(model.state_dict(), out_dir / "weights.pt")
    print(f"[train_rc_lewm] Saved RC-LeWM checkpoint to {out_dir} in {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
