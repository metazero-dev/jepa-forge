#!/usr/bin/env python3
"""Deterministic perturbation robustness, asymmetry, and Spearman audit for Q-LeWM checkpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.stats as st
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from jepa_forge.models.q_lewm import QLeWM  # noqa: E402


def _load_q_model(ckpt_dir: Path, device: torch.device) -> tuple[QLeWM, dict]:
    """Instantiate QLeWM from checkpoint config.json and load q_head weights."""
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    # Lightweight dummy stubs for encoder/predictor/action_encoder (frozen/unused for latent distance audit)
    dummy = nn.Identity()
    model = QLeWM(
        encoder=dummy,
        predictor=dummy,
        action_encoder=dummy,
        iqe_latent_dim=int(cfg.get("iqe_latent_dim", 192)),
        iqe_hidden_dim=int(cfg.get("iqe_hidden_dim", 384)),
        iqe_num_components=int(cfg.get("iqe_num_components", 32)),
        iqe_group_size=int(cfg.get("iqe_group_size", 8)),
        l2_blend=float(cfg.get("l2_blend", 0.05)),
        use_quasimetric=bool(cfg.get("use_quasimetric", True)),
        use_spectral_norm=bool(cfg.get("use_spectral_norm", False)),
        residual_l2=bool(cfg.get("residual_l2", False)),
        local_ball_radius=float(cfg.get("local_ball_radius", 0.0)),
        q_weight=float(cfg.get("q_weight", 1.0)),
        combine_mode=str(cfg.get("combine_mode", "legacy")),
        use_manifold_energy=bool(cfg.get("use_manifold_energy", False)),
        energy_hidden_dim=int(cfg.get("energy_hidden_dim", 256)),
        energy_weight=float(cfg.get("energy_weight", 0.0)),
        step_feasibility_weight=float(cfg.get("step_feasibility_weight", 0.0)),
        symmetrize_iqe=bool(cfg.get("symmetrize_iqe", False)),
    )
    weights_path = (ckpt_dir / "weights.pt").resolve()
    sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    head_sd = {k: v for k, v in sd.items() if k.startswith("q_head.") or k.startswith("m_head.")}
    missing, unexpected = model.load_state_dict(head_sd, strict=False)
    head_missing = [k for k in missing if k.startswith("q_head.") or k.startswith("m_head.")]
    if head_missing or unexpected:
        raise RuntimeError(f"State dict mismatch for {ckpt_dir}: missing={head_missing}, unexpected={unexpected}")
    model.to(device=device)
    model.eval()
    return model, cfg


def _eval_checkpoint(
    ckpt_dir: Path,
    latents: torch.Tensor,
    idx_a: torch.Tensor,
    idx_b: torch.Tensor,
    k_vals: torch.Tensor,
    p_a: torch.Tensor,
    p_b: torch.Tensor,
    noise_bank: dict[float, torch.Tensor],
    device: torch.device,
) -> dict:
    model, cfg = _load_q_model(ckpt_dir, device)
    z_a = latents[idx_a]
    z_b = latents[idx_b]
    pz_a = latents[p_a]
    pz_b = latents[p_b]

    with torch.inference_mode():
        l2 = torch.linalg.norm(z_b - z_a, dim=-1).cpu().numpy()
        d_fwd = model.distance(z_a, z_b).cpu().numpy()
        d_rev = model.distance(z_b, z_a).cpu().numpy()
        q_fwd_raw = model.q_head(z_a, z_b)
        q_rev_raw = model.q_head(z_b, z_a)
        if model.symmetrize_iqe:
            q_sym = 0.5 * (q_fwd_raw + q_rev_raw)
            q_fwd_scaled = (model.q_weight * q_sym).cpu().numpy()
            q_rev_scaled = q_fwd_scaled
        else:
            q_fwd_scaled = (model.q_weight * q_fwd_raw).cpu().numpy()
            q_rev_scaled = (model.q_weight * q_rev_raw).cpu().numpy()

        k_np = k_vals.cpu().numpy()
        rho_d = float(st.spearmanr(d_fwd, k_np).statistic)
        rho_q = float(st.spearmanr(q_fwd_scaled, k_np).statistic)
        asym_d_med = float(np.median(d_rev / np.clip(d_fwd, 1e-6, None)))
        asym_q_med = float(np.median(q_rev_scaled / np.clip(q_fwd_scaled, 1e-6, None)))
        asym_q_mean = float(np.mean(q_rev_scaled / np.clip(q_fwd_scaled, 1e-6, None)))
        q_gt_l2_frac = float((q_fwd_scaled > l2).mean())

        base_d = model.distance(pz_a, pz_b).cpu().numpy()
        base_q_t = model.q_head(pz_a, pz_b)
        if model.symmetrize_iqe:
            base_q_t = 0.5 * (base_q_t + model.q_head(pz_b, pz_a))
        base_q = (model.q_weight * base_q_t).cpu().numpy()
        pert_results = {}
        for sigma, eps in noise_bank.items():
            # eps shape: (M_pairs, N_samples, D)
            n_pairs, n_samp, dim = eps.shape
            zc = pz_a.unsqueeze(1) + eps  # (M, N, D)
            zg = pz_b.unsqueeze(1).expand(n_pairs, n_samp, dim)
            zc_flat = zc.reshape(-1, dim)
            zg_flat = zg.reshape(-1, dim)
            dc_min = model.distance(zc_flat, zg_flat).view(n_pairs, n_samp).min(dim=1).values.cpu().numpy()
            qc_raw = model.q_head(zc_flat, zg_flat)
            if model.symmetrize_iqe:
                qc_raw = 0.5 * (qc_raw + model.q_head(zg_flat, zc_flat))
            qc_min = (model.q_weight * qc_raw).view(n_pairs, n_samp).min(dim=1).values.cpu().numpy()
            d_ratios = dc_min / np.clip(base_d, 1e-6, None)
            q_ratios = qc_min / np.clip(base_q, 1e-6, None)
            pert_results[f"sigma_{sigma:.1f}"] = {
                "d_min_ratio": float(np.min(d_ratios)),
                "d_p05_ratio": float(np.percentile(d_ratios, 5)),
                "d_median_ratio": float(np.median(d_ratios)),
                "d_frac_below_095": float((d_ratios < 0.95).mean()),
                "q_min_ratio": float(np.min(q_ratios)),
                "q_p05_ratio": float(np.percentile(q_ratios, 5)),
                "q_median_ratio": float(np.median(q_ratios)),
            }

    return {
        "checkpoint": ckpt_dir.name,
        "local_ball_radius": float(cfg.get("local_ball_radius", 0.0)),
        "q_weight": float(cfg.get("q_weight", 1.0)),
        "symmetrize_iqe": bool(cfg.get("symmetrize_iqe", False)),
        "spearman_d_vs_k": rho_d,
        "spearman_q_vs_k": rho_q,
        "asym_d_rev_over_fwd_median": asym_d_med,
        "asym_q_rev_over_fwd_median": asym_q_med,
        "asym_q_rev_over_fwd_mean": asym_q_mean,
        "q_gt_l2_frac": q_gt_l2_frac,
        "perturbation": pert_results,
    }


def _agg_group(items: list[dict]) -> dict:
    sigmas = ["sigma_0.1", "sigma_0.5", "sigma_1.0", "sigma_2.0"]
    out: dict = {
        "checkpoints": [x["checkpoint"] for x in items],
        "local_ball_radius_mean": float(np.mean([x["local_ball_radius"] for x in items])),
    }
    for key in [
        "spearman_d_vs_k",
        "spearman_q_vs_k",
        "asym_d_rev_over_fwd_median",
        "asym_q_rev_over_fwd_median",
        "asym_q_rev_over_fwd_mean",
        "q_gt_l2_frac",
    ]:
        vals = [x[key] for x in items]
        out[f"{key}_mean"] = float(np.mean(vals))
        out[f"{key}_std"] = float(np.std(vals))
    out["perturbation"] = {}
    for sk in sigmas:
        out["perturbation"][sk] = {}
        for mk in ["d_min_ratio", "d_p05_ratio", "d_median_ratio", "d_frac_below_095", "q_min_ratio", "q_median_ratio"]:
            vals = [x["perturbation"][sk][mk] for x in items]
            out["perturbation"][sk][f"{mk}_mean"] = float(np.mean(vals))
            out["perturbation"][sk][f"{mk}_std"] = float(np.std(vals))
    return out


def _sample_pairs(cache_path: Path, device: torch.device, n_eval_pairs: int = 2048, n_pert_pairs: int = 100):
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    latents = payload["latents"].to(device=device, dtype=torch.float32)
    ep_starts = payload["ep_starts"].numpy()
    ep_lens = payload["ep_lens"].numpy()

    rng = np.random.default_rng(42)
    valid_eps = np.where(ep_lens >= 12)[0]
    val_eps = valid_eps[int(0.9 * len(valid_eps)) :]
    if len(val_eps) < 20:
        val_eps = valid_eps

    idx_a, idx_b, ks = [], [], []
    while len(idx_a) < n_eval_pairs:
        ep = rng.choice(val_eps)
        L = int(ep_lens[ep])
        k = int(rng.integers(5, min(31, L)))
        t0 = int(rng.integers(0, L - k))
        s = int(ep_starts[ep])
        idx_a.append(s + t0)
        idx_b.append(s + t0 + k)
        ks.append(k)

    # 100 start-goal perturbation test pairs matching eval offset ~10
    p_a, p_b = [], []
    long_val = valid_eps[ep_lens[valid_eps] >= 16]
    # take deterministically from held-out tail
    tail = long_val[-max(n_pert_pairs, len(long_val) // 5) :]
    for _ in range(n_pert_pairs):
        ep = rng.choice(tail)
        L = int(ep_lens[ep])
        k = min(10, L - 1)
        t0 = int(rng.integers(0, L - k))
        s = int(ep_starts[ep])
        p_a.append(s + t0)
        p_b.append(s + t0 + k)

    gen = torch.Generator(device="cpu").manual_seed(42)
    dim = latents.shape[1]
    noise_bank = {}
    for sigma in (0.1, 0.5, 1.0, 2.0):
        noise_bank[sigma] = (sigma * torch.randn((n_pert_pairs, 1000, dim), generator=gen)).to(device=device)

    return (
        latents,
        torch.tensor(idx_a, dtype=torch.long, device=device),
        torch.tensor(idx_b, dtype=torch.long, device=device),
        torch.tensor(ks, dtype=torch.float32, device=device),
        torch.tensor(p_a, dtype=torch.long, device=device),
        torch.tensor(p_b, dtype=torch.long, device=device),
        noise_bank,
    )


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_root = REPO_ROOT / "checkpoints"

    # 1. Push-T full audit (Max-CQ vs OFAT ablations: nocons, sym, nohn)
    pusht_data = _sample_pairs(REPO_ROOT / "data/cache/pusht_latents_full_s5.pt", device)
    groups_pusht = {
        "max_cq_pusht": [ckpt_root / f"exp006_max_cq_pusht_s{s}" for s in (42, 43, 44)],
        "ablat_nocons_pusht": [ckpt_root / f"exp006_ablat_nocons_pusht_s{s}" for s in (42, 43, 44)],
        "ablat_sym_pusht": [ckpt_root / f"exp006_ablat_sym_pusht_s{s}" for s in (42, 43, 44)],
        "ablat_nohn_pusht": [ckpt_root / f"exp006_ablat_nohn_pusht_s{s}" for s in (42, 43, 44)],
    }

    per_ckpt = {}
    grouped = {}
    for gname, dirs in groups_pusht.items():
        items = []
        for d in dirs:
            res = _eval_checkpoint(d, *pusht_data, device)
            per_ckpt[d.name] = res
            items.append(res)
        grouped[gname] = _agg_group(items)

    # 2. TwoRoom & OGBench-Cube Max-CQ audit
    for env_key, cache_name in [("tworoom", "tworoom_latents_full_s5.pt"), ("cube", "cube_latents_full_s5.pt")]:
        env_data = _sample_pairs(REPO_ROOT / "data/cache" / cache_name, device)
        dirs = [ckpt_root / f"exp006_max_cq_{env_key}_s{s}" for s in (42, 43, 44)]
        items = []
        for d in dirs:
            res = _eval_checkpoint(d, *env_data, device)
            per_ckpt[d.name] = res
            items.append(res)
        grouped[f"max_cq_{env_key}"] = _agg_group(items)

    summary = {
        "protocol": {
            "n_eval_pairs": 2048,
            "n_pert_pairs": 100,
            "n_noise_samples_per_pair": 1000,
            "sigmas": [0.1, 0.5, 1.0, 2.0],
            "seed": 42,
        },
        "groups": grouped,
        "per_checkpoint": per_ckpt,
    }
    out_path = REPO_ROOT / "experiments/006_multiseed_max_cq/perturbation_audit.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")

    for gname in ["max_cq_tworoom", "max_cq_pusht", "max_cq_cube", "ablat_nocons_pusht", "ablat_sym_pusht", "ablat_nohn_pusht"]:
        g = grouped[gname]
        p05 = g["perturbation"]["sigma_0.5"]
        p10 = g["perturbation"]["sigma_1.0"]
        print(
            f"{gname:20s} | r={g['local_ball_radius_mean']:5.2f} | "
            f"asym_q={g['asym_q_rev_over_fwd_median_mean']:.3f}±{g['asym_q_rev_over_fwd_median_std']:.3f} | "
            f"asym_d={g['asym_d_rev_over_fwd_median_mean']:.3f} | "
            f"n0.5_dmin={p05['d_min_ratio_mean']:.4f}±{p05['d_min_ratio_std']:.4f} (med={p05['d_median_ratio_mean']:.4f}, frac<0.95={p05['d_frac_below_095_mean']:.3f}) | "
            f"n1.0_dmin={p10['d_min_ratio_mean']:.4f}±{p10['d_min_ratio_std']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
