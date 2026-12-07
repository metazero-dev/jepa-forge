"""Build an unsupervised latent k-NN geodesic graph for GeodesicLeWM CEM planning."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torchvision.transforms import v2 as transforms


def _build_img_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build unsupervised latent k-NN geodesic graph.")
    parser.add_argument("--base-ckpt", default="checkpoints/lewm-tworooms")
    parser.add_argument("--h5-path", default="data/tworoom.h5")
    parser.add_argument("--out-dir", default="checkpoints/exp002_geodesic_cem")
    parser.add_argument("--num-frames", type=int, default=4096)
    parser.add_argument("--bank-seed", type=int, default=1337)
    parser.add_argument("--graph-k", type=int, default=10)
    parser.add_argument("--query-k", type=int, default=5)
    parser.add_argument("--use-local-ball", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-proj-residual", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-geodesic", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    base_ckpt = (repo_root / args.base_ckpt).resolve()
    h5_path = (repo_root / args.h5_path).resolve()
    out_dir = (repo_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = swm.wm.utils.load_pretrained(
        base_ckpt.name, cache_dir=str(base_ckpt.parent.parent)
    )
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True

    dataset = swm.data.HDF5Dataset(path=str(h5_path))
    dataset._open()
    total_rows = int(dataset.h5_file["pixels"].shape[0])
    n_sample = min(args.num_frames, total_rows)
    rng = np.random.default_rng(args.bank_seed)
    indices = np.sort(rng.choice(total_rows, size=n_sample, replace=False))
    raw_frames = dataset.h5_file["pixels"][indices]
    if raw_frames.ndim == 4 and raw_frames.shape[1] in (1, 3) and raw_frames.shape[-1] not in (1, 3):
        raw_frames = np.transpose(raw_frames, (0, 2, 3, 1))

    img_tf = _build_img_transform(224)
    dtype = next(model.parameters()).dtype
    latents: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(raw_frames), 128):
            chunk = raw_frames[start : start + 128]
            tensors = [
                img_tf(torch.from_numpy(np.ascontiguousarray(np.transpose(frame, (2, 0, 1)))))
                for frame in chunk
            ]
            batch = torch.stack(tensors, dim=0).to(device=device, dtype=dtype)
            emb = model.encode({"pixels": batch.unsqueeze(1)})["emb"][:, 0]
            latents.append(emb.detach().float().cpu())

    bank = torch.cat(latents, dim=0)  # (N, D) float32 on CPU
    bank_dev = bank.to(device=device)
    norm_sq = (bank_dev * bank_dev).sum(dim=1, keepdim=True)
    dmat = (norm_sq + norm_sq.t() - 2.0 * (bank_dev @ bank_dev.t())).clamp_min(0.0).sqrt()
    dmat.fill_diagonal_(float("inf"))
    nn_vals, nn_idx = torch.topk(dmat, k=args.graph_k, dim=1, largest=False)

    rows = np.repeat(np.arange(n_sample, dtype=np.int32), args.graph_k)
    cols = nn_idx.cpu().numpy().astype(np.int32).ravel()
    vals = nn_vals.cpu().numpy().astype(np.float64).ravel()
    g_dir = sp.csr_matrix((vals, (rows, cols)), shape=(n_sample, n_sample))
    g_sym = g_dir.maximum(g_dir.T)
    g_sym.sort_indices()

    n_comp, _ = sp.csgraph.connected_components(g_sym, directed=False)
    if n_comp != 1:
        raise RuntimeError(
            f"Expected single connected component for graph_k={args.graph_k}, got {n_comp}."
        )

    edge_weights = g_sym.data
    sigma = float(np.quantile(edge_weights, 0.50))
    r_local = float(np.quantile(edge_weights, 0.90))

    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    graph_path = assets_dir / "geodesic_graph.pt"
    torch.save(
        {
            "support_bank": bank,
            "csr_data": g_sym.data,
            "csr_indices": g_sym.indices,
            "csr_indptr": g_sym.indptr,
            "num_nodes": n_sample,
            "graph_k": args.graph_k,
            "sigma": sigma,
            "r_local": r_local,
            "bank_seed": args.bank_seed,
            "num_frames": n_sample,
            "connected_components": int(n_comp),
        },
        graph_path,
    )

    cfg = json.loads((base_ckpt / "config.json").read_text(encoding="utf-8"))
    cfg["_target_"] = "jepa_forge.models.geodesic_lewm.GeodesicLeWM"
    cfg["geodesic_graph_path"] = str(graph_path.relative_to(repo_root))
    cfg["graph_k"] = int(args.graph_k)
    cfg["query_k"] = int(args.query_k)
    cfg["use_local_ball"] = bool(args.use_local_ball)
    cfg["include_proj_residual"] = bool(args.include_proj_residual)
    cfg["use_geodesic"] = bool(args.use_geodesic)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=4) + "\n", encoding="utf-8")

    weights_link = out_dir / "weights.pt"
    rel_weights = os.path.relpath(base_ckpt / "weights.pt", start=out_dir)
    if weights_link.exists() or weights_link.is_symlink():
        weights_link.unlink()
    weights_link.symlink_to(rel_weights)

    print(
        f"[build_geodesic_graph] Saved {tuple(bank.shape)} graph to {graph_path} "
        f"(components={n_comp}, nnz={g_sym.nnz}, sigma={sigma:.4f}, r_local={r_local:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
