"""Microbenchmark CEM planning criterion latency and memory scaling vs bank size."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
import torch
from torch import nn

from jepa_forge.models.geodesic_lewm import GeodesicLeWM
from jepa_forge.models.q_lewm import QLeWM


def _bench_cuda(fn, warmups: int = 20, iters: int = 100) -> float:
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms))


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required for criterion scaling benchmark."
    device = "cuda"
    torch.manual_seed(42)

    b, s, h, d = 1, 300, 5, 192
    pred_emb = torch.randn(b, s, h, d, device=device)
    goal_emb = torch.randn(b, 1, d, device=device)
    info = {"predicted_emb": pred_emb, "goal_emb": goal_emb}

    results: dict[str, object] = {
        "gpu_name": torch.cuda.get_device_name(0),
        "shape": {"B": b, "S": s, "T": h, "D": d},
        "lewm_l2": {},
        "max_cq_lewm": {},
        "ngc_scaling": [],
    }

    # 1. LeWM-L2 baseline (use_quasimetric=False invokes base LeWM MSE criterion)
    lewm_base = QLeWM(
        encoder=nn.Identity(),
        predictor=nn.Identity(),
        action_encoder=nn.Identity(),
        use_quasimetric=False,
    ).to(device).eval()
    with torch.inference_mode():
        ms_l2 = _bench_cuda(lambda: lewm_base.criterion(info))
    results["lewm_l2"] = {"median_ms": ms_l2, "extra_state_mb": 0.0}
    print(f"LeWM-L2      | median={ms_l2:.4f} ms | extra_mb=0.000", flush=True)

    # 2. Max-CQ-LeWM (constant O(1) cost independent of dataset size N)
    max_cq = QLeWM(
        encoder=nn.Identity(),
        predictor=nn.Identity(),
        action_encoder=nn.Identity(),
        iqe_latent_dim=192,
        iqe_hidden_dim=384,
        iqe_num_components=32,
        iqe_group_size=8,
        l2_blend=0.0,
        use_quasimetric=True,
        use_spectral_norm=True,
        residual_l2=False,
        local_ball_radius=10.3961,
        q_weight=1.0,
        combine_mode="max_l2",
    ).to(device).eval()
    head_bytes = sum(p.numel() * p.element_size() for p in max_cq.q_head.parameters())
    head_mb = head_bytes / (1024.0 * 1024.0)
    with torch.inference_mode():
        ms_cq = _bench_cuda(lambda: max_cq.criterion(info))
    results["max_cq_lewm"] = {"median_ms": ms_cq, "extra_state_mb": float(head_mb)}
    print(f"Max-CQ-LeWM  | median={ms_cq:.4f} ms | extra_mb={head_mb:.3f}", flush=True)

    # 3. NGC (GeodesicLeWM) scaling across M = 1024, 4096, 16384, 65536
    for m in (1024, 4096, 16384, 65536):
        bank_np = np.random.default_rng(42).standard_normal((m, d)).astype(np.float32)
        bank_np = bank_np / np.clip(np.linalg.norm(bank_np, axis=1, keepdims=True), 1e-6, None) * np.sqrt(d)

        nn_idx = NearestNeighbors(n_neighbors=11, metric="euclidean", n_jobs=-1).fit(bank_np)
        dists, nbrs = nn_idx.kneighbors(bank_np)
        dists, nbrs = dists[:, 1:], nbrs[:, 1:]
        rows = np.repeat(np.arange(m, dtype=np.int32), 10)
        cols = nbrs.astype(np.int32).ravel()
        vals = dists.astype(np.float64).ravel()
        g_dir = sp.csr_matrix((vals, (rows, cols)), shape=(m, m))
        g_sym = g_dir.maximum(g_dir.T)
        g_sym.sum_duplicates()

        ngc = GeodesicLeWM(
            encoder=nn.Identity(),
            predictor=nn.Identity(),
            action_encoder=nn.Identity(),
            graph_k=10,
            query_k=5,
            use_local_ball=True,
            include_proj_residual=True,
            use_geodesic=True,
        ).to(device).eval()
        bank_dev = torch.from_numpy(bank_np).to(device=device, dtype=torch.float32)
        ngc.support_bank = bank_dev
        ngc.support_bank_norm_sq = (bank_dev * bank_dev).sum(dim=1)
        ngc._graph_csr = g_sym
        edge_weights = g_sym.data
        ngc.sigma = torch.tensor(float(np.quantile(edge_weights, 0.50)), device=device, dtype=torch.float32)
        ngc.r_local = torch.tensor(float(np.quantile(edge_weights, 0.90)), device=device, dtype=torch.float32)

        bank_bytes = (
            ngc.support_bank.numel() * 4
            + ngc.support_bank_norm_sq.numel() * 4
            + g_sym.data.nbytes
            + g_sym.indices.nbytes
            + g_sym.indptr.nbytes
        )
        bank_mb = bank_bytes / (1024.0 * 1024.0)

        with torch.inference_mode():
            # Cached goal query
            _ = ngc.criterion(info)
            ms_cached = _bench_cuda(lambda: ngc.criterion(info), warmups=10, iters=50)

            # Cold goal query (cache miss triggering Dijkstra)
            def _cold_call():
                ngc._goal_geo_cache.clear()
                return ngc.criterion(info)

            ms_cold = _bench_cuda(_cold_call, warmups=3, iters=15)

        entry = {
            "bank_size": m,
            "nnz": int(g_sym.nnz),
            "cached_median_ms": ms_cached,
            "cold_dijkstra_median_ms": ms_cold,
            "extra_state_mb": float(bank_mb),
        }
        results["ngc_scaling"].append(entry)
        print(
            f"NGC M={m:5d}  | cached={ms_cached:.4f} ms | cold={ms_cold:.2f} ms | extra_mb={bank_mb:.3f}",
            flush=True,
        )

    out_path = Path(__file__).resolve().parents[1] / "experiments" / "006_multiseed_max_cq" / "scaling_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved scaling benchmark -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
