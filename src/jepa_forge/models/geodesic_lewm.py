"""Intrinsic Latent Geodesic CEM wrapper around LeWorldModel."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
import torch
import torch.nn.functional as F
from stable_worldmodel.wm.lewm import LeWM


def _resolve_asset_path(path_str: str) -> Path:
    candidate = Path(path_str)
    if candidate.exists():
        return candidate
    repo_root = Path(__file__).resolve().parents[3]
    repo_candidate = repo_root / path_str
    if repo_candidate.exists():
        return repo_candidate
    raise FileNotFoundError(
        f"Geodesic graph asset not found at '{path_str}' or '{repo_candidate}'."
    )


class GeodesicLeWM(LeWM):
    """LeWM variant that replaces folded ambient terminal MSE with intrinsic k-NN geodesic cost."""

    def __init__(
        self,
        encoder: Any,
        predictor: Any,
        action_encoder: Any,
        projector: Any = None,
        pred_proj: Any = None,
        *,
        geodesic_graph_path: str | None = None,
        query_k: int = 5,
        use_local_ball: bool = True,
        include_proj_residual: bool = True,
        use_geodesic: bool = True,
        graph_k: int = 10,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            encoder=encoder,
            predictor=predictor,
            action_encoder=action_encoder,
            projector=projector,
            pred_proj=pred_proj,
            **kwargs,
        )
        if query_k < 1:
            raise ValueError(f"query_k must be >= 1, got {query_k}.")
        if graph_k < 1:
            raise ValueError(f"graph_k must be >= 1, got {graph_k}.")

        self.query_k = int(query_k)
        self.use_local_ball = bool(use_local_ball)
        self.include_proj_residual = bool(include_proj_residual)
        self.use_geodesic = bool(use_geodesic)
        self.graph_k = int(graph_k)
        self._goal_geo_cache: OrderedDict[tuple[bytes, str], torch.Tensor] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0

        if geodesic_graph_path is not None:
            resolved = _resolve_asset_path(geodesic_graph_path)
            payload = torch.load(resolved, map_location="cpu", weights_only=False)
            bank = payload["support_bank"].to(dtype=torch.float32)
            self._graph_csr: sp.csr_matrix | None = sp.csr_matrix(
                (payload["csr_data"], payload["csr_indices"], payload["csr_indptr"]),
                shape=(int(payload["num_nodes"]), int(payload["num_nodes"])),
            )
            self.graph_k = int(payload.get("graph_k", graph_k))
            r_local_val = float(payload["r_local"])
            sigma_val = float(payload["sigma"])
        else:
            bank = torch.empty((0, 0), dtype=torch.float32)
            self._graph_csr = None
            r_local_val = 0.0
            sigma_val = 1.0

        self.register_buffer("support_bank", bank, persistent=False)
        self.register_buffer(
            "support_bank_norm_sq",
            (bank * bank).sum(dim=1) if bank.numel() > 0 else torch.empty((0,), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("r_local", torch.tensor(r_local_val, dtype=torch.float32), persistent=False)
        self.register_buffer("sigma", torch.tensor(sigma_val, dtype=torch.float32), persistent=False)

    def set_geodesic_graph(
        self,
        bank: torch.Tensor,
        graph_k: int = 10,
        *,
        r_local: float | None = None,
        sigma: float | None = None,
    ) -> None:
        """Build and attach an in-memory symmetric k-NN geodesic graph (useful in tests/ablations)."""
        if bank.ndim != 2 or bank.shape[0] < 2 or bank.shape[1] == 0:
            raise ValueError(f"Expected 2D bank (M>=2, D>=1), got {tuple(bank.shape)}.")
        device = self.support_bank.device
        bank_f32 = bank.detach().to(device="cpu", dtype=torch.float32)
        m = bank_f32.shape[0]
        k_eff = min(int(graph_k), m - 1)

        sq = (bank_f32 * bank_f32).sum(dim=1, keepdim=True)
        dmat = (sq + sq.t() - 2.0 * (bank_f32 @ bank_f32.t())).clamp_min(0.0).sqrt()
        dmat.fill_diagonal_(float("inf"))
        nn_vals, nn_idx = torch.topk(dmat, k=k_eff, dim=1, largest=False)

        rows = np.repeat(np.arange(m, dtype=np.int32), k_eff)
        cols = nn_idx.numpy().astype(np.int32).ravel()
        vals = nn_vals.numpy().astype(np.float64).ravel()
        g_dir = sp.csr_matrix((vals, (rows, cols)), shape=(m, m))
        g_sym = g_dir.maximum(g_dir.T)

        edge_weights = g_sym.data
        sigma_val = float(sigma) if sigma is not None else float(np.quantile(edge_weights, 0.50))
        r_local_val = float(r_local) if r_local is not None else float(np.quantile(edge_weights, 0.90))

        bank_dev = bank_f32.to(device=device)
        self.support_bank = bank_dev
        self.support_bank_norm_sq = (bank_dev * bank_dev).sum(dim=1)
        self._graph_csr = g_sym
        self.graph_k = k_eff
        self.r_local = torch.tensor(r_local_val, device=device, dtype=torch.float32)
        self.sigma = torch.tensor(max(sigma_val, 1e-6), device=device, dtype=torch.float32)
        self._goal_geo_cache.clear()

    def _goal_geodesic_distances(self, goal_vec: torch.Tensor) -> torch.Tensor:
        """Compute (and cache) shortest-path geodesic distances D_geo(s_i, z_g) across bank nodes."""
        if self._graph_csr is None or self.support_bank.numel() == 0:
            raise RuntimeError("Geodesic graph is not initialized.")

        goal_f32 = goal_vec.detach().float()
        key = (goal_f32.cpu().numpy().tobytes(), str(goal_vec.device))
        cached = self._goal_geo_cache.get(key)
        if cached is not None:
            self._cache_hits += 1
            self._goal_geo_cache.move_to_end(key)
            return cached

        self._cache_misses += 1
        bank = self.support_bank.float()
        bank_norm_sq = self.support_bank_norm_sq.float()
        g_norm_sq = (goal_f32 * goal_f32).sum()
        d_g = (bank_norm_sq + g_norm_sq - 2.0 * (bank @ goal_f32)).clamp_min(0.0).sqrt()

        k_seed = min(self.graph_k, bank.shape[0])
        seed_vals, seed_idx = torch.topk(d_g, k=k_seed, largest=False)
        seed_idx_np = seed_idx.cpu().numpy()
        seed_vals_np = seed_vals.cpu().numpy().astype(np.float64)

        sp_dists = dijkstra(self._graph_csr, directed=False, indices=seed_idx_np)
        if sp_dists.ndim == 1:
            sp_dists = sp_dists[None, :]
        d_geo_np = np.min(seed_vals_np[:, None] + sp_dists, axis=0)

        finite_mask = np.isfinite(d_geo_np)
        if not np.all(finite_mask):
            max_finite = float(np.max(d_geo_np[finite_mask])) if np.any(finite_mask) else 0.0
            d_geo_np = np.where(finite_mask, d_geo_np, max_finite + 1e3)

        d_geo = torch.from_numpy(d_geo_np.astype(np.float32)).to(device=goal_vec.device)
        self._goal_geo_cache[key] = d_geo
        if len(self._goal_geo_cache) > 256:
            self._goal_geo_cache.popitem(last=False)
        return d_geo

    def criterion(self, info_dict: dict[str, Any]) -> torch.Tensor:
        """Compute local-anchor geodesic cost when enabled, else fall back to ambient MSE."""
        if not self.use_geodesic or self.support_bank.numel() == 0 or self._graph_csr is None:
            return super().criterion(info_dict)

        pred_emb = info_dict["predicted_emb"]  # (B, S, T, D)
        z_t = pred_emb[:, :, -1, :]  # (B, S, D)
        goal_emb = info_dict["goal_emb"]
        if goal_emb.ndim == 2:
            z_g = goal_emb
        elif goal_emb.ndim == 3:
            z_g = goal_emb[:, -1, :]
        elif goal_emb.ndim == 4:
            z_g = goal_emb[:, 0, -1, :]
        else:
            raise ValueError(f"Unexpected goal_emb shape {tuple(goal_emb.shape)}.")

        bank = self.support_bank.float()
        bank_norm_sq = self.support_bank_norm_sq.float()
        sigma = self.sigma.float().clamp_min(1e-6)
        r_local = self.r_local.float()
        k_q = min(self.query_k, bank.shape[0])

        costs: list[torch.Tensor] = []
        for b in range(z_t.shape[0]):
            zb = z_t[b].float()  # (S, D)
            gb = z_g[b].float()  # (D,)
            d_geo_nodes = self._goal_geodesic_distances(gb)  # (M,)

            z_norm_sq = (zb * zb).sum(dim=1, keepdim=True)  # (S, 1)
            d_z_bank = (
                z_norm_sq + bank_norm_sq.unsqueeze(0) - 2.0 * (zb @ bank.t())
            ).clamp_min(0.0).sqrt()  # (S, M)

            top_dists, top_idx = torch.topk(d_z_bank, k=k_q, dim=1, largest=False)
            weights = F.softmax(-top_dists / sigma, dim=1)
            anchor_geo = d_geo_nodes[top_idx]
            if self.include_proj_residual:
                d_proj = (weights * (anchor_geo + top_dists)).sum(dim=1)
            else:
                d_proj = (weights * anchor_geo).sum(dim=1)

            if self.use_local_ball:
                d_direct = torch.linalg.norm(zb - gb.unsqueeze(0), dim=-1)
                cost_b = torch.where(d_direct <= r_local, d_direct, d_proj)
            else:
                cost_b = d_proj
            costs.append(cost_b)

        return torch.stack(costs, dim=0).to(dtype=pred_emb.dtype)
