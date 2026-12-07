"""Zero-Graph Interval Quasimetric World-Model Head (Q-LeWM)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from stable_worldmodel.wm.lewm import LeWM


class IQEHead(nn.Module):
    """Interval Quasimetric Embedding (IQE) head over frozen JEPA latent vectors.

    Computes d_IQE(a, b) = scale * [alpha * mean_k max_m ReLU(u_{k,m}(a) - u_{k,m}(b))
                                    + (1 - alpha) * mean_{k,m} ReLU(u_{k,m}(a) - u_{k,m}(b))],
    guaranteeing non-negativity, d(z, z) = 0, exact triangle inequality, and asymmetry.
    """

    def __init__(
        self,
        latent_dim: int = 192,
        hidden_dim: int = 384,
        num_components: int = 32,
        group_size: int = 8,
        init_alpha_logit: float = 0.0,
        use_spectral_norm: bool = False,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_components = int(num_components)
        self.group_size = int(group_size)
        self.use_spectral_norm = bool(use_spectral_norm)
        out_dim = self.num_components * self.group_size

        def _linear(in_f: int, out_f: int) -> nn.Module:
            layer = nn.Linear(in_f, out_f)
            return spectral_norm(layer) if self.use_spectral_norm else layer

        self.in_norm = nn.LayerNorm(self.latent_dim)
        self.fc1 = _linear(self.latent_dim, self.hidden_dim)
        self.norm1 = nn.LayerNorm(self.hidden_dim)
        self.fc2 = _linear(self.hidden_dim, self.hidden_dim)
        self.norm2 = nn.LayerNorm(self.hidden_dim)
        self.fc_out = _linear(self.hidden_dim, out_dim)
        self.skip = _linear(self.latent_dim, out_dim)
        self.alpha_logit = nn.Parameter(torch.tensor(float(init_alpha_logit), dtype=torch.float32))
        if self.use_spectral_norm:
            init_log_scale = math.log(math.e - 1.0)
            self.log_scale: nn.Parameter | None = nn.Parameter(
                torch.tensor(init_log_scale, dtype=torch.float32)
            )
        else:
            self.register_parameter("log_scale", None)

    def encode_quasimetric(self, z: torch.Tensor) -> torch.Tensor:
        """Map latent embeddings (..., D) to quasimetric coordinates (..., K, M)."""
        orig_shape = z.shape[:-1]
        x = self.in_norm(z.float())
        h = F.silu(self.norm1(self.fc1(x)))
        h = h + F.silu(self.norm2(self.fc2(h)))
        u = self.fc_out(h) + self.skip(x)
        return u.view(*orig_shape, self.num_components, self.group_size)

    def distance_from_coords(self, u_a: torch.Tensor, u_b: torch.Tensor) -> torch.Tensor:
        """Compute exact IQE quasimetric distance from pre-projected (..., K, M) tensors."""
        diff = F.relu(u_a - u_b)
        max_term = diff.max(dim=-1).values.mean(dim=-1)
        mean_term = diff.mean(dim=(-1, -2))
        alpha = torch.sigmoid(self.alpha_logit)
        d = alpha * max_term + (1.0 - alpha) * mean_term
        if self.log_scale is not None:
            d = d * F.softplus(self.log_scale)
        return d

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """Compute asymmetric quasimetric distance q_psi(z_a -> z_b)."""
        return self.distance_from_coords(
            self.encode_quasimetric(z_a), self.encode_quasimetric(z_b)
        )


class ManifoldEnergyHead(nn.Module):
    """Parametric spectral-norm MLP predicting smooth off-manifold distance margin."""

    def __init__(
        self,
        latent_dim: int = 192,
        hidden_dim: int = 256,
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_spectral_norm = bool(use_spectral_norm)

        def _linear(in_f: int, out_f: int) -> nn.Module:
            layer = nn.Linear(in_f, out_f)
            return spectral_norm(layer) if self.use_spectral_norm else layer

        self.in_norm = nn.LayerNorm(self.latent_dim)
        self.fc1 = _linear(self.latent_dim, self.hidden_dim)
        self.fc2 = _linear(self.hidden_dim, self.hidden_dim)
        self.fc_out = _linear(self.hidden_dim, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Predict non-negative off-manifold distance penalty for latents (..., D)."""
        x = self.in_norm(z.float())
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return F.softplus(self.fc_out(h)).squeeze(-1)


class QLeWM(LeWM):
    """LeWorldModel equipped with a zero-graph Interval Quasimetric Embedding planning head."""

    def __init__(
        self,
        encoder: Any,
        predictor: Any,
        action_encoder: Any,
        projector: Any = None,
        pred_proj: Any = None,
        *,
        iqe_latent_dim: int = 192,
        iqe_hidden_dim: int = 384,
        iqe_num_components: int = 32,
        iqe_group_size: int = 8,
        l2_blend: float = 0.05,
        use_quasimetric: bool = True,
        use_spectral_norm: bool = False,
        residual_l2: bool = False,
        local_ball_radius: float = 0.0,
        q_weight: float = 1.0,
        combine_mode: str = "legacy",
        use_manifold_energy: bool = False,
        energy_hidden_dim: int = 256,
        energy_weight: float = 0.0,
        step_feasibility_weight: float = 0.0,
        symmetrize_iqe: bool = False,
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
        self.l2_blend = float(l2_blend)
        self.use_quasimetric = bool(use_quasimetric)
        self.use_spectral_norm = bool(use_spectral_norm)
        self.residual_l2 = bool(residual_l2)
        self.local_ball_radius = float(local_ball_radius)
        self.q_weight = float(q_weight)
        self.combine_mode = str(combine_mode)
        self.use_manifold_energy = bool(use_manifold_energy)
        self.energy_weight = float(energy_weight)
        self.step_feasibility_weight = float(step_feasibility_weight)
        self.symmetrize_iqe = bool(symmetrize_iqe)
        self.q_head = IQEHead(
            latent_dim=iqe_latent_dim,
            hidden_dim=iqe_hidden_dim,
            num_components=iqe_num_components,
            group_size=iqe_group_size,
            use_spectral_norm=self.use_spectral_norm,
        )
        self.m_head: ManifoldEnergyHead | None = (
            ManifoldEnergyHead(
                latent_dim=iqe_latent_dim,
                hidden_dim=energy_hidden_dim,
                use_spectral_norm=True,
            )
            if self.use_manifold_energy
            else None
        )

    def _local_ball_gate(self, l2_dist: torch.Tensor) -> torch.Tensor:
        """Compute smooth [0, 1] ramp outside `local_ball_radius`."""
        return torch.clamp(
            (l2_dist - self.local_ball_radius) / max(self.local_ball_radius, 1e-6),
            min=0.0,
            max=1.0,
        )

    def _combine_distance(
        self, diff: torch.Tensor, q_val: torch.Tensor
    ) -> torch.Tensor:
        """Combine IQE head cost with Euclidean base and optional exact-max or ball gating."""
        if self.combine_mode == "max_l2":
            l2_dist = torch.linalg.norm(diff, dim=-1)
            if self.local_ball_radius > 0.0:
                gate = self._local_ball_gate(l2_dist)
                return l2_dist + gate * F.relu(self.q_weight * q_val - l2_dist)
            return torch.maximum(l2_dist, self.q_weight * q_val)
        if self.residual_l2:
            l2_dist = torch.linalg.norm(diff, dim=-1)
            if self.local_ball_radius > 0.0:
                gate = self._local_ball_gate(l2_dist)
                return l2_dist + self.q_weight * gate * q_val
            return l2_dist + self.q_weight * q_val
        if self.l2_blend > 0.0:
            mse = diff.pow(2).mean(dim=-1)
            return self.q_weight * q_val + self.l2_blend * mse
        return self.q_weight * q_val

    def distance(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """Evaluate pairwise distance d(z_a -> z_b) matching criterion semantics."""
        if self.symmetrize_iqe:
            q_val = 0.5 * (self.q_head(z_a, z_b) + self.q_head(z_b, z_a))
        else:
            q_val = self.q_head(z_a, z_b)
        diff = z_a.float() - z_b.float()
        return self._combine_distance(diff, q_val)

    def criterion(self, info_dict: dict[str, Any]) -> torch.Tensor:
        """Score CEM candidates using zero-graph IQE (or MAQ-LeWM) distance."""
        if not self.use_quasimetric:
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

        use_feas = self.step_feasibility_weight > 0.0 and pred_emb.shape[2] >= 2
        if use_feas:
            u_seq = self.q_head.encode_quasimetric(pred_emb)  # (B, S, T, K, M)
            u_t = u_seq[:, :, -1]
        else:
            u_t = self.q_head.encode_quasimetric(z_t)  # (B, S, K, M)

        u_g = self.q_head.encode_quasimetric(z_g).unsqueeze(1)  # (B, 1, K, M)
        q_cost = self.q_head.distance_from_coords(u_t, u_g)  # (B, S)
        if self.symmetrize_iqe:
            q_cost = 0.5 * (q_cost + self.q_head.distance_from_coords(u_g, u_t))
        diff = z_t.float() - z_g.float().unsqueeze(1)
        cost = self._combine_distance(diff, q_cost)

        gate = (
            self._local_ball_gate(torch.linalg.norm(diff, dim=-1))
            if self.local_ball_radius > 0.0
            else None
        )
        if use_feas:
            step_q = self.q_head.distance_from_coords(u_seq[:, :, :-1], u_seq[:, :, 1:])
            step_l2 = torch.linalg.norm(
                pred_emb[:, :, 1:].float() - pred_emb[:, :, :-1].float(), dim=-1
            )
            feas_pen = F.relu(step_q - step_l2).sum(dim=-1)
            if gate is not None:
                cost = cost + self.step_feasibility_weight * gate * feas_pen
            else:
                cost = cost + self.step_feasibility_weight * feas_pen

        if self.use_manifold_energy and self.m_head is not None and self.energy_weight > 0.0:
            e_t = self.m_head(z_t)
            if gate is not None:
                cost = cost + self.energy_weight * gate * e_t
            else:
                cost = cost + self.energy_weight * e_t
        return cost.to(dtype=pred_emb.dtype)
