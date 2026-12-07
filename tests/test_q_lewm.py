"""Unit tests for IQEHead quasimetric axioms and QLeWM criterion."""

from __future__ import annotations

import torch
from torch import nn

from jepa_forge.models.q_lewm import IQEHead, QLeWM


def _make_dummy_q_lewm(
    *,
    l2_blend: float = 0.05,
    use_quasimetric: bool = True,
    use_spectral_norm: bool = False,
    residual_l2: bool = False,
) -> QLeWM:
    return QLeWM(
        encoder=nn.Identity(),
        predictor=nn.Identity(),
        action_encoder=nn.Linear(2, 4),
        iqe_latent_dim=16,
        iqe_hidden_dim=32,
        iqe_num_components=8,
        iqe_group_size=4,
        l2_blend=l2_blend,
        use_quasimetric=use_quasimetric,
        use_spectral_norm=use_spectral_norm,
        residual_l2=residual_l2,
    )


class TestQLeWM:
    def test_iqe_satisfies_quasimetric_axioms_and_asymmetry(self) -> None:
        torch.manual_seed(0)
        head = IQEHead(latent_dim=16, hidden_dim=32, num_components=8, group_size=4)
        z_a = torch.randn(1000, 16)
        z_b = torch.randn(1000, 16)
        z_c = torch.randn(1000, 16)

        d_aa = head(z_a, z_a)
        d_ab = head(z_a, z_b)
        d_ba = head(z_b, z_a)
        d_bc = head(z_b, z_c)
        d_ac = head(z_a, z_c)

        # Non-negativity & self-identity
        assert torch.all(d_ab >= 0.0)
        assert torch.allclose(d_aa, torch.zeros_like(d_aa), atol=1e-6)
        # Strict triangle inequality: d(a, c) <= d(a, b) + d(b, c)
        assert torch.all(d_ac <= d_ab + d_bc + 1e-5)
        # Asymmetry on generic random pairs
        assert not torch.allclose(d_ab, d_ba, atol=1e-4)

    def test_qlewm_criterion_shape_finiteness_and_goal_zero(self) -> None:
        torch.manual_seed(1)
        model = _make_dummy_q_lewm(l2_blend=0.05, use_quasimetric=True)
        z_goal = torch.randn(2, 16)
        cand = torch.stack([z_goal, torch.randn(2, 16), torch.randn(2, 16)], dim=1).unsqueeze(2)
        costs = model.criterion({"predicted_emb": cand, "goal_emb": z_goal})
        assert costs.shape == (2, 3)
        assert torch.isfinite(costs).all()
        assert torch.allclose(costs[:, 0], torch.zeros(2), atol=1e-6)

    def test_cq_lewm_spectral_norm_residual_axioms_and_state_dict_reload(self) -> None:
        torch.manual_seed(2)
        model = _make_dummy_q_lewm(
            l2_blend=0.0, use_quasimetric=True, use_spectral_norm=True, residual_l2=True
        ).eval()
        z_a = torch.randn(256, 16)
        z_b = torch.randn(256, 16)
        z_c = torch.randn(256, 16)

        d_aa = model.distance(z_a, z_a)
        d_ab = model.distance(z_a, z_b)
        d_ba = model.distance(z_b, z_a)
        d_bc = model.distance(z_b, z_c)
        d_ac = model.distance(z_a, z_c)
        l2_ab = torch.linalg.norm(z_a - z_b, dim=-1)

        assert torch.all(d_ab >= 0.0)
        assert torch.allclose(d_aa, torch.zeros_like(d_aa), atol=1e-6)
        assert torch.all(d_ab >= l2_ab - 1e-5)
        assert torch.all(d_ac <= d_ab + d_bc + 1e-4)
        assert not torch.allclose(d_ab, d_ba, atol=1e-4)

        cand = torch.stack([z_a, z_b], dim=1).unsqueeze(2)  # (256, 2, 1, 16)
        costs = model.criterion({"predicted_emb": cand, "goal_emb": z_b})
        assert costs.shape == (256, 2)
        assert torch.allclose(costs[:, 0], d_ab, atol=1e-5)
        assert torch.allclose(costs[:, 1], torch.zeros(256), atol=1e-6)

        # Save and reload with strict=True
        reloaded = _make_dummy_q_lewm(
            l2_blend=0.0, use_quasimetric=True, use_spectral_norm=True, residual_l2=True
        ).eval()
        reloaded.load_state_dict(model.state_dict(), strict=True)
        assert torch.allclose(reloaded.distance(z_a, z_b), d_ab, atol=1e-6)
