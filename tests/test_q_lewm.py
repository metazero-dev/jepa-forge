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
    local_ball_radius: float = 0.0,
    q_weight: float = 1.0,
    combine_mode: str = "legacy",
    use_manifold_energy: bool = False,
    energy_hidden_dim: int = 256,
    energy_weight: float = 0.0,
    step_feasibility_weight: float = 0.0,
    symmetrize_iqe: bool = False,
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
        local_ball_radius=local_ball_radius,
        q_weight=q_weight,
        combine_mode=combine_mode,
        use_manifold_energy=use_manifold_energy,
        energy_hidden_dim=energy_hidden_dim,
        energy_weight=energy_weight,
        step_feasibility_weight=step_feasibility_weight,
        symmetrize_iqe=symmetrize_iqe,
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
        assert torch.allclose(costs[:, 1], torch.zeros(256), atol=1e-5)

        # Save and reload with strict=True
        reloaded = _make_dummy_q_lewm(
            l2_blend=0.0, use_quasimetric=True, use_spectral_norm=True, residual_l2=True
        ).eval()
        reloaded.load_state_dict(model.state_dict(), strict=True)
        assert torch.allclose(reloaded.distance(z_a, z_b), d_ab, atol=1e-6)

    def test_local_ball_radius_gates_q_head_smoothly(self) -> None:
        torch.manual_seed(3)
        model = _make_dummy_q_lewm(
            l2_blend=0.0,
            use_quasimetric=True,
            use_spectral_norm=True,
            residual_l2=True,
            local_ball_radius=2.0,
            q_weight=1.0,
        ).eval()
        z_goal = torch.zeros(1, 16)
        z_inside = torch.zeros(1, 16)
        z_inside[0, 0] = 1.5  # L2 = 1.5 <= 2.0 -> gate == 0
        z_outside = torch.zeros(1, 16)
        z_outside[0, 0] = 5.0  # L2 = 5.0 >= 4.0 -> gate == 1

        d_in = model.distance(z_inside, z_goal)
        d_out = model.distance(z_outside, z_goal)
        assert torch.allclose(d_in, torch.tensor([1.5]), atol=1e-6)
        assert float(d_out.item()) > 5.0

    def test_max_cq_lewm_exact_quasimetric_and_reload(self) -> None:
        torch.manual_seed(4)
        model = _make_dummy_q_lewm(
            l2_blend=0.0,
            use_quasimetric=True,
            use_spectral_norm=True,
            residual_l2=False,
            q_weight=10.0,
            combine_mode="max_l2",
        ).eval()
        assert model.combine_mode == "max_l2"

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
        assert torch.any(torch.abs(d_ab - d_ba) > 1e-4)

        cand = torch.stack([z_a, z_b], dim=1).unsqueeze(2)
        costs = model.criterion({"predicted_emb": cand, "goal_emb": z_b})
        assert costs.shape == (256, 2)
        assert torch.allclose(costs[:, 0], d_ab, atol=1e-5)
        assert torch.allclose(costs[:, 1], torch.zeros(256), atol=1e-5)

        reloaded = _make_dummy_q_lewm(
            l2_blend=0.0,
            use_quasimetric=True,
            use_spectral_norm=True,
            residual_l2=False,
            q_weight=10.0,
            combine_mode="max_l2",
        ).eval()
        reloaded.load_state_dict(model.state_dict(), strict=True)
        assert reloaded.combine_mode == "max_l2"
        assert torch.allclose(reloaded.distance(z_a, z_b), d_ab, atol=1e-6)

    def test_max_l2_local_ball_and_manifold_energy_head(self) -> None:
        torch.manual_seed(5)
        model_no_e = _make_dummy_q_lewm(
            l2_blend=0.0,
            use_quasimetric=True,
            use_spectral_norm=True,
            residual_l2=False,
            local_ball_radius=2.0,
            q_weight=10.0,
            combine_mode="max_l2",
            use_manifold_energy=False,
            energy_weight=0.0,
        ).eval()
        assert model_no_e.m_head is None

        z_goal = torch.zeros(1, 16)
        z_in = torch.zeros(1, 16)
        z_in[0, 0] = 1.5  # <= 2.0 -> exact L2
        z_out = torch.zeros(1, 16)
        z_out[0, 0] = 5.0  # >= 4.0 -> gate == 1 -> max(L2, 10 * q)

        assert torch.allclose(model_no_e.distance(z_in, z_goal), torch.tensor([1.5]), atol=1e-6)
        expected_out = torch.maximum(
            torch.tensor([5.0]), 10.0 * model_no_e.q_head(z_out, z_goal)
        )
        assert torch.allclose(model_no_e.distance(z_out, z_goal), expected_out, atol=1e-5)

        model_e = _make_dummy_q_lewm(
            l2_blend=0.0,
            use_quasimetric=True,
            use_spectral_norm=True,
            residual_l2=False,
            local_ball_radius=2.0,
            q_weight=10.0,
            combine_mode="max_l2",
            use_manifold_energy=True,
            energy_hidden_dim=32,
            energy_weight=1.0,
        ).eval()
        assert model_e.m_head is not None
        # Share q_head weights to isolate strictly non-negative m_head contribution
        model_e.q_head.load_state_dict(model_no_e.q_head.state_dict())

        cand = torch.stack([z_in, z_out], dim=1).unsqueeze(2)  # (1, 2, 1, 16)
        cost_no_e = model_no_e.criterion({"predicted_emb": cand, "goal_emb": z_goal})
        cost_e = model_e.criterion({"predicted_emb": cand, "goal_emb": z_goal})
        assert torch.allclose(cost_e[:, 0], torch.tensor([1.5]), atol=1e-6)
        assert float(cost_e[0, 1].item()) > float(cost_no_e[0, 1].item())

        reloaded = _make_dummy_q_lewm(
            l2_blend=0.0,
            use_quasimetric=True,
            use_spectral_norm=True,
            residual_l2=False,
            local_ball_radius=2.0,
            q_weight=10.0,
            combine_mode="max_l2",
            use_manifold_energy=True,
            energy_hidden_dim=32,
            energy_weight=1.0,
        ).eval()
        reloaded.load_state_dict(model_e.state_dict(), strict=True)
        assert torch.allclose(
            reloaded.criterion({"predicted_emb": cand, "goal_emb": z_goal}), cost_e, atol=1e-6
        )

    def test_step_feasibility_penalty_zero_for_constant_and_nonnegative(self) -> None:
        torch.manual_seed(6)
        base = _make_dummy_q_lewm(
            l2_blend=0.0,
            use_quasimetric=True,
            use_spectral_norm=True,
            residual_l2=False,
            local_ball_radius=2.0,
            q_weight=1.0,
            combine_mode="max_l2",
            step_feasibility_weight=0.0,
        ).eval()
        feas = _make_dummy_q_lewm(
            l2_blend=0.0,
            use_quasimetric=True,
            use_spectral_norm=True,
            residual_l2=False,
            local_ball_radius=2.0,
            q_weight=1.0,
            combine_mode="max_l2",
            step_feasibility_weight=0.5,
        ).eval()
        feas.q_head.load_state_dict(base.q_head.state_dict())

        z_goal = torch.zeros(1, 16)
        z_far = torch.zeros(1, 16)
        z_far[0, 0] = 5.0
        # Constant rollout z_far -> z_far -> z_far: step_q == 0 == step_l2 -> zero penalty
        const_seq = z_far.view(1, 1, 1, 16).expand(1, 1, 3, 16).clone()
        assert torch.allclose(
            feas.criterion({"predicted_emb": const_seq, "goal_emb": z_goal}),
            base.criterion({"predicted_emb": const_seq, "goal_emb": z_goal}),
            atol=1e-6,
        )

        # Non-constant rollout outside local_ball_radius -> feas >= base
        mid = torch.randn(1, 16)
        dyn_out = torch.stack([z_far, mid, z_far], dim=1).unsqueeze(0)  # (1, 1, 3, 16)
        cost_base_out = base.criterion({"predicted_emb": dyn_out, "goal_emb": z_goal})
        cost_feas_out = feas.criterion({"predicted_emb": dyn_out, "goal_emb": z_goal})
        assert torch.all(cost_feas_out >= cost_base_out - 1e-6)

        # Non-constant rollout ending inside local_ball_radius -> gate == 0 -> exact match
        z_in = torch.zeros(1, 16)
        z_in[0, 0] = 1.5
        dyn_in = torch.stack([z_far, mid, z_in], dim=1).unsqueeze(0)
        assert torch.allclose(
            feas.criterion({"predicted_emb": dyn_in, "goal_emb": z_goal}),
            base.criterion({"predicted_emb": dyn_in, "goal_emb": z_goal}),
            atol=1e-6,
        )

        reloaded = _make_dummy_q_lewm(
            l2_blend=0.0,
            use_quasimetric=True,
            use_spectral_norm=True,
            residual_l2=False,
            local_ball_radius=2.0,
            q_weight=1.0,
            combine_mode="max_l2",
            step_feasibility_weight=0.5,
        ).eval()
        reloaded.load_state_dict(feas.state_dict(), strict=True)
        assert torch.allclose(
            reloaded.criterion({"predicted_emb": dyn_out, "goal_emb": z_goal}),
            cost_feas_out,
            atol=1e-6,
        )

    def test_symmetrize_iqe_enforces_exact_symmetry_and_reload(self) -> None:
        torch.manual_seed(7)
        model = _make_dummy_q_lewm(
            l2_blend=0.0,
            use_quasimetric=True,
            use_spectral_norm=True,
            residual_l2=False,
            q_weight=10.0,
            combine_mode="max_l2",
            symmetrize_iqe=True,
        ).eval()
        assert model.symmetrize_iqe is True

        z_a = torch.randn(128, 16)
        z_b = torch.randn(128, 16)
        z_c = torch.randn(128, 16)

        d_ab = model.distance(z_a, z_b)
        d_ba = model.distance(z_b, z_a)
        d_bc = model.distance(z_b, z_c)
        d_ac = model.distance(z_a, z_c)
        l2_ab = torch.linalg.norm(z_a - z_b, dim=-1)

        assert torch.allclose(d_ab, d_ba, atol=1e-6)
        assert torch.all(d_ab >= l2_ab - 1e-5)
        assert torch.all(d_ac <= d_ab + d_bc + 1e-4)

        cand = torch.stack([z_a, z_b], dim=1).unsqueeze(2)
        costs = model.criterion({"predicted_emb": cand, "goal_emb": z_b})
        assert torch.allclose(costs[:, 0], d_ab, atol=1e-5)

        reloaded = _make_dummy_q_lewm(
            l2_blend=0.0,
            use_quasimetric=True,
            use_spectral_norm=True,
            residual_l2=False,
            q_weight=10.0,
            combine_mode="max_l2",
            symmetrize_iqe=True,
        ).eval()
        reloaded.load_state_dict(model.state_dict(), strict=True)
        assert reloaded.symmetrize_iqe is True
        assert torch.allclose(reloaded.distance(z_a, z_b), d_ab, atol=1e-6)
