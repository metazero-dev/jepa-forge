"""Offline unit tests for GeodesicLeWM."""

from __future__ import annotations

import math
import unittest

import torch
from torch import nn

from jepa_forge.models.geodesic_lewm import GeodesicLeWM


def _make_dummy_geodesic_model(
    *,
    query_k: int = 4,
    use_local_ball: bool = True,
    include_proj_residual: bool = True,
    use_geodesic: bool = True,
) -> GeodesicLeWM:
    return GeodesicLeWM(
        encoder=nn.Identity(),
        predictor=nn.Identity(),
        action_encoder=nn.Linear(2, 4),
        query_k=query_k,
        use_local_ball=use_local_ball,
        include_proj_residual=include_proj_residual,
        use_geodesic=use_geodesic,
    )


class TestGeodesicLeWM(unittest.TestCase):
    def test_folded_u_manifold_prefers_on_manifold_midpoint_and_caches_dijkstra(self) -> None:
        # Embed a 1D U-shaped curve in R^8 where the two arms fold close in ambient Euclidean space.
        # Parameter t in [0, pi]: x = cos(t), y = sin(t), plus slight z drift so arms stay separated locally.
        t = torch.linspace(0.0, math.pi, 128)
        bank = torch.zeros(128, 8)
        bank[:, 0] = 3.0 * torch.cos(t)
        bank[:, 1] = 3.0 * torch.sin(t)
        # Fold arms back so t=0 (goal at (+3, 0)) is close in ambient space to t=pi (x=-3? No, fold y-axis!).
        # Better: C-shape where t in [0, 1.85*pi] on radius 3 circle: t=0 is (+3,0), t=1.8*pi is near (+2.4, -1.7)
        # Ambient dist between t=0 and t=1.8*pi is small, while geodesic path goes around the whole circle!
        t_c = torch.linspace(0.0, 1.75 * math.pi, 128)
        bank = torch.zeros(128, 8)
        bank[:, 0] = 3.0 * torch.cos(t_c)
        bank[:, 1] = 3.0 * torch.sin(t_c)

        model = _make_dummy_geodesic_model(query_k=3, use_local_ball=True)
        model.set_geodesic_graph(bank, graph_k=4)

        # Non-persistent buffers must stay out of state_dict().
        self.assertNotIn("support_bank", model.state_dict())
        self.assertNotIn("support_bank_norm_sq", model.state_dict())
        self.assertNotIn("r_local", model.state_dict())
        self.assertNotIn("sigma", model.state_dict())

        goal_vec = bank[0]  # t=0 -> (+3, 0)
        on_arm_mid = bank[32]  # t=0.44*pi -> short geodesic along the arc
        wrong_arm = bank[-1]  # t=1.75*pi -> closer in ambient Euclidean space, far along manifold!

        # Verify the ambient trap exists (base LeWM MSE ranks wrong_arm BETTER than on_arm_mid).
        amb_mid = float(((on_arm_mid - goal_vec) ** 2).sum())
        amb_wrong = float(((wrong_arm - goal_vec) ** 2).sum())
        self.assertLess(amb_wrong, amb_mid)

        # GeodesicLeWM must rank on_arm_mid strictly BETTER (lower cost) than wrong_arm!
        pred = torch.stack([on_arm_mid, wrong_arm], dim=0).view(1, 2, 1, 8)
        goal = goal_vec.view(1, 1, 8)
        costs = model.criterion({"predicted_emb": pred, "goal_emb": goal})
        self.assertEqual(costs.shape, (1, 2))
        self.assertLess(float(costs[0, 0]), float(costs[0, 1]))
        self.assertEqual(model._cache_misses, 1)
        self.assertEqual(model._cache_hits, 0)

        # Second call with same goal must hit Dijkstra cache.
        _ = model.criterion({"predicted_emb": pred, "goal_emb": goal})
        self.assertEqual(model._cache_hits, 1)

    def test_local_ball_uses_exact_euclidean_and_zero_at_goal(self) -> None:
        t = torch.linspace(0.0, math.pi, 64)
        bank = torch.zeros(64, 4)
        bank[:, 0] = 2.0 * torch.cos(t)
        bank[:, 1] = 2.0 * torch.sin(t)

        model = _make_dummy_geodesic_model(query_k=3, use_local_ball=True)
        model.set_geodesic_graph(bank, graph_k=4, r_local=0.5)

        goal_vec = bank[0]
        near_goal = goal_vec + torch.tensor([0.05, 0.0, 0.0, 0.0])
        pred = torch.stack([goal_vec, near_goal], dim=0).view(1, 2, 1, 4)
        costs = model.criterion({"predicted_emb": pred, "goal_emb": goal_vec.view(1, 1, 4)})
        self.assertAlmostEqual(float(costs[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(costs[0, 1]), 0.05, places=5)

    def test_use_geodesic_false_matches_base_mse(self) -> None:
        bank = torch.randn(32, 6)
        model = _make_dummy_geodesic_model(use_geodesic=False)
        model.set_geodesic_graph(bank, graph_k=4)

        pred = torch.randn(1, 5, 4, 6)
        goal = torch.randn(1, 1, 6)
        expected = ((pred[:, :, -1:, :] - goal.unsqueeze(1).expand_as(pred)[:, :, -1:, :]) ** 2).sum(
            dim=(2, 3)
        )
        actual = model.criterion({"predicted_emb": pred, "goal_emb": goal})
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
