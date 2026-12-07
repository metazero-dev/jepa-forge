"""Unit tests for jepa_forge.diagnostics."""

import unittest

import numpy as np

from jepa_forge.diagnostics import (
    effective_rank,
    epps_pulley_1d,
    isotropy_metrics,
    planning_shortcut_metrics,
    rollout_drift_metrics,
    sliced_gaussianity,
)


class TestDiagnostics(unittest.TestCase):
    def test_isotropic_gaussian_geometry_and_slices(self) -> None:
        rng = np.random.default_rng(42)
        emb = rng.normal(size=(2000, 32))

        iso = isotropy_metrics(emb)
        self.assertGreater(iso["rank_ratio"], 0.8)
        self.assertAlmostEqual(iso["std_mean"], 1.0, delta=0.1)

        sg = sliced_gaussianity(emb, num_random_slices=64, top_k=4, seed=7)
        self.assertLess(sg["random_mean"], 0.05)
        self.assertLess(abs(sg["blind_spot_gap"]), 0.05)

    def test_hidden_axis_collapse_triggers_blind_spot_gap(self) -> None:
        rng = np.random.default_rng(123)
        emb = rng.normal(size=(2000, 32))
        emb[:, -1] = 0.0  # Collapse a single hidden dimension.

        sg = sliced_gaussianity(emb, num_random_slices=64, top_k=4, seed=11)
        self.assertGreater(sg["minor_max"], 0.35)
        self.assertGreater(sg["blind_spot_gap"], 0.3)
        self.assertGreater(sg["minor_max"], sg["random_mean"] * 5.0)

    def test_rank_deficient_embeddings_have_low_effective_rank(self) -> None:
        rng = np.random.default_rng(99)
        low_rank_factors = rng.normal(size=(500, 3))
        proj = rng.normal(size=(3, 32))
        emb = low_rank_factors @ proj

        erank = effective_rank(emb)
        self.assertLess(erank, 3.1)
        self.assertGreater(erank, 1.5)

    def test_rollout_drift_exact_and_growing(self) -> None:
        rng = np.random.default_rng(5)
        true_latents = rng.normal(size=(8, 6, 16))

        exact = rollout_drift_metrics(true_latents, true_latents)
        self.assertAlmostEqual(exact["mean_mse"], 0.0, places=12)
        for cos_val in exact["per_step_cosine"]:
            self.assertAlmostEqual(cos_val, 1.0, places=12)

        # Inject error that grows steeply with rollout horizon.
        noise = rng.normal(size=(8, 6, 16))
        scale = np.array([0.05, 0.1, 0.2, 0.4, 0.8, 1.5])[None, :, None]
        drifting_pred = true_latents + scale * noise

        drift = rollout_drift_metrics(drifting_pred, true_latents)
        self.assertGreater(drift["drift_ratio"], 5.0)
        self.assertGreater(drift["terminal_mse"], drift["per_step_mse"][0])

    def test_planning_shortcut_metrics(self) -> None:
        rng = np.random.default_rng(21)
        # Support manifold lies on two clusters along axis 0 around x <= 0 or x >= 4,
        # or simply a thin noisy ring/curve; here a 1D curve y = 0 in R^8, plus x in [-2, 2].
        # Put support on a circle of radius 5 in (x, y) plane; straight line shortcut cuts through origin.
        angles = np.linspace(0.0, np.pi, 400)
        support = np.zeros((400, 8))
        support[:, 0] = 5.0 * np.cos(angles)
        support[:, 1] = 5.0 * np.sin(angles)
        support += rng.normal(scale=0.05, size=support.shape)

        # On-manifold trajectory follows the semicircle.
        traj_angles = np.linspace(0.0, np.pi, 6)
        on_manifold = np.zeros((6, 8))
        on_manifold[:, 0] = 5.0 * np.cos(traj_angles)
        on_manifold[:, 1] = 5.0 * np.sin(traj_angles)
        on_res = planning_shortcut_metrics(on_manifold, support, k=5)
        self.assertLess(on_res["shortcut_ratio"], 2.0)

        # Off-manifold shortcut cuts straight through the origin between (+5, 0) and (-5, 0).
        shortcut = np.zeros((6, 8))
        shortcut[:, 0] = np.linspace(5.0, -5.0, 6)
        off_res = planning_shortcut_metrics(shortcut, support, k=5)
        self.assertGreater(off_res["shortcut_ratio"], 5.0)

    def test_epps_pulley_rejects_degenerate_constant(self) -> None:
        zeros = np.zeros(1000)
        normal = np.random.default_rng(0).normal(size=1000)
        self.assertGreater(epps_pulley_1d(zeros), 0.35)
        self.assertLess(epps_pulley_1d(normal), 0.05)


if __name__ == "__main__":
    unittest.main()
