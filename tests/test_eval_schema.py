"""Unit tests for eval/schema.json validation and baseline evaluation dispatch."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import yaml

from jepa_forge.ledger import validate_eval_metrics
from jepa_forge.run import dispatch_config, load_config, main


def _sample_eval_metrics() -> dict[str, Any]:
    return {
        "env": "TwoRoom",
        "seed": 0,
        "success_rate": 0.86,
        "rollout_drift": {
            "mean_mse": 0.12,
            "terminal_mse": 0.25,
            "drift_ratio": 2.4,
            "per_step_mse": [0.05, 0.09, 0.14, 0.19, 0.25],
            "per_step_cosine": [0.98, 0.95, 0.91, 0.87, 0.82],
        },
        "latent_diagnostics": {
            "effective_rank": 42.5,
            "rank_ratio": 42.5 / 192.0,
            "std_mean": 0.95,
            "std_min": 0.42,
            "std_max": 1.31,
            "off_diag_cov_norm": 1.85,
            "random_mean": 0.015,
            "random_max": 0.041,
            "principal_max": 0.092,
            "minor_max": 0.118,
            "blind_spot_gap": 0.103,
        },
        "planning_shortcut": {
            "max_nn_dist": 1.42,
            "terminal_nn_dist": 0.88,
            "shortcut_ratio": 1.61,
            "per_step_nn_dist": [0.15, 0.62, 1.42, 1.11, 0.94, 0.88],
        },
        "compute": {
            "wall_clock_sec": 34.2,
            "peak_vram_mb": 412.5,
            "param_count": 15234560,
            "gpu_name": "NVIDIA GeForce RTX 5060 Ti",
        },
    }


class TestEvalSchema(unittest.TestCase):
    def test_valid_eval_metrics_passes(self) -> None:
        validate_eval_metrics(_sample_eval_metrics())

    def test_invalid_env_or_bounds_raises(self) -> None:
        bad_env = _sample_eval_metrics()
        bad_env["env"] = "UnknownEnv"
        with self.assertRaises(ValueError):
            validate_eval_metrics(bad_env)

        bad_sr = _sample_eval_metrics()
        bad_sr["success_rate"] = 1.25
        with self.assertRaises(ValueError):
            validate_eval_metrics(bad_sr)

        bad_seed = _sample_eval_metrics()
        bad_seed["seed"] = True  # bool must not pass integer check
        with self.assertRaises(ValueError):
            validate_eval_metrics(bad_seed)

    def test_missing_nested_field_raises(self) -> None:
        missing_drift = copy.deepcopy(_sample_eval_metrics())
        del missing_drift["rollout_drift"]["drift_ratio"]
        with self.assertRaises(ValueError):
            validate_eval_metrics(missing_drift)

        missing_diag = copy.deepcopy(_sample_eval_metrics())
        del missing_diag["latent_diagnostics"]["blind_spot_gap"]
        with self.assertRaises(ValueError):
            validate_eval_metrics(missing_diag)

    def test_run_config_loading_and_mocked_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "test_cfg.yaml"
            cfg_path.write_text(
                yaml.safe_dump({"task": "eval_tworoom", "env": "TwoRoom", "seed": 42}),
                encoding="utf-8",
            )
            loaded = load_config(cfg_path)
            self.assertEqual(loaded["seed"], 42)

            fake_runner = mock.MagicMock()
            expected_out = Path(tmp) / "metrics.json"
            fake_runner.run_from_config.return_value = expected_out
            with mock.patch("jepa_forge.run._load_module", return_value=fake_runner) as loader:
                out = dispatch_config(loaded, config_path=cfg_path, repo_root=Path(tmp))
                self.assertEqual(out, expected_out)
                loader.assert_called_once()
                fake_runner.run_from_config.assert_called_once_with(
                    loaded, config_path=cfg_path, repo_root=Path(tmp)
                )

            with mock.patch("jepa_forge.run.dispatch_config", return_value=expected_out) as disp:
                rc = main(["--config", str(cfg_path)])
                self.assertEqual(rc, 0)
                disp.assert_called_once()

            with self.assertRaises(ValueError):
                dispatch_config({"task": "unknown_task", "env": "TwoRoom"})

            bench_cfg = {"task": "eval_benchmark", "env": "Push-T", "seed": 42}
            with mock.patch("jepa_forge.run._load_module", return_value=fake_runner) as loader:
                out = dispatch_config(bench_cfg, config_path=cfg_path, repo_root=Path(tmp))
                self.assertEqual(out, expected_out)
                self.assertEqual(loader.call_args[0][0], "jepa_forge_eval_benchmark")


if __name__ == "__main__":
    unittest.main()
