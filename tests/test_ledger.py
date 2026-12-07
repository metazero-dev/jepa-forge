"""Unit tests for jepa_forge.ledger."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from jepa_forge.ledger import (
    config_hash,
    load_and_validate_run,
    record_run,
)


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True)


class TestLedger(unittest.TestCase):
    def test_config_hash_is_order_independent(self) -> None:
        cfg_a = {"lr": 1e-3, "nested": {"b": 2, "a": 1}, "seed": 42}
        cfg_b = {"seed": 42, "nested": {"a": 1, "b": 2}, "lr": 1e-3}
        self.assertEqual(config_hash(cfg_a), config_hash(cfg_b))
        self.assertEqual(len(config_hash(cfg_a)), 12)

    def test_record_run_unborn_head_and_require_clean_git(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.email", "test@example.com")
            _git(repo, "config", "user.name", "Test User")

            exp_dir = repo / "experiments" / "exp_001"

            # Unborn HEAD should fail when require_clean_git=True.
            with self.assertRaises(RuntimeError):
                record_run(
                    exp_dir=exp_dir,
                    exp_id="exp_001",
                    config={"lr": 1e-3},
                    metrics={"success_rate": 0.5},
                    seed=0,
                    wall_clock_sec=12.5,
                    require_clean_git=True,
                    repo_root=repo,
                )

            # Unborn HEAD succeeds when require_clean_git=False (screening mode).
            metrics_path = record_run(
                exp_dir=exp_dir,
                exp_id="exp_001",
                config={"lr": 1e-3},
                metrics={"success_rate": 0.5},
                seed=0,
                wall_clock_sec=12.5,
                gpu_name="RTX 5060 Ti",
                require_clean_git=False,
                repo_root=repo,
            )
            loaded = load_and_validate_run(metrics_path)
            self.assertEqual(loaded["git"]["commit_sha"], "UNCOMMITTED")
            self.assertFalse(loaded["git"]["dirty"])
            self.assertEqual(loaded["exp_id"], "exp_001")

            # Commit files cleanly; now require_clean_git=True should pass when writing outside repo
            # or wait—if metrics.json is written inside repo after clean check, check passes!
            (repo / "README.md").write_text("init\n", encoding="utf-8")
            _git(repo, "add", "README.md", "experiments/exp_001/metrics.json")
            _git(repo, "commit", "-m", "initial commit")

            # Clean repo passes require_clean_git=True when writing to an external output dir.
            clean_out = Path(tmp) / "clean_out"
            # Wait: clean_out inside repo would be untracked AFTER record_run, not before!
            # Before record_run, repo is completely clean:
            clean_path = record_run(
                exp_dir=repo / "experiments" / "exp_002",
                exp_id="exp_002",
                config={"lr": 1e-3},
                metrics={"success_rate": 0.75},
                seed=1,
                wall_clock_sec=20.0,
                require_clean_git=True,
                repo_root=repo,
            )
            validated = load_and_validate_run(clean_path)
            self.assertFalse(validated["git"]["dirty"])
            self.assertNotEqual(validated["git"]["commit_sha"], "UNCOMMITTED")

            # Now repo is dirty because exp_002/metrics.json is untracked; next clean-required run fails.
            with self.assertRaises(RuntimeError):
                record_run(
                    exp_dir=repo / "experiments" / "exp_003",
                    exp_id="exp_003",
                    config={"lr": 1e-3},
                    metrics={"success_rate": 0.8},
                    seed=2,
                    wall_clock_sec=21.0,
                    require_clean_git=True,
                    repo_root=repo,
                )


if __name__ == "__main__":
    unittest.main()
