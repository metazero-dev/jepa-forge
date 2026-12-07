"""Unified CLI entrypoint for jepa-forge reproducible runs (local and Colab)."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

import yaml


def _load_module(module_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {file_path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(config_path: Path | str) -> dict[str, Any]:
    """Load a YAML or JSON experiment/evaluation configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config file {path}, got {type(data).__name__}.")
    return data


def dispatch_config(
    cfg: dict[str, Any],
    *,
    config_path: Path | None = None,
    repo_root: Path | None = None,
) -> Path:
    """Dispatch a loaded config dictionary to the appropriate evaluation or training runner."""
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    task = cfg.get("task")
    env = cfg.get("env")

    if task == "eval_tworoom" or (task is None and env == "TwoRoom"):
        runner = _load_module("jepa_forge_eval_tworoom", root / "eval" / "tworoom.py")
        return runner.run_from_config(cfg, config_path=config_path, repo_root=root)

    if task == "eval_benchmark":
        runner = _load_module("jepa_forge_eval_benchmark", root / "eval" / "benchmark.py")
        return runner.run_from_config(cfg, config_path=config_path, repo_root=root)

    raise ValueError(f"Unsupported task/env configuration: task={task!r}, env={env!r}.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a reproducible jepa-forge job from config.")
    parser.add_argument("--config", required=True, help="Path to YAML/JSON run config.")
    args = parser.parse_args(argv)

    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)
    out_path = dispatch_config(cfg, config_path=config_path)
    print(f"[jepa_forge.run] Recorded metrics to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
