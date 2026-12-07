"""Reproducible experiment ledger for git-pinned ScientistTwo run tracking."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "0.1.0"
DEFAULT_EVAL_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "eval" / "schema.json"
REQUIRED_RUN_KEYS = (
    "schema_version",
    "exp_id",
    "timestamp_utc",
    "git",
    "config_hash",
    "seed",
    "wall_clock_sec",
    "metrics",
)


def _run_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def get_git_metadata(repo_root: Path | str | None = None) -> dict[str, Any]:
    """Collect commit SHA, branch name, and dirty state for a git repository."""
    root = Path(repo_root) if repo_root is not None else Path.cwd()

    head_res = _run_git(root, "rev-parse", "HEAD")
    commit_sha = head_res.stdout.strip() if head_res.returncode == 0 else "UNCOMMITTED"

    branch_res = _run_git(root, "rev-parse", "--abbrev-ref", "HEAD")
    if branch_res.returncode == 0:
        branch = branch_res.stdout.strip()
    else:
        sym_res = _run_git(root, "symbolic-ref", "--short", "HEAD")
        branch = sym_res.stdout.strip() if sym_res.returncode == 0 else "UNKNOWN"

    status_res = _run_git(root, "status", "--porcelain")
    dirty = True if status_res.returncode != 0 else bool(status_res.stdout.strip())

    return {
        "commit_sha": commit_sha,
        "dirty": dirty,
        "branch": branch,
    }


def config_hash(config: dict[str, Any]) -> str:
    """Compute a deterministic 12-char SHA-256 hash of a configuration dictionary."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def record_run(
    exp_dir: Path | str,
    exp_id: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    seed: int,
    wall_clock_sec: float,
    gpu_name: str | None = None,
    require_clean_git: bool = False,
    repo_root: Path | str | None = None,
) -> Path:
    """Validate and write a reproducible metrics.json artifact for an experiment run."""
    if not exp_id or not isinstance(exp_id, str):
        raise ValueError("exp_id must be a non-empty string.")
    if not isinstance(config, dict):
        raise ValueError("config must be a dict.")
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be a dict.")
    if wall_clock_sec < 0:
        raise ValueError("wall_clock_sec must be non-negative.")

    out_dir = Path(exp_dir)
    root = Path(repo_root) if repo_root is not None else out_dir
    git_meta = get_git_metadata(root)

    if require_clean_git and (git_meta["dirty"] or git_meta["commit_sha"] == "UNCOMMITTED"):
        raise RuntimeError(
            f"Clean git commit required for promoted run '{exp_id}', "
            f"but got commit_sha={git_meta['commit_sha']} dirty={git_meta['dirty']}."
        )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "exp_id": exp_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_meta,
        "config_hash": config_hash(config),
        "config": config,
        "seed": int(seed),
        "wall_clock_sec": float(wall_clock_sec),
        "gpu_name": gpu_name,
        "metrics": metrics,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return metrics_path


def load_and_validate_run(metrics_path: Path | str) -> dict[str, Any]:
    """Load metrics.json and verify all mandatory ScientistTwo ledger fields."""
    path = Path(metrics_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}.")

    missing = [key for key in REQUIRED_RUN_KEYS if key not in data]
    if missing:
        raise ValueError(f"Missing mandatory ledger keys in {path}: {missing}")

    git_meta = data["git"]
    if not isinstance(git_meta, dict) or not {"commit_sha", "dirty", "branch"}.issubset(git_meta):
        raise ValueError(f"Invalid 'git' metadata in {path}.")
    if not isinstance(data["metrics"], dict):
        raise ValueError(f"Expected 'metrics' to be a dict in {path}.")

    return data


def _validate_schema_node(value: Any, schema: dict[str, Any], path: str) -> None:
    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(value, dict):
            raise ValueError(f"Expected object at '{path}', got {type(value).__name__}.")
        for req_key in schema.get("required", []):
            if req_key not in value:
                raise ValueError(f"Missing required field '{path}.{req_key}'.")
        props = schema.get("properties", {})
        for key, prop_schema in props.items():
            if key in value:
                _validate_schema_node(value[key], prop_schema, f"{path}.{key}")
    elif expected_type == "array":
        if not isinstance(value, list):
            raise ValueError(f"Expected array at '{path}', got {type(value).__name__}.")
        item_schema = schema.get("items")
        if item_schema is not None:
            for idx, item in enumerate(value):
                _validate_schema_node(item, item_schema, f"{path}[{idx}]")
    elif expected_type == "string":
        if not isinstance(value, str):
            raise ValueError(f"Expected string at '{path}', got {type(value).__name__}.")
    elif expected_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"Expected integer at '{path}', got {type(value).__name__}.")
    elif expected_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Expected number at '{path}', got {type(value).__name__}.")
        if not math.isfinite(float(value)):
            raise ValueError(f"Expected finite number at '{path}', got {value}.")

    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"Invalid value at '{path}': {value!r} not in {schema['enum']}.")
    if "minimum" in schema and float(value) < float(schema["minimum"]):
        raise ValueError(f"Value at '{path}' ({value}) < minimum {schema['minimum']}.")
    if "maximum" in schema and float(value) > float(schema["maximum"]):
        raise ValueError(f"Value at '{path}' ({value}) > maximum {schema['maximum']}.")


def validate_eval_metrics(
    metrics: dict[str, Any],
    schema_path: Path | str | None = None,
) -> None:
    """Validate canonical evaluation metrics against eval/schema.json."""
    resolved = Path(schema_path) if schema_path is not None else DEFAULT_EVAL_SCHEMA_PATH
    if not resolved.exists():
        raise FileNotFoundError(f"Evaluation schema not found at {resolved}.")
    schema = json.loads(resolved.read_text(encoding="utf-8"))
    if schema.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Ledger schema_version ({SCHEMA_VERSION}) != eval schema_version ({schema.get('schema_version')})."
        )
    _validate_schema_node(metrics, schema, "metrics")
