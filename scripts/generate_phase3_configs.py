"""Generate all clean-git Phase 3 multi-seed and OFAT ablation YAML configs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG_DIR = ROOT / "experiments" / "006_multiseed_max_cq" / "configs"

TEMPLATES = {
    "tworoom_h25": ROOT / "experiments" / "004c_max_cq_lewm" / "config_tworoom_h25.yaml",
    "tworoom_h50": ROOT / "experiments" / "004c_max_cq_lewm" / "config_tworoom_h50.yaml",
    "tworoom_ood": ROOT / "experiments" / "004c_max_cq_lewm" / "config_tworoom_ood.yaml",
    "pusht_h25": ROOT / "experiments" / "004c_max_cq_lewm" / "config_pusht_h25.yaml",
    "pusht_h50": ROOT / "experiments" / "004c_max_cq_lewm" / "config_pusht_h50.yaml",
    "cube_h25": ROOT / "experiments" / "004c_max_cq_lewm" / "config_cube_h25.yaml",
    "cube_h50": ROOT / "experiments" / "004c_max_cq_lewm" / "config_cube_h50.yaml",
}


def _emit(run_id: str, template_key: str, seed: int, ckpt_dir: str) -> None:
    cfg: dict[str, Any] = yaml.safe_load(TEMPLATES[template_key].read_text(encoding="utf-8"))
    cfg["exp_id"] = f"exp006_{run_id}"
    cfg["seed"] = int(seed)
    cfg["checkpoint_dir"] = ckpt_dir
    cfg["output_dir"] = f"outputs/exp006_multiseed/{run_id}"
    cfg["require_clean_git"] = True
    out_path = CFG_DIR / f"{run_id}.yaml"
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def main() -> int:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    for stale in CFG_DIR.glob("*.yaml"):
        stale.unlink()

    seeds = (42, 43, 44)
    # 1. TwoRoom, Push-T, OGBench-Cube multi-seed evaluations
    env_specs = {
        "tworoom_h25": ("checkpoints/lewm-tworooms", "checkpoints/exp002_geodesic_cem", "tworoom"),
        "tworoom_h50": ("checkpoints/lewm-tworooms", "checkpoints/exp002_geodesic_cem", "tworoom"),
        "tworoom_ood": ("checkpoints/lewm-tworooms", "checkpoints/exp002_geodesic_cem", "tworoom"),
        "pusht_h25": ("checkpoints/lewm-pusht", "checkpoints/ngc_pusht", "pusht"),
        "pusht_h50": ("checkpoints/lewm-pusht", "checkpoints/ngc_pusht", "pusht"),
        "cube_h25": ("checkpoints/lewm-cube", "checkpoints/ngc_cube", "cube"),
        "cube_h50": ("checkpoints/lewm-cube", "checkpoints/ngc_cube", "cube"),
    }

    count = 0
    for split, (lewm_ckpt, ngc_ckpt, ckpt_env) in env_specs.items():
        for s in seeds:
            # LeWM-L2 s42 is already locked cleanly in results/baselines.json
            if s != 42:
                _emit(f"lewm_{split}_s{s}", split, s, lewm_ckpt)
                count += 1
            # NGC s42 is already locked for all except tworoom_h25 (Exp 002 was locked without baselines.json entry)
            if s != 42 or split == "tworoom_h25":
                _emit(f"ngc_{split}_s{s}", split, s, ngc_ckpt)
                count += 1
            _emit(f"max_cq_{split}_s{s}", split, s, f"checkpoints/exp006_max_cq_{ckpt_env}_s{s}")
            count += 1

    # 2. OFAT Ablations (seeds 42, 43, 44)
    for s in seeds:
        for split, ckpt_env in (
            ("pusht_h25", "pusht"),
            ("pusht_h50", "pusht"),
            ("tworoom_h50", "tworoom"),
            ("tworoom_ood", "tworoom"),
        ):
            _emit(f"ablat_nolb_{split}_s{s}", split, s, f"checkpoints/exp006_ablat_nolb_{ckpt_env}_s{s}")
            count += 1
        for ablat_name in ("sym", "nohn", "nocons"):
            _emit(f"ablat_{ablat_name}_pusht_h50_s{s}", "pusht_h50", s, f"checkpoints/exp006_ablat_{ablat_name}_pusht_s{s}")
            count += 1

    print(f"[generate_phase3_configs] Generated {count} clean-git YAML configs in {CFG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
