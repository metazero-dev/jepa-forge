"""Archive, validate, and aggregate all clean-git Phase 3 multi-seed & ablation runs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from jepa_forge.ledger import load_and_validate_run, validate_eval_metrics

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "exp006_multiseed"
ARCHIVE_DIR = ROOT / "experiments" / "006_multiseed_max_cq" / "results"
SUMMARY_PATH = ROOT / "experiments" / "006_multiseed_max_cq" / "summary.json"
SCHEMA_PATH = ROOT / "eval" / "schema.json"

LOCKED_BASELINES = {
    "lewm_tworoom_h25_s42": "lewm_tworoom_seed42",
    "lewm_tworoom_h50_s42": "lewm_tworoom_h50_seed42",
    "ngc_tworoom_h50_s42": "ngc_tworoom_h50_seed42",
    "lewm_tworoom_ood_s42": "lewm_tworoom_ood_seed42",
    "ngc_tworoom_ood_s42": "ngc_tworoom_ood_seed42",
    "lewm_pusht_h25_s42": "lewm_pusht_seed42",
    "ngc_pusht_h25_s42": "ngc_pusht_seed42",
    "lewm_pusht_h50_s42": "lewm_pusht_h50_seed42",
    "ngc_pusht_h50_s42": "ngc_pusht_h50_seed42",
    "lewm_cube_h25_s42": "lewm_cube_seed42",
    "ngc_cube_h25_s42": "ngc_cube_seed42",
    "lewm_cube_h50_s42": "lewm_cube_h50_seed42",
    "ngc_cube_h50_s42": "ngc_cube_h50_seed42",
}


def _agg(records: list[dict[str, Any]]) -> dict[str, Any]:
    srs = [float(r["metrics"]["success_rate"]) for r in records]
    nns = [float(r["metrics"]["planning_shortcut"]["terminal_nn_dist"]) for r in records]
    ts = [float(r["wall_clock_sec"]) for r in records]
    vrams = [float(r["metrics"]["compute"]["peak_vram_mb"]) for r in records]
    params = [int(r["metrics"]["compute"]["param_count"]) for r in records]
    drifts = [float(r["metrics"]["rollout_drift"]["drift_ratio"]) for r in records]
    return {
        "seeds": [int(r["seed"]) for r in records],
        "per_seed_success_rate": srs,
        "success_rate_mean": float(np.mean(srs)),
        "success_rate_std": float(np.std(srs)),
        "terminal_nn_dist_mean": float(np.mean(nns)),
        "terminal_nn_dist_std": float(np.std(nns)),
        "wall_clock_sec_mean": float(np.mean(ts)),
        "wall_clock_sec_std": float(np.std(ts)),
        "peak_vram_mb_mean": float(np.mean(vrams)),
        "param_count": params[0],
        "drift_ratio_mean": float(np.mean(drifts)),
    }


def main() -> int:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    runs: dict[str, dict[str, Any]] = {}

    # 1. Load locked s42 baselines
    bls = {b["baseline_id"]: b for b in json.loads((ROOT / "results" / "baselines.json").read_text())["baselines"]}
    for rid, bid in LOCKED_BASELINES.items():
        p = ROOT / bls[bid]["metrics_path"]
        rec = load_and_validate_run(p)
        validate_eval_metrics(rec["metrics"], schema_path=SCHEMA_PATH)
        assert rec["git"]["dirty"] is False, f"{p} is dirty!"
        runs[rid] = rec

    # 2. Archive & validate all 71 clean-git Phase 3 runs
    out_files = sorted(OUT_DIR.glob("*/metrics.json"))
    assert len(out_files) == 71, f"Expected 71 Phase 3 runs, found {len(out_files)}"
    for src in out_files:
        rid = src.parent.name
        dst_dir = ARCHIVE_DIR / rid
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / "metrics.json"
        shutil.copy2(src, dst)
        rec = load_and_validate_run(dst)
        validate_eval_metrics(rec["metrics"], schema_path=SCHEMA_PATH)
        assert rec["git"]["dirty"] is False, f"{dst} has dirty=True!"
        runs[rid] = rec

    assert len(runs) == 84, f"Expected 84 total runs (71 + 13), got {len(runs)}"

    splits = (
        "tworoom_h25",
        "tworoom_h50",
        "tworoom_ood",
        "pusht_h25",
        "pusht_h50",
        "cube_h25",
        "cube_h50",
    )
    methods = ("lewm", "ngc", "max_cq")
    main_table: dict[str, dict[str, Any]] = {}
    print(f"VALIDATED {len(runs)} runs (71 Phase 3 + 13 locked s42; 100% dirty==False)")
    print("\n=== MAIN BENCHMARK TABLE (3 SEEDS: 42, 43, 44) ===")
    for split in splits:
        main_table[split] = {}
        print(f"\n[{split}]")
        for m in methods:
            recs = [runs[f"{m}_{split}_s{s}"] for s in (42, 43, 44)]
            agg = _agg(recs)
            main_table[split][m] = agg
            print(
                f"  {m:8s} | seeds={agg['per_seed_success_rate']} | "
                f"sr={agg['success_rate_mean']:.4f} +/- {agg['success_rate_std']:.4f} | "
                f"nn={agg['terminal_nn_dist_mean']:.3f} | t={agg['wall_clock_sec_mean']:.1f}s | "
                f"params={agg['param_count']:,}"
            )

    ablat_specs = [
        ("ablat_nolb_pusht_h25", "ablat_nolb_pusht_h25"),
        ("ablat_nolb_pusht_h50", "ablat_nolb_pusht_h50"),
        ("ablat_nolb_tworoom_h50", "ablat_nolb_tworoom_h50"),
        ("ablat_nolb_tworoom_ood", "ablat_nolb_tworoom_ood"),
        ("ablat_sym_pusht_h50", "ablat_sym_pusht_h50"),
        ("ablat_nohn_pusht_h50", "ablat_nohn_pusht_h50"),
        ("ablat_nocons_pusht_h50", "ablat_nocons_pusht_h50"),
    ]
    ablat_table: dict[str, Any] = {}
    print("\n=== OFAT ABLATIONS (3 SEEDS: 42, 43, 44) ===")
    for key, prefix in ablat_specs:
        recs = [runs[f"{prefix}_s{s}"] for s in (42, 43, 44)]
        agg = _agg(recs)
        ablat_table[key] = agg
        print(
            f"  {key:26s} | seeds={agg['per_seed_success_rate']} | "
            f"sr={agg['success_rate_mean']:.4f} +/- {agg['success_rate_std']:.4f} | "
            f"nn={agg['terminal_nn_dist_mean']:.3f} | t={agg['wall_clock_sec_mean']:.1f}s"
        )

    summary = {
        "total_validated_runs": len(runs),
        "phase3_runs": len(out_files),
        "locked_s42_baselines": len(LOCKED_BASELINES),
        "main_benchmark": main_table,
        "ofat_ablations": ablat_table,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Phase 3 summary -> {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
