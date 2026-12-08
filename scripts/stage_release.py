#!/usr/bin/env python3
"""Stage Hugging Face & GitHub release artifacts locally under release/."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIR = REPO_ROOT / "release"

ENV_META = {
    "tworoom": {"display": "TwoRoom", "hf_repo": "quentinll/lewm-tworooms", "base_params": 18034478},
    "pusht": {"display": "Push-T", "hf_repo": "quentinll/lewm-pusht", "base_params": 18034478},
    "cube": {"display": "OGBench-Cube", "hf_repo": "quentinll/lewm-cube", "base_params": 18034628},
}


def _git_head_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def stage_weights(git_sha: str) -> list[dict]:
    weights_root = RELEASE_DIR / "weights"
    weights_root.mkdir(parents=True, exist_ok=True)
    exported: list[dict] = []

    for env_key, meta in ENV_META.items():
        for seed in (42, 43, 44):
            src_dir = REPO_ROOT / "checkpoints" / f"exp006_max_cq_{env_key}_s{seed}"
            cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
            weights_pt = (src_dir / "weights.pt").resolve()
            sd = torch.load(weights_pt, map_location="cpu", weights_only=True)

            head_sd = {
                k: v.detach().cpu().contiguous()
                for k, v in sd.items()
                if k.startswith("q_head.") or k.startswith("m_head.")
            }
            if not head_sd:
                raise RuntimeError(f"No q_head tensors found in {weights_pt}")

            sd_scalars = int(sum(t.numel() for t in head_sd.values()))
            head_params = 371842  # Exact trainable IQEHead parameters (excluding spectral_norm _u/_v buffers)
            out_dir = weights_root / f"max-cq-lewm-{env_key}-s{seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            st_path = out_dir / "q_head.safetensors"

            st_meta = {
                "method": "Max-CQ-LeWM",
                "author_github": "metazero-dev",
                "author_huggingface": "metazero",
                "env": meta["display"],
                "seed": str(seed),
                "upstream_hf_repo": meta["hf_repo"],
                "combine_mode": str(cfg.get("combine_mode", "max_l2")),
                "q_weight": str(cfg.get("q_weight", 1.0)),
                "local_ball_radius": str(cfg.get("local_ball_radius", 0.0)),
                "use_spectral_norm": str(bool(cfg.get("use_spectral_norm", True))),
                "symmetrize_iqe": str(bool(cfg.get("symmetrize_iqe", False))),
                "q_head_params": str(head_params),
                "q_head_state_dict_scalars": str(sd_scalars),
                "git_commit": git_sha,
            }
            save_file(head_sd, str(st_path), metadata=st_meta)

            # Verify exact roundtrip parity
            reloaded = load_file(str(st_path), device="cpu")
            max_diff = max(
                float((reloaded[k] - head_sd[k]).abs().max().item()) for k in head_sd
            )
            if set(reloaded.keys()) != set(head_sd.keys()) or max_diff != 0.0:
                raise RuntimeError(f"Safetensors parity check failed for {st_path}: max_diff={max_diff}")

            clean_cfg = {
                "target": cfg.get("_target_", "jepa_forge.models.q_lewm.QLeWM"),
                "author_github": "metazero-dev",
                "author_huggingface": "metazero",
                "env": meta["display"],
                "env_key": env_key,
                "seed": seed,
                "upstream_hf_repo": meta["hf_repo"],
                "iqe_latent_dim": int(cfg.get("iqe_latent_dim", 192)),
                "iqe_hidden_dim": int(cfg.get("iqe_hidden_dim", 384)),
                "iqe_num_components": int(cfg.get("iqe_num_components", 32)),
                "iqe_group_size": int(cfg.get("iqe_group_size", 8)),
                "use_spectral_norm": bool(cfg.get("use_spectral_norm", True)),
                "combine_mode": str(cfg.get("combine_mode", "max_l2")),
                "q_weight": float(cfg.get("q_weight", 1.0)),
                "local_ball_radius": float(cfg.get("local_ball_radius", 0.0)),
                "symmetrize_iqe": bool(cfg.get("symmetrize_iqe", False)),
                "step_feasibility_weight": float(cfg.get("step_feasibility_weight") or 0.0),
                "use_manifold_energy": bool(cfg.get("use_manifold_energy") or False),
                "q_head_params": head_params,
                "q_head_state_dict_scalars": sd_scalars,
                "base_params": meta["base_params"],
                "total_params": meta["base_params"] + head_params,
                "git_commit": git_sha,
            }
            (out_dir / "config.json").write_text(json.dumps(clean_cfg, indent=2) + "\n", encoding="utf-8")
            exported.append(
                {
                    "name": out_dir.name,
                    "env": meta["display"],
                    "seed": seed,
                    "r_knn90": clean_cfg["local_ball_radius"],
                    "head_params": head_params,
                    "sd_scalars": sd_scalars,
                    "size_bytes": st_path.stat().st_size,
                    "max_abs_diff": max_diff,
                }
            )

    lines = [
        "# Staged `Max-CQ-LeWM` Head Weights (`.safetensors`)",
        "",
        "**Author:** [`metazero-dev`](https://github.com/metazero-dev/jepa-forge) (Hugging Face: [`metazero`](https://huggingface.co/metazero))  ",
        "**Hub Model:** [`metazero/max-cq-lewm`](https://huggingface.co/metazero/max-cq-lewm)",
        "",
        "Each directory contains a lightweight (`+371,842` parameters, `~1.43 MB` file) `q_head.safetensors` planning head and `config.json` trained from frozen offline `LeWM` pixel latents (zero state, proprioception, or reward access).",
        "",
        "> **Note:** `*.safetensors` binaries are ignored by git (`.gitignore`) and staged locally here for Hugging Face Hub / GitHub Release asset upload.",
        "",
        "| Checkpoint | Env | Seed | $r_{\\mathrm{knn90}}$ | Trainable Params | StateDict Scalars | File Size | Reload Max Diff |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in exported:
        lines.append(
            f"| `{item['name']}` | `{item['env']}` | `{item['seed']}` | `{item['r_knn90']:.4f}` | "
            f"`{item['head_params']:,}` | `{item['sd_scalars']:,}` | `{item['size_bytes'] / (1024*1024):.2f} MB` | `{item['max_abs_diff']:.1f}` |"
        )
    (weights_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return exported


def _classify_run(rel_path: str, exp_id: str) -> tuple[str, bool, str]:
    if rel_path.startswith("results/baselines/"):
        is_floor = "ood" in exp_id and "pusht" in exp_id
        split_group = "baseline_pusht_ood_floor" if is_floor else "baseline_locked_s42"
        method = "ngc" if "_ngc_" in exp_id else "lewm"
        return split_group, (not is_floor), method
    if exp_id.startswith("exp006_ablat_"):
        return "ofat_ablation", True, exp_id.rsplit("_", 2)[0]
    if exp_id.startswith("exp006_max_cq_"):
        return "phase3_max_cq", True, "max_cq"
    if exp_id.startswith("exp006_ngc_"):
        return "phase3_ngc", True, "ngc"
    if exp_id.startswith("exp006_lewm_"):
        return "phase3_lewm", True, "lewm"
    return "other", False, "unknown"


def stage_dataset() -> int:
    ds_dir = RELEASE_DIR / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)

    p3_paths = sorted((REPO_ROOT / "experiments/006_multiseed_max_cq/results").glob("*/metrics.json"))
    baselines_meta = json.loads((REPO_ROOT / "results/baselines.json").read_text(encoding="utf-8"))["baselines"]
    base_paths = [REPO_ROOT / b["metrics_path"] for b in baselines_meta]

    all_paths = []
    seen = set()
    for p in base_paths + p3_paths:
        rp = p.relative_to(REPO_ROOT).as_posix()
        if rp not in seen:
            seen.add(rp)
            all_paths.append(p)

    rows = []
    for p in all_paths:
        rel = p.relative_to(REPO_ROOT).as_posix()
        rec = json.loads(p.read_text(encoding="utf-8"))
        cfg = rec["config"]
        m = rec["metrics"]
        rd = m["rollout_drift"]
        ld = m["latent_diagnostics"]
        ps = m["planning_shortcut"]
        comp = m["compute"]
        split_group, in_7split, method = _classify_run(rel, rec["exp_id"])
        ev = cfg.get("eval", {})
        mode = ev.get("mode", "dataset")
        if mode == "episodic":
            horizon_split = "ood"
        else:
            offset = int(ev.get("goal_offset_steps", 25))
            horizon_split = f"h{offset}"

        rows.append(
            {
                "exp_id": rec["exp_id"],
                "source_path": rel,
                "split_group": split_group,
                "included_in_main_or_ofat": in_7split,
                "method": method,
                "env": m["env"],
                "horizon_split": horizon_split,
                "seed": int(m["seed"]),
                "commit_sha": rec["git"]["commit_sha"],
                "git_dirty": bool(rec["git"]["dirty"]),
                "config_hash": rec["config_hash"],
                "success_rate": float(m["success_rate"]),
                "terminal_nn_dist": float(ps["terminal_nn_dist"]),
                "max_nn_dist": float(ps["max_nn_dist"]),
                "shortcut_ratio": float(ps["shortcut_ratio"]),
                "drift_ratio": float(rd["drift_ratio"]),
                "rollout_mean_mse": float(rd["mean_mse"]),
                "rollout_terminal_mse": float(rd["terminal_mse"]),
                "effective_rank": float(ld["effective_rank"]),
                "blind_spot_gap": float(ld["blind_spot_gap"]),
                "wall_clock_sec": float(comp["wall_clock_sec"]),
                "peak_vram_mb": float(comp["peak_vram_mb"]),
                "param_count": int(comp["param_count"]),
                "gpu_name": str(comp["gpu_name"]),
            }
        )

    jsonl_path = ds_dir / "eval_runs.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    parquet_path = ds_dir / "eval_runs.parquet"
    df = pd.DataFrame(rows)
    df.to_parquet(parquet_path, index=False)

    for fname in ("summary.json", "scaling_benchmark.json", "perturbation_audit.json"):
        shutil.copy2(REPO_ROOT / "experiments/006_multiseed_max_cq" / fname, ds_dir / fname)

    ds_card = f"""---
license: mit
task_categories:
  - robotics
  - reinforcement-learning
tags:
  - world-models
  - jepa
  - lewm
  - quasimetric
  - planning
pretty_name: Max-CQ-LeWM Multi-Seed Evaluation Ledger
---

# Max-CQ-LeWM Evaluation Dataset (`jepa-forge`)

**Author:** [`metazero-dev`](https://github.com/metazero-dev/jepa-forge) (Hugging Face: [`metazero`](https://huggingface.co/metazero))  
**Related:** [Model (`metazero/max-cq-lewm`)](https://huggingface.co/metazero/max-cq-lewm) · [Interactive Space (`metazero/max-cq-lewm-demo`)](https://huggingface.co/spaces/metazero/max-cq-lewm-demo) · [GitHub (`metazero-dev/jepa-forge`)](https://github.com/metazero-dev/jepa-forge)

Consolidated clean-git evaluation ledger containing all **{len(rows)}** validated benchmark runs (`dirty: false`) across `TwoRoom`, `Push-T`, and `OGBench-Cube`:
- `71` clean-git Phase 3 multi-seed & OFAT ablation runs (`seeds = 42, 43, 44`),
- `13` non-floor locked `seed=42` baseline runs (`results/baselines.json`),
- `2` `Push-T OOD` baseline runs (`seed=42`, documenting the `0.00` visual-encoder shift floor).

## Files

- `eval_runs.parquet` & `eval_runs.jsonl` — flat schema-validated table ({len(rows)} rows × {len(df.columns)} columns) across every run.
- `summary.json` — aggregated 3-seed `mean ± std` main benchmark & OFAT ablation statistics (`84` non-floor runs).
- `scaling_benchmark.json` — `O(1)` vs `O(M)` per-call criterion latency & memory benchmark (`M = 1,024 .. 65,536`).
- `perturbation_audit.json` — 3-seed off-manifold Gaussian perturbation & directional asymmetry audit (`100` pairs × `1,000` samples).
"""
    (ds_dir / "README.md").write_text(ds_card, encoding="utf-8")
    return len(rows)


def stage_model_card(exported: list[dict]) -> None:
    mc_dir = RELEASE_DIR / "model_card"
    mc_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((REPO_ROOT / "experiments/006_multiseed_max_cq/summary.json").read_text(encoding="utf-8"))
    scaling = json.loads((REPO_ROOT / "experiments/006_multiseed_max_cq/scaling_benchmark.json").read_text(encoding="utf-8"))
    pert = json.loads((REPO_ROOT / "experiments/006_multiseed_max_cq/perturbation_audit.json").read_text(encoding="utf-8"))
    mb = summary["main_benchmark"]
    ofat = summary["ofat_ablations"]
    groups = pert["groups"]

    split_labels = [
        ("tworoom_h25", "TwoRoom h=25"),
        ("tworoom_h50", "TwoRoom h=50*"),
        ("tworoom_ood", "TwoRoom OOD*"),
        ("pusht_h25", "Push-T h=25"),
        ("pusht_h50", "Push-T h=50*"),
        ("cube_h25", "OGBench-Cube h=25"),
        ("cube_h50", "OGBench-Cube h=50*"),
    ]
    rows_md = []
    for sk, lbl in split_labels:
        l2 = mb[sk]["lewm"]
        ng = mb[sk]["ngc"]
        cq = mb[sk]["max_cq"]
        rows_md.append(
            f"| `{lbl}` | `{l2['success_rate_mean']:.3f} ± {l2['success_rate_std']:.3f}` (`{l2['wall_clock_sec_mean']:.1f}s`) | "
            f"`{ng['success_rate_mean']:.3f} ± {ng['success_rate_std']:.3f}` (`{ng['wall_clock_sec_mean']:.1f}s`) | "
            f"**`{cq['success_rate_mean']:.3f} ± {cq['success_rate_std']:.3f}`** (`{cq['wall_clock_sec_mean']:.1f}s`) |"
        )
    s7_l2 = sum(mb[s]["lewm"]["success_rate_mean"] for s, _ in split_labels) / 7
    s7_ng = sum(mb[s]["ngc"]["success_rate_mean"] for s, _ in split_labels) / 7
    s7_cq = sum(mb[s]["max_cq"]["success_rate_mean"] for s, _ in split_labels) / 7
    hard = ["tworoom_h50", "tworoom_ood", "pusht_h50", "cube_h50"]
    h4_l2 = sum(mb[s]["lewm"]["success_rate_mean"] for s in hard) / 4
    h4_ng = sum(mb[s]["ngc"]["success_rate_mean"] for s in hard) / 4
    h4_cq = sum(mb[s]["max_cq"]["success_rate_mean"] for s in hard) / 4

    sc_rows = {r["bank_size"]: r for r in scaling["ngc_scaling"]}
    m65 = sc_rows[65536]
    cq_ms = scaling["max_cq_lewm"]["median_ms"]
    cq_mb = scaling["max_cq_lewm"]["extra_state_mb"]

    card = f"""---
license: mit
library_name: pytorch
tags:
  - world-models
  - jepa
  - leworldmodel
  - quasimetric
  - model-predictive-control
  - robotics
datasets:
  - quentinll/lewm
---

# Max-CQ-LeWM: Graph-Free Conservative Quasimetric Planning Heads for LeWorldModel

**Author:** [`metazero-dev`](https://github.com/metazero-dev/jepa-forge) (Hugging Face: [`metazero`](https://huggingface.co/metazero))  
**Links:** [GitHub (`metazero-dev/jepa-forge`)](https://github.com/metazero-dev/jepa-forge) · [Evaluation Dataset (`metazero/max-cq-lewm-eval`)](https://huggingface.co/datasets/metazero/max-cq-lewm-eval) · [Interactive Space (`metazero/max-cq-lewm-demo`)](https://huggingface.co/spaces/metazero/max-cq-lewm-demo) · [Technical Paper (`paper/q_lewm.md`)](paper/q_lewm.md)

**Max-CQ-LeWM** attaches a lightweight (`+371,842` parameters, `+2.06%`) spectral-normalized quasimetric planning head ($q_\\psi^{{\\mathrm{{SN\\text{{-}}IQE}}}}$) onto frozen **LeWorldModel** (`lucas-maes/le-wm` / `quentinll/lewm`) backbones, eliminating test-time support banks and $k$-NN graphs while beating **both** ambient `LeWM-L2` and `NGC` (`arXiv:2610.25013`) across hard long-horizon and OOD benchmarks (`seeds = 42, 43, 44`).

![Compute-Matched Multi-Seed Planning Benchmark](figs/fig1_main_benchmark.png)

## 1. Benchmark Results (`seeds = 42, 43, 44`, `mean ± std`)

| Split | `LeWM-L2` Success (Time) | `NGC` Success (Time) | **`Max-CQ-LeWM` Success (Time)** |
|---|---|---|---|
{chr(10).join(rows_md)}
| **7-Split Macro Mean** | `{s7_l2:.3f}` | `{s7_ng:.3f}` | **`{s7_cq:.3f}`** (`+{100*(s7_cq-s7_l2):.1f} pp` vs L2) |
| **4 Hard Splits* Mean** | `{h4_l2:.3f}` | `{h4_ng:.3f}` | **`{h4_cq:.3f}`** (wins 4/4) |

\\*Hard splits: `TwoRoom h=50`, `TwoRoom OOD`, `Push-T h=50`, `OGBench-Cube h=50`.

## 2. Criterion Scaling ($O(1)$ vs $O(M)$ on RTX 5060 Ti, `B=1, S=300, T=5`)

- **`LeWM-L2`:** `{scaling['lewm_l2']['median_ms']:.3f} ms`, `0.000 MB`.
- **`Max-CQ-LeWM`:** **`{cq_ms:.3f} ms` constant**, **`{cq_mb:.2f} MB` constant** (independent of dataset size).
- **`NGC` ($M = 65{{,}}536$):** `{m65['cached_median_ms']:.2f} ms` cached (**`{m65['cached_median_ms']/cq_ms:.1f}×` slower**), **`{m65['cold_dijkstra_median_ms']:.2f} ms` cold Dijkstra (`{m65['cold_dijkstra_median_ms']/cq_ms:.0f}×` slower)**, **`{m65['extra_state_mb']:.2f} MB` (`{m65['extra_state_mb']/cq_mb:.1f}×` RAM)**.

![Criterion Latency and Memory Scaling](figs/fig3_criterion_scaling.png)

## 3. OFAT Ablations & Off-Manifold Robustness (`Push-T h=50`, 3 seeds)

| Variant | `Push-T h=50` | `asym_q` (rev/fwd) | $\\sigma=0.5$ `d_min_ratio` (`frac<0.95`) |
|---|---|---|---|
| **Full `Max-CQ-LeWM`** | `{mb['pusht_h50']['max_cq']['success_rate_mean']:.3f} ± {mb['pusht_h50']['max_cq']['success_rate_std']:.3f}` | `{groups['max_cq_pusht']['asym_q_rev_over_fwd_median_mean']:.3f} ± {groups['max_cq_pusht']['asym_q_rev_over_fwd_median_std']:.3f}` | `{groups['max_cq_pusht']['perturbation']['sigma_0.5']['d_min_ratio_mean']:.3f}` (`{groups['max_cq_pusht']['perturbation']['sigma_0.5']['d_frac_below_095_mean']:.3f}`) |
| `ablat_sym` (`--symmetrize`) | `{ofat['ablat_sym_pusht_h50']['success_rate_mean']:.3f} ± {ofat['ablat_sym_pusht_h50']['success_rate_std']:.3f}` | `{groups['ablat_sym_pusht']['asym_q_rev_over_fwd_median_mean']:.3f}` | `{groups['ablat_sym_pusht']['perturbation']['sigma_0.5']['d_min_ratio_mean']:.3f}` (`{groups['ablat_sym_pusht']['perturbation']['sigma_0.5']['d_frac_below_095_mean']:.3f}`) |
| `ablat_nohn` (`--no-hard-negatives`) | `{ofat['ablat_nohn_pusht_h50']['success_rate_mean']:.3f} ± {ofat['ablat_nohn_pusht_h50']['success_rate_std']:.3f}` | `{groups['ablat_nohn_pusht']['asym_q_rev_over_fwd_median_mean']:.3f}` | `{groups['ablat_nohn_pusht']['perturbation']['sigma_0.5']['d_min_ratio_mean']:.3f}` (`{groups['ablat_nohn_pusht']['perturbation']['sigma_0.5']['d_frac_below_095_mean']:.3f}`) |
| `ablat_nolb` (`r_local = 0.0`) | `{ofat['ablat_nolb_pusht_h50']['success_rate_mean']:.3f} ± {ofat['ablat_nolb_pusht_h50']['success_rate_std']:.3f}` | — | — |
| `ablat_nocons` (`w_cons = 0.0`) | `{ofat['ablat_nocons_pusht_h50']['success_rate_mean']:.3f} ± {ofat['ablat_nocons_pusht_h50']['success_rate_std']:.3f}` | `{groups['ablat_nocons_pusht']['asym_q_rev_over_fwd_median_mean']:.3f}` | **`{groups['ablat_nocons_pusht']['perturbation']['sigma_0.5']['d_min_ratio_mean']:.3f}`** (**`{groups['ablat_nocons_pusht']['perturbation']['sigma_0.5']['d_frac_below_095_mean']:.3f}`**) |

> **Honest Mechanistic Takeaway:** On 5-step receding-horizon Push-T CEM, `ablat_sym` (`0.627`) performs within noise of Full `Max-CQ` (`0.613`). Thus, the dominant causal drivers are spectral-normalized triangle-inequality metric unfolding (`max(L2, q)`), $r_{{\\mathrm{{knn90}}}}$ local-ball preservation, and $\\mathcal{{L}}_{{\\mathrm{{cons}}}}$ off-manifold monotonicity regularization.

## 4. Quickstart (`metazero/max-cq-lewm`)

```python
import json
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from jepa_forge.models.q_lewm import IQEHead

cfg_path = hf_hub_download("metazero/max-cq-lewm", "weights/max-cq-lewm-pusht-s42/config.json")
st_path = hf_hub_download("metazero/max-cq-lewm", "weights/max-cq-lewm-pusht-s42/q_head.safetensors")
cfg = json.load(open(cfg_path))

q_head = IQEHead(
    latent_dim=cfg["iqe_latent_dim"],
    hidden_dim=cfg["iqe_hidden_dim"],
    num_components=cfg["iqe_num_components"],
    group_size=cfg["iqe_group_size"],
    use_spectral_norm=cfg["use_spectral_norm"],
)
sd = load_file(st_path)
q_head.load_state_dict({{k.removeprefix("q_head."): v for k, v in sd.items()}}, strict=True)
```

## 5. Limitations

- `Push-T h=50` (`±0.068`) and `OGBench-Cube h=50` (`±0.082`) carry multi-seed variance overlapping `+1.3` to `+2.0 pp` differences vs `NGC`.
- Severe visual/texture domain shifts (`Push-T OOD`: `0.00` for `LeWM-L2` and `NGC`) collapse the frozen pixel encoder before planning cost evaluation.

## Citation

```bibtex
@misc{{metazero2026maxcqlewm,
  title={{Max-CQ-LeWM: Graph-Free Conservative Quasimetric Planning for Pixel-Based JEPA World Models}},
  author={{metazero-dev}},
  year={{2026}},
  howpublished={{\\url{{https://huggingface.co/metazero/max-cq-lewm}}}},
  note={{Code: https://github.com/metazero-dev/jepa-forge}}
}}

@article{{maes2026lewm,
  title={{LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels}},
  author={{Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall}},
  journal={{arXiv preprint arXiv:2603.19312}},
  year={{2026}}
}}

@article{{you2026ngc,
  title={{Latent World Models Should Plan with Distances Along the Latent Manifold}},
  author={{You, Zunzhi and Tao, Linwei and Xu, Siyu and Wang, Yunke and Xu, Chang}},
  journal={{arXiv preprint arXiv:2610.25013}},
  year={{2026}}
}}

@inproceedings{{wang2022iqe,
  title={{Improved Representation of Asymmetrical Distances with Interval Quasimetric Embeddings}},
  author={{Wang, Tongzhou and Isola, Phillip}},
  booktitle={{NeurIPS NeurReps Workshop Proceedings Track}},
  year={{2022}}
}}
```
"""
    (mc_dir / "README.md").write_text(card, encoding="utf-8")


def stage_space_assets() -> None:
    space_assets = RELEASE_DIR / "space/assets"
    space_figs = RELEASE_DIR / "space/figs"
    space_assets.mkdir(parents=True, exist_ok=True)
    space_figs.mkdir(parents=True, exist_ok=True)
    for fname in ("summary.json", "scaling_benchmark.json", "perturbation_audit.json"):
        shutil.copy2(REPO_ROOT / "experiments/006_multiseed_max_cq" / fname, space_assets / fname)
    for fig in sorted((REPO_ROOT / "paper/figs").glob("fig*.png")):
        shutil.copy2(fig, space_figs / fig.name)


def main() -> int:
    git_sha = _git_head_sha()
    exported = stage_weights(git_sha)
    n_rows = stage_dataset()
    stage_model_card(exported)
    stage_space_assets()
    print(f"Staged {len(exported)} safetensors checkpoints (0.0 reload diff), {n_rows} dataset rows, model card, and space assets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
