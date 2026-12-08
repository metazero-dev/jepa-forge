#!/usr/bin/env python3
"""Generate publication-grade matplotlib figures for paper/max_cq_lewm.md strictly from archived JSON outputs."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "paper" / "figs"


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


COLORS = {
    "lewm": "#64748b",
    "ngc": "#2563eb",
    "max_cq": "#dc2626",
    "nolb": "#f59e0b",
    "nocons": "#7c3aed",
    "sym": "#0d9488",
    "nohn": "#ea580c",
    "rc": "#059669",
}


def fig1_main_benchmark(summary: dict) -> Path:
    splits = [
        ("tworoom_h25", "TwoRoom\nh=25"),
        ("tworoom_h50", "TwoRoom\nh=50*"),
        ("tworoom_ood", "TwoRoom\nOOD*"),
        ("pusht_h25", "Push-T\nh=25"),
        ("pusht_h50", "Push-T\nh=50*"),
        ("cube_h25", "Cube\nh=25"),
        ("cube_h50", "Cube\nh=50*"),
    ]
    mb = summary["main_benchmark"]
    x = np.arange(len(splits))
    w = 0.26

    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    for i, (key, label, color) in enumerate(
        [
            ("lewm", "LeWM-L2 (ambient L2)", COLORS["lewm"]),
            ("ngc", "NGC (spatial k-NN graph)", COLORS["ngc"]),
            ("max_cq", "Max-CQ-LeWM (ours, O(1) graph-free)", COLORS["max_cq"]),
        ]
    ):
        means = [mb[s][key]["success_rate_mean"] for s, _ in splits]
        stds = [mb[s][key]["success_rate_std"] for s, _ in splits]
        bars = ax.bar(
            x + (i - 1) * w,
            means,
            width=w,
            yerr=stds,
            capsize=3,
            color=color,
            alpha=0.92,
            label=label,
            edgecolor="black",
            linewidth=0.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
        )
        for rect, m in zip(bars, means):
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                min(rect.get_height() + 0.025, 1.07),
                f"{m:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#0f172a",
                rotation=0,
            )

    all_means = {
        k: float(np.mean([mb[s][k]["success_rate_mean"] for s, _ in splits]))
        for k in ("lewm", "ngc", "max_cq")
    }
    hard_keys = ["tworoom_h50", "tworoom_ood", "pusht_h50", "cube_h50"]
    hard_means = {
        k: float(np.mean([mb[s][k]["success_rate_mean"] for s in hard_keys]))
        for k in ("lewm", "ngc", "max_cq")
    }

    summary_txt = (
        f"7-split mean:  LeWM-L2 {all_means['lewm']:.3f} | NGC {all_means['ngc']:.3f} | Max-CQ {all_means['max_cq']:.3f}\n"
        f"4-hard* mean: LeWM-L2 {hard_means['lewm']:.3f} | NGC {hard_means['ngc']:.3f} | Max-CQ {hard_means['max_cq']:.3f} (wins 4/4)"
    )
    ax.text(
        0.5,
        1.03,
        summary_txt,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in splits])
    ax.set_ylabel("CEM Planning Success Rate (3 seeds ± std)")
    ax.set_ylim(0.0, 1.14)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )
    fig.suptitle(
        "Compute-Matched Multi-Seed Planning Benchmark (TwoRoom, Push-T, OGBench-Cube)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )

    out_path = OUT_DIR / "fig1_main_benchmark.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def fig2_ofat_and_robustness(summary: dict, pert: dict) -> Path:
    mb = summary["main_benchmark"]
    ofat = summary["ofat_ablations"]
    groups = pert["groups"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # Panel A: OFAT ablations on Push-T h50
    variants = [
        ("Full Max-CQ", mb["pusht_h50"]["max_cq"]["success_rate_mean"], mb["pusht_h50"]["max_cq"]["success_rate_std"], COLORS["max_cq"]),
        ("Symmetrized IQE", ofat["ablat_sym_pusht_h50"]["success_rate_mean"], ofat["ablat_sym_pusht_h50"]["success_rate_std"], COLORS["sym"]),
        ("No Hard Negatives", ofat["ablat_nohn_pusht_h50"]["success_rate_mean"], ofat["ablat_nohn_pusht_h50"]["success_rate_std"], COLORS["nohn"]),
        ("No Local Ball (r=0)", ofat["ablat_nolb_pusht_h50"]["success_rate_mean"], ofat["ablat_nolb_pusht_h50"]["success_rate_std"], COLORS["nolb"]),
        ("No L_cons (w=0)", ofat["ablat_nocons_pusht_h50"]["success_rate_mean"], ofat["ablat_nocons_pusht_h50"]["success_rate_std"], COLORS["nocons"]),
        ("NGC (k-NN Graph)", mb["pusht_h50"]["ngc"]["success_rate_mean"], mb["pusht_h50"]["ngc"]["success_rate_std"], COLORS["ngc"]),
        ("LeWM-L2", mb["pusht_h50"]["lewm"]["success_rate_mean"], mb["pusht_h50"]["lewm"]["success_rate_std"], COLORS["lewm"]),
    ]
    y = np.arange(len(variants))
    means = [v[1] for v in variants]
    stds = [v[2] for v in variants]
    cols = [v[3] for v in variants]
    bars = ax1.barh(
        y, means, xerr=stds, capsize=3, color=cols, alpha=0.9, edgecolor="black", linewidth=0.5,
        error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"},
    )
    for bar, m, s in zip(bars, means, stds):
        ax1.text(
            m + s + 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{m:.3f}±{s:.3f}",
            va="center",
            ha="left",
            fontsize=8.0,
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels([v[0] for v in variants])
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 0.85)
    ax1.set_xlabel("Push-T h=50 Success Rate (3 seeds ± std)")
    ax1.set_title("(a) OFAT Ablations on Push-T h=50")

    # Panel B: Perturbation robustness min_ratio & median_ratio vs sigma
    sigmas = [0.1, 0.5, 1.0, 2.0]
    sigma_keys = [f"sigma_{s:.1f}" for s in sigmas]
    plot_specs = [
        ("max_cq_pusht", "Max-CQ (L_cons=2.0) min ratio", COLORS["max_cq"], "-", "o"),
        ("ablat_nohn_pusht", "No Hard Neg min ratio", COLORS["nohn"], "--", "s"),
        ("ablat_sym_pusht", "Symmetrized IQE min ratio", COLORS["sym"], "-.", "^"),
        ("ablat_nocons_pusht", "No L_cons (w=0.0) min ratio", COLORS["nocons"], "-", "D"),
    ]
    for gk, label, col, ls, marker in plot_specs:
        ys = [groups[gk]["perturbation"][sk]["d_min_ratio_mean"] for sk in sigma_keys]
        yerr = [groups[gk]["perturbation"][sk]["d_min_ratio_std"] for sk in sigma_keys]
        ax2.errorbar(
            sigmas, ys, yerr=yerr, label=label, color=col, linestyle=ls, marker=marker,
            capsize=3, linewidth=2.0, markersize=5.5,
        )

    # Also plot No L_cons median ratio for clarity
    med_nocons = [groups["ablat_nocons_pusht"]["perturbation"][sk]["d_median_ratio_mean"] for sk in sigma_keys]
    ax2.plot(
        sigmas, med_nocons, color=COLORS["nocons"], linestyle=":", marker="x", linewidth=1.6,
        label="No L_cons median ratio",
    )
    ax2.axhline(1.0, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.7, label="Monotonic safety bound (1.0)")
    ax2.set_xlabel(r"Off-Manifold Latent Perturbation Noise $\sigma$ (Push-T)")
    ax2.set_ylabel(r"Min Ratio $\min_\delta d_{\mathrm{CQ}}(z_0+\delta, z_g) / d_{\mathrm{CQ}}(z_0, z_g)$")
    ax2.set_ylim(0.42, 1.18)
    ax2.set_xticks(sigmas)
    ax2.set_title("(b) Off-Manifold Adversarial Robustness (100 pairs × 1000 noise)")
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    out_path = OUT_DIR / "fig2_ofat_and_robustness.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def fig3_criterion_scaling(scaling: dict) -> Path:
    banks = [row["bank_size"] for row in scaling["ngc_scaling"]]
    ngc_cached = [row["cached_median_ms"] for row in scaling["ngc_scaling"]]
    ngc_cold = [row["cold_dijkstra_median_ms"] for row in scaling["ngc_scaling"]]
    ngc_mem = [row["extra_state_mb"] for row in scaling["ngc_scaling"]]

    maxcq_ms = [scaling["max_cq_lewm"]["median_ms"]] * len(banks)
    maxcq_mem = [scaling["max_cq_lewm"]["extra_state_mb"]] * len(banks)
    l2_ms = [scaling["lewm_l2"]["median_ms"]] * len(banks)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel A: Latency scaling
    ax1.loglog(banks, ngc_cold, marker="s", linewidth=2.2, color="#1d4ed8", label="NGC Cold Dijkstra (novel/OOD goals)")
    ax1.loglog(banks, ngc_cached, marker="o", linewidth=2.0, linestyle="--", color="#60a5fa", label="NGC Cached (fixed train bank)")
    ax1.loglog(banks, maxcq_ms, marker="^", linewidth=2.3, color=COLORS["max_cq"], label=f"Max-CQ-LeWM (O(1) constant: {maxcq_ms[0]:.2f} ms)")
    ax1.loglog(banks, l2_ms, linestyle=":", linewidth=1.8, color=COLORS["lewm"], label=f"LeWM-L2 ({l2_ms[0]:.3f} ms)")

    ratio_cold = ngc_cold[-1] / maxcq_ms[-1]
    ratio_cached = ngc_cached[-1] / maxcq_ms[-1]
    ax1.annotate(
        f"{ratio_cold:.0f}x slower\n({ngc_cold[-1]:.1f} ms)",
        xy=(banks[-1], ngc_cold[-1]),
        xytext=(banks[-2] * 1.15, ngc_cold[-1] * 0.24),
        arrowprops={"arrowstyle": "->", "color": "#1e3a8a", "lw": 1.0},
        fontsize=8.2,
        color="#1e3a8a",
    )
    ax1.annotate(
        f"{ratio_cached:.1f}x slower",
        xy=(banks[-1], ngc_cached[-1]),
        xytext=(banks[-2] * 1.05, ngc_cached[-1] * 2.1),
        arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.0},
        fontsize=8.0,
        color="#1d4ed8",
    )
    ax1.set_xticks(banks)
    ax1.set_xticklabels([f"{b:,}" for b in banks])
    ax1.minorticks_off()
    ax1.set_ylim(0.015, 400.0)
    ax1.set_xlabel("Offline Support Bank Size M (frames)")
    ax1.set_ylabel("Per-Call Criterion Latency (ms, log scale)")
    ax1.set_title("(a) Test-Time Criterion Latency (B=1, S=300, T=5)")
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: Extra criterion state memory
    ax2.loglog(banks, ngc_mem, marker="o", linewidth=2.2, color=COLORS["ngc"], label="NGC Graph + Bank State (k=10)")
    ax2.loglog(banks, maxcq_mem, marker="^", linewidth=2.3, color=COLORS["max_cq"], label=f"Max-CQ-LeWM Head ({maxcq_mem[0]:.2f} MB)")
    mem_ratio = ngc_mem[-1] / maxcq_mem[-1]
    ax2.annotate(
        f"{mem_ratio:.1f}x more RAM\n({ngc_mem[-1]:.1f} MB)",
        xy=(banks[-1], ngc_mem[-1]),
        xytext=(banks[-2] * 0.55, ngc_mem[-1] * 0.45),
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.0},
        fontsize=8.2,
        color="#1d4ed8",
    )
    ax2.set_xticks(banks)
    ax2.set_xticklabels([f"{b:,}" for b in banks])
    ax2.minorticks_off()
    ax2.set_xlabel("Offline Support Bank Size M (frames)")
    ax2.set_ylabel("Extra Criterion State Memory (MB, log scale)")
    ax2.set_title("(b) Test-Time Extra State Memory Footprint")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    out_path = OUT_DIR / "fig3_criterion_scaling.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def fig4_diagnostics_and_paradox(baselines: dict, rc_v2: dict) -> Path:
    b_map = {b["baseline_id"]: b["metrics"] for b in baselines["baselines"]}
    steps = [1, 2, 3, 4, 5]

    tw_mse = b_map["lewm_tworoom_seed42"]["rollout_drift"]["per_step_mse"]
    pt_mse = b_map["lewm_pusht_seed42"]["rollout_drift"]["per_step_mse"]
    cb_mse = b_map["lewm_cube_seed42"]["rollout_drift"]["per_step_mse"]
    rc_mse = rc_v2["metrics"]["rollout_drift"]["per_step_mse"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))

    # Panel A: Open-loop rollout MSE vs Push-T h50 CEM paradox
    ax1.plot(steps, tw_mse, marker="o", linewidth=2.0, color="#64748b", label=f"TwoRoom LeWM (drift={b_map['lewm_tworoom_seed42']['rollout_drift']['drift_ratio']:.2f}x)")
    ax1.plot(steps, cb_mse, marker="s", linewidth=2.0, color="#2563eb", label=f"OGBench-Cube LeWM (drift={b_map['lewm_cube_seed42']['rollout_drift']['drift_ratio']:.2f}x)")
    ax1.plot(steps, pt_mse, marker="^", linewidth=2.2, color="#dc2626", label=f"Push-T LeWM (drift={b_map['lewm_pusht_seed42']['rollout_drift']['drift_ratio']:.2f}x, h50={b_map['lewm_pusht_h50_seed42']['success_rate']:.2f})")
    ax1.plot(steps, rc_mse, marker="D", linewidth=2.2, linestyle="--", color=COLORS["rc"], label=f"Push-T Exp005b RC-LeWM (drift={rc_v2['metrics']['rollout_drift']['drift_ratio']:.2f}x, h50={rc_v2['metrics']['success_rate']:.2f})")

    pct_drop = 100.0 * (pt_mse[-1] - rc_mse[-1]) / pt_mse[-1]
    ax1.annotate(
        f"-{pct_drop:.1f}% MSE\nyet CEM h50: 0.54 -> 0.40",
        xy=(5, rc_mse[-1]),
        xytext=(2.1, 0.060),
        arrowprops={"arrowstyle": "->", "color": COLORS["rc"], "lw": 1.1},
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ecfdf5", "edgecolor": COLORS["rc"]},
    )
    ax1.set_xticks(steps)
    ax1.set_xlabel("Autoregressive Rollout Horizon Step h")
    ax1.set_ylabel("Latent Rollout MSE")
    ax1.set_title("(a) Exposure Bias & Exp 005b Rollout-MSE vs CEM Paradox")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: SIGReg blind-spot diagnostics across environments
    envs = [
        ("TwoRoom", b_map["lewm_tworoom_seed42"]["latent_diagnostics"]),
        ("Push-T", b_map["lewm_pusht_seed42"]["latent_diagnostics"]),
        ("OGBench-Cube", b_map["lewm_cube_seed42"]["latent_diagnostics"]),
    ]
    x = np.arange(len(envs))
    w = 0.24
    rand_m = [d["random_mean"] for _, d in envs]
    prin_m = [d["principal_max"] for _, d in envs]
    mino_m = [d["minor_max"] for _, d in envs]
    gaps = [d["blind_spot_gap"] for _, d in envs]

    ax2.bar(x - w, rand_m, width=w, color="#94a3b8", edgecolor="black", linewidth=0.5, label="Epps-Pulley (random slices mean)")
    ax2.bar(x, prin_m, width=w, color="#2563eb", edgecolor="black", linewidth=0.5, label="Principal eigen-slice (max)")
    bars_min = ax2.bar(x + w, mino_m, width=w, color="#dc2626", edgecolor="black", linewidth=0.5, label="Minor eigen-slice (max)")
    for i, (b, g) in enumerate(zip(bars_min, gaps)):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 0.012,
            f"gap={g:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#991b1b",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([e for e, _ in envs])
    ax2.set_ylim(0.0, 0.62)
    ax2.set_ylabel("Epps-Pulley Non-Gaussianity Statistic")
    ax2.set_title("(b) SIGReg Minor-Axis Latent Blind Spots")
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    out_path = OUT_DIR / "fig4_diagnostics_and_paradox.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    _set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((REPO_ROOT / "experiments/006_multiseed_max_cq/summary.json").read_text(encoding="utf-8"))
    pert = json.loads((REPO_ROOT / "experiments/006_multiseed_max_cq/perturbation_audit.json").read_text(encoding="utf-8"))
    scaling = json.loads((REPO_ROOT / "experiments/006_multiseed_max_cq/scaling_benchmark.json").read_text(encoding="utf-8"))
    baselines = json.loads((REPO_ROOT / "results/baselines.json").read_text(encoding="utf-8"))
    rc_v2 = json.loads((REPO_ROOT / "experiments/005_rollout_consistency/rc_v2_pusht_h50/metrics.json").read_text(encoding="utf-8"))

    paths = [
        fig1_main_benchmark(summary),
        fig2_ofat_and_robustness(summary, pert),
        fig3_criterion_scaling(scaling),
        fig4_diagnostics_and_paradox(baselines, rc_v2),
    ]
    for p in paths:
        print(f"Generated {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
