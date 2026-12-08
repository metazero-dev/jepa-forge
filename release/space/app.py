#!/usr/bin/env python3
"""Self-contained Gradio Space comparing LeWM-L2 vs NGC vs Max-CQ-LeWM."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "assets"


def load_space_data() -> tuple[dict, dict, dict]:
    summary = json.loads((DATA_DIR / "summary.json").read_text(encoding="utf-8"))
    scaling = json.loads((DATA_DIR / "scaling_benchmark.json").read_text(encoding="utf-8"))
    pert = json.loads((DATA_DIR / "perturbation_audit.json").read_text(encoding="utf-8"))
    return summary, scaling, pert


def make_benchmark_plot(env_filter: str = "All (7 splits)"):
    summary, _, _ = load_space_data()
    mb = summary["main_benchmark"]
    all_splits = [
        ("tworoom_h25", "TwoRoom\nh=25", "TwoRoom"),
        ("tworoom_h50", "TwoRoom\nh=50", "TwoRoom"),
        ("tworoom_ood", "TwoRoom\nOOD", "TwoRoom"),
        ("pusht_h25", "Push-T\nh=25", "Push-T"),
        ("pusht_h50", "Push-T\nh=50", "Push-T"),
        ("cube_h25", "Cube\nh=25", "OGBench-Cube"),
        ("cube_h50", "Cube\nh=50", "OGBench-Cube"),
    ]
    splits = [s for s in all_splits if env_filter == "All (7 splits)" or s[2] == env_filter]

    x = np.arange(len(splits))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    for i, (key, label, col) in enumerate(
        [
            ("lewm", "LeWM-L2", "#64748b"),
            ("ngc", "NGC (k-NN Graph)", "#2563eb"),
            ("max_cq", "Max-CQ-LeWM (O(1) Graph-Free)", "#dc2626"),
        ]
    ):
        means = [mb[s[0]][key]["success_rate_mean"] for s in splits]
        stds = [mb[s[0]][key]["success_rate_std"] for s in splits]
        ax.bar(x + (i - 1) * w, means, width=w, yerr=stds, capsize=3, color=col, label=label, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in splits])
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("CEM Planning Success Rate (3 seeds ± std)")
    ax.set_title(f"Benchmark Comparison — {env_filter}")
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="lower left", ncol=3, framealpha=0.92)
    fig.tight_layout()
    return fig


def build_benchmark_table(env_filter: str = "All (7 splits)") -> str:
    summary, _, _ = load_space_data()
    mb = summary["main_benchmark"]
    all_splits = [
        ("tworoom_h25", "TwoRoom h=25", "TwoRoom"),
        ("tworoom_h50", "TwoRoom h=50", "TwoRoom"),
        ("tworoom_ood", "TwoRoom OOD", "TwoRoom"),
        ("pusht_h25", "Push-T h=25", "Push-T"),
        ("pusht_h50", "Push-T h=50", "Push-T"),
        ("cube_h25", "OGBench-Cube h=25", "OGBench-Cube"),
        ("cube_h50", "OGBench-Cube h=50", "OGBench-Cube"),
    ]
    splits = [s for s in all_splits if env_filter == "All (7 splits)" or s[2] == env_filter]
    lines = [
        "| Split | LeWM-L2 | NGC | Max-CQ-LeWM | Max-CQ Wall-Clock |",
        "|---|---|---|---|---|",
    ]
    for sk, lbl, _ in splits:
        l2, ng, cq = mb[sk]["lewm"], mb[sk]["ngc"], mb[sk]["max_cq"]
        lines.append(
            f"| {lbl} | {l2['success_rate_mean']:.3f} ± {l2['success_rate_std']:.3f} | "
            f"{ng['success_rate_mean']:.3f} ± {ng['success_rate_std']:.3f} | "
            f"**{cq['success_rate_mean']:.3f} ± {cq['success_rate_std']:.3f}** | {cq['wall_clock_sec_mean']:.1f}s |"
        )
    return "\n".join(lines)


def make_scaling_plot(bank_size: int = 16384):
    _, scaling, _ = load_space_data()
    rows = {r["bank_size"]: r for r in scaling["ngc_scaling"]}
    banks = sorted(rows.keys())
    cold = [rows[b]["cold_dijkstra_median_ms"] for b in banks]
    cached = [rows[b]["cached_median_ms"] for b in banks]
    cq = [scaling["max_cq_lewm"]["median_ms"]] * len(banks)

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.loglog(banks, cold, marker="s", label="NGC Cold Dijkstra (novel/OOD goal)", color="#1d4ed8", linewidth=2)
    ax.loglog(banks, cached, marker="o", linestyle="--", label="NGC Cached (fixed bank)", color="#60a5fa", linewidth=2)
    ax.loglog(banks, cq, marker="^", label=f"Max-CQ-LeWM ({cq[0]:.3f} ms constant)", color="#dc2626", linewidth=2.2)
    ax.axvline(int(bank_size), color="#0f172a", linestyle=":", alpha=0.8)
    ax.set_xticks(banks)
    ax.set_xticklabels([f"{b:,}" for b in banks])
    ax.minorticks_off()
    ax.set_xlabel("Support Bank Size M")
    ax.set_ylabel("Per-Call Latency (ms)")
    ax.set_title("Criterion Latency Scaling (B=1, S=300, T=5)")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="upper left")
    fig.tight_layout()

    sel = rows[int(bank_size)]
    summary_md = (
        f"### Scaling at `M = {int(bank_size):,}` Frames\n"
        f"- **`Max-CQ-LeWM`:** `{cq[0]:.3f} ms`, `{scaling['max_cq_lewm']['extra_state_mb']:.2f} MB` (`O(1)` graph-free)\n"
        f"- **`NGC` (Cached):** `{sel['cached_median_ms']:.3f} ms` (`{sel['cached_median_ms']/cq[0]:.2f}×` Max-CQ), `{sel['extra_state_mb']:.2f} MB`\n"
        f"- **`NGC` (Cold Dijkstra):** `{sel['cold_dijkstra_median_ms']:.2f} ms` (**`{sel['cold_dijkstra_median_ms']/cq[0]:.1f}×` slower**)"
    )
    return fig, summary_md


def make_robustness_plot():
    _, _, pert = load_space_data()
    groups = pert["groups"]
    sigmas = [0.1, 0.5, 1.0, 2.0]
    sks = [f"sigma_{s:.1f}" for s in sigmas]

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for gk, lbl, col in [
        ("max_cq_pusht", "Max-CQ (L_cons=2.0)", "#dc2626"),
        ("ablat_nohn_pusht", "No Hard Neg", "#ea580c"),
        ("ablat_sym_pusht", "Symmetrized IQE", "#0d9488"),
        ("ablat_nocons_pusht", "No L_cons (w=0.0)", "#7c3aed"),
    ]:
        ys = [groups[gk]["perturbation"][sk]["d_min_ratio_mean"] for sk in sks]
        ax.plot(sigmas, ys, marker="o", label=lbl, color=col, linewidth=2.0)
    ax.axhline(1.0, color="#0f172a", linestyle="--", alpha=0.7)
    ax.set_xticks(sigmas)
    ax.set_xlabel("Off-Manifold Perturbation Noise sigma (Push-T)")
    ax.set_ylabel("Worst-Case Distance Ratio (d_noisy / d_clean)")
    ax.set_title("Off-Manifold Adversarial Robustness (100 pairs x 1000 noise)")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def build_demo():
    import gradio as gr

    with gr.Blocks(title="Max-CQ-LeWM Explorer (LeWM-L2 vs NGC vs Max-CQ)") as demo:
        gr.Markdown(
            "# Max-CQ-LeWM: Graph-Free Quasimetric Planning for Pixel JEPAs\n"
            "**Author:** [`metazero-dev`](https://github.com/metazero-dev/jepa-forge) / [`metazero`](https://huggingface.co/metazero) · "
            "[Model (`metazero/max-cq-lewm`)](https://huggingface.co/metazero/max-cq-lewm) · "
            "[Dataset (`metazero/max-cq-lewm-eval`)](https://huggingface.co/datasets/metazero/max-cq-lewm-eval)\n\n"
            "Compare **LeWM-L2**, **NGC** (`arXiv:2610.25013`), and **Max-CQ-LeWM** across 3-seed benchmarks (`seeds = 42, 43, 44`)."
        )
        with gr.Tab("Multi-Seed Benchmark"):
            env_dd = gr.Dropdown(
                choices=["All (7 splits)", "TwoRoom", "Push-T", "OGBench-Cube"],
                value="All (7 splits)",
                label="Filter Environment",
            )
            bench_plot = gr.Plot(value=make_benchmark_plot("All (7 splits)"))
            bench_md = gr.Markdown(value=build_benchmark_table("All (7 splits)"))
            env_dd.change(lambda e: (make_benchmark_plot(e), build_benchmark_table(e)), inputs=env_dd, outputs=[bench_plot, bench_md])

        with gr.Tab("O(1) vs O(M) Scaling"):
            bank_dd = gr.Dropdown(choices=[1024, 4096, 16384, 65536], value=16384, label="Support Bank Size M")
            sc_plot = gr.Plot(value=make_scaling_plot(16384)[0])
            sc_md = gr.Markdown(value=make_scaling_plot(16384)[1])
            bank_dd.change(make_scaling_plot, inputs=bank_dd, outputs=[sc_plot, sc_md])

        with gr.Tab("Off-Manifold Robustness"):
            gr.Plot(value=make_robustness_plot())
    return demo


if __name__ == "__main__":
    build_demo().launch()
