"""Generate publication-grade figures for the SLM compression reliability empirical note.

Runs completely headless (matplotlib Agg backend) from data/summary_metrics.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "data" / "summary_metrics.json").read_text(encoding="utf-8"))
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Restrained colourblind-safe academic palette
BLUE = "#1F4E79"
GREEN = "#2E8B57"
AMBER = "#D97706"
RED = "#B91C1C"
SLATE = "#64748B"
LIGHT_GRID = "#E2E8F0"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#1E293B",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def _clean_ax(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=LIGHT_GRID, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def make_fig1() -> None:
    """Fig 1: Quantisation & runtime parity drift + blind multi-teacher audit."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel (a): Parity bars (exact all-three agreement or exact string match)
    labels_a = [
        "BF16 Student: Qwen3-1.7B rel\n(CUDA vs MLX, n=496)",
        "BF16 Student: Qwen3-1.7B merged\n(CUDA vs MLX, n=1,000)",
        "BF16 Student: Qwen3-1.7B label\n(CUDA vs MLX, n=1,002)",
        "Gemma-4-E4B 4-bit self-repeat\n(LM Studio, n=1,002)",
        "Qwen3.5-9B 4-bit self-repeat\n(LM Studio, n=1,002)",
        "Qwen3.5-9B direct MLX 4-bit bs=1\n(vs LM Studio, n=200)*",
        "Qwen3.5-9B direct MLX 4-bit batch\n(vs LM Studio, n=200)*",
        "Gemma-4-E4B 4-bit vs GPU BF16\n(check / realmix, n=1,002/1,000)",
        "Qwen3.5-9B 4-bit vs GPU BF16\n(check / realmix, n=1,002/1,000)",
    ]
    # Use midpoints where two splits exist and draw clean range whiskers
    vals_a = [99.6, 99.3, 98.1, 98.2, 93.0, 84.8, 80.3, 72.2, 67.9]
    lows_a = [99.6, 99.3, 98.1, 98.2, 93.0, 83.5, 80.0, 70.2, 64.7]
    highs_a = [99.6, 99.3, 98.1, 98.2, 93.0, 86.0, 80.5, 74.2, 71.1]
    colors_a = [GREEN, GREEN, GREEN, BLUE, BLUE, AMBER, AMBER, RED, RED]

    y_a = np.arange(len(labels_a))[::-1]
    bars = ax1.barh(y_a, vals_a, height=0.64, color=colors_a, alpha=0.92, zorder=3)
    for y, lo, hi, v in zip(y_a, lows_a, highs_a, vals_a):
        if hi > lo:
            ax1.errorbar(
                v,
                y,
                xerr=[[v - lo], [hi - v]],
                fmt="none",
                ecolor="#1E293B",
                elinewidth=1.2,
                capsize=3.2,
                zorder=4,
            )
            txt = f"{lo:.1f}–{hi:.1f}%"
            xpos = hi + 0.9
        else:
            txt = f"{v:.1f}%"
            xpos = v + 0.9
        ax1.text(xpos, y, txt, va="center", ha="left", fontsize=8.4, color="#0F172A", fontweight="medium")

    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labels_a, fontsize=8.2)
    ax1.set_xlim(50, 113)
    ax1.set_xlabel("Exact Agreement (%)")
    ax1.set_title("(a) Quantisation & Runtime Parity Drift")
    ax1.axvline(95, color=SLATE, linestyle="--", linewidth=0.9, alpha=0.6, zorder=1)
    _clean_ax(ax1, "x")

    # Legend for bar groups
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(color=GREEN, alpha=0.92, label="BF16 CUDA vs MLX"),
        Patch(color=BLUE, alpha=0.92, label="4-bit self-repeat"),
        Patch(color=AMBER, alpha=0.92, label="4-bit runtime/batch"),
        Patch(color=RED, alpha=0.92, label="4-bit vs GPU BF16"),
    ]
    ax1.legend(handles=legend_handles, loc="upper center", fontsize=7.6, ncol=2, bbox_to_anchor=(0.48, -0.18))

    # Panel (b): Blind multi-teacher audit
    teachers = DATA["study2_blind_teacher_audit"]["teachers"]
    t_names = [t["model"] for t in teachers]
    t_vals = [t["full_set_est_pct"] for t in teachers]
    t_colors = []
    for t in teachers:
        if t["precision"] == "4-bit":
            t_colors.append(RED)
        elif t["precision"] == "API":
            t_colors.append(GREEN)
        else:
            t_colors.append(BLUE)

    y_b = np.arange(len(t_names))
    ax2.barh(y_b, t_vals, height=0.64, color=t_colors, alpha=0.92, zorder=3)
    for y, v in zip(y_b, t_vals):
        ax2.text(v + 0.8, y, f"{v:.1f}%", va="center", ha="left", fontsize=8.4, color="#0F172A", fontweight="medium")

    ax2.set_yticks(y_b)
    ax2.set_yticklabels(t_names, fontsize=8.3)
    ax2.set_xlim(40, 94)
    ax2.set_xlabel("Weighted Full-Set All-Three Accuracy (%, est. n=2,002)")
    ax2.set_title("(b) Blind Multi-Teacher Audit (n=240 judged)")
    _clean_ax(ax2, "x")

    # Annotate +7.3 pp 4-bit -> BF16 gap on Qwen3.5-9B
    ax2.annotate(
        "4-bit → BF16: +7.3 pp",
        xy=(60.0, 4.0),
        xytext=(67.5, 1.3),
        fontsize=8.0,
        color=RED,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0, "connectionstyle": "arc3,rad=0.18"},
    )

    legend_b = [
        Patch(color=RED, alpha=0.92, label="Local 4-bit (LM Studio)"),
        Patch(color=BLUE, alpha=0.92, label="GPU BF16"),
        Patch(color=GREEN, alpha=0.92, label="Closed-set API teacher"),
    ]
    ax2.legend(handles=legend_b, loc="upper center", fontsize=7.6, ncol=2, bbox_to_anchor=(0.48, -0.18))

    fig.text(0.22, 0.01, "*Controlled n=200 slices isolating inference-runtime and batching effects from 4-bit weights.", fontsize=7.5, color=SLATE)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.90, bottom=0.24, wspace=0.46)
    fig.savefig(FIG_DIR / "fig1_quantization_runtime_parity.png", dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def make_fig2() -> None:
    """Fig 2: Distillation teacher/data scaling and student capacity frontier."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), gridspec_kw={"width_ratios": [1.02, 1.08]})

    # Panel (a): Teacher quality vs data scaling (Qwen3-1.7B)
    configs = [
        "Mac 4-bit 9B\n(115K, 1 ep)",
        "GD1\n(9.6K, 1 ep)",
        "GD1\n(54.8K, 2 ep)",
        "GD1\n(96.8K, 2 ep)",
    ]
    blind_est = [54.8, 82.0, 84.8, 85.4]
    gd1_agree = [32.0, 57.3, 68.0, 69.2]
    x = np.arange(len(configs))
    w = 0.34

    b1 = ax1.bar(x - w / 2, blind_est, width=w, color=BLUE, alpha=0.92, label="Blind all-3 est. (n=240)", zorder=3)
    b2 = ax1.bar(x + w / 2, gd1_agree, width=w, color=AMBER, alpha=0.92, label="Agreement vs GD1 v2 (n=2,002)", zorder=3)

    for rect in b1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#0F172A")
    for rect in b2:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#0F172A")

    ax1.axhline(83.6, color=GREEN, linestyle="--", linewidth=1.1, label="GD1 v2 teacher (83.6% blind)", zorder=2)
    ax1.axhline(72.0, color=SLATE, linestyle=":", linewidth=1.1, label="Gemma-4-31B BF16 (72.0% blind)", zorder=2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(configs, fontsize=8.5)
    ax1.set_ylim(20, 99)
    ax1.set_ylabel("Accuracy / Agreement (%)")
    ax1.set_title("(a) Teacher Quality vs Data Scale (Qwen3-1.7B)")
    _clean_ax(ax1, "y")
    ax1.legend(loc="upper center", fontsize=7.7, ncol=2, bbox_to_anchor=(0.50, -0.18))

    # Panel (b): Student capacity frontier at 96.8K GD1 labels
    models = ["Qwen3\n0.6B", "Qwen3.5\n0.8B", "Qwen3\n1.7B ★", "Gemma-4\nE2B", "Qwen3\n4B"]
    lab_blind = [81.1, 79.5, 85.4, 83.0, 84.8]
    rel_gold = [83.7, 85.5, 86.1, np.nan, np.nan]

    xb = np.arange(len(models))
    wb = 0.35

    r1 = ax2.bar(xb - wb / 2, lab_blind, width=wb, color=BLUE, alpha=0.92, label="3-field blind est. (n=240)", zorder=3)
    valid_rel = ~np.isnan(rel_gold)
    r2 = ax2.bar(
        xb[valid_rel] + wb / 2,
        np.array(rel_gold)[valid_rel],
        width=wb,
        color=GREEN,
        alpha=0.92,
        label="Binary relevance gold (n=496)",
        zorder=3,
    )

    for idx, rect in enumerate(r1):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.9, color="#0F172A")
    for rect in r2:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.9, color="#0F172A")

    # Mark unavailable relevance runs subtly
    for idx in (3, 4):
        ax2.text(xb[idx] + wb / 2, 74.2, "n/a", ha="center", va="bottom", fontsize=7.5, color=SLATE, style="italic")

    ax2.axhline(86.5, color=GREEN, linestyle="--", linewidth=1.0, alpha=0.85, label="GD1 teacher relevance (86.5%)", zorder=2)
    ax2.axhline(80.8, color=RED, linestyle=":", linewidth=1.0, alpha=0.85, label="Prior 9B-distilled rel. student (80.8%)", zorder=2)

    # Highlight Pareto knee Qwen3-1.7B
    ax2.axvspan(2 - 0.44, 2 + 0.44, color="#EFF6FF", zorder=0)
    ax2.text(2.0, 90.4, "Selected knee\n(~17–21 art/s MLX)", ha="center", va="bottom", fontsize=7.5, color=BLUE, fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(models, fontsize=8.5)
    ax2.set_ylim(73, 93.2)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) Student Capacity Frontier (96.8K GD1 Labels)")
    _clean_ax(ax2, "y")
    ax2.legend(loc="upper center", fontsize=7.5, ncol=2, bbox_to_anchor=(0.50, -0.18))

    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.26, wspace=0.20)
    fig.savefig(FIG_DIR / "fig2_distillation_scaling_pareto.png", dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def make_fig3() -> None:
    """Fig 3: Multi-task long-tail theme F1 (v3 vs v3b) and judge rubric calibration."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.32, 0.90]})

    # Panel (a): Paired horizontal dumbbell / grouped comparison for all 14 themes
    themes = DATA["study3_distillation"]["multitask_v3_n2002"]["per_theme_f1_cuda"]
    labels = [f"{t['theme']}  (n={t['teacher_pos']})" for t in themes]
    v3_vals = np.array([t["v3_f1"] for t in themes])
    v3b_vals = np.array([t["v3b_f1"] for t in themes])
    y = np.arange(len(themes))[::-1]

    for yi, a, b in zip(y, v3_vals, v3b_vals):
        col = GREEN if b >= a else RED
        ax1.plot([a, b], [yi, yi], color=col, linewidth=2.0, alpha=0.75, zorder=2)

    ax1.scatter(v3_vals, y, s=48, color=SLATE, zorder=3, label="v3 base (96.8K; overall F1 = 70.3%)")
    ax1.scatter(v3b_vals, y, s=56, color=BLUE, zorder=4, label="v3b oversampled (132.6K; overall F1 = 76.6%)")

    # Clean non-overlapping labels
    for yi, a, b in zip(y, v3_vals, v3b_vals):
        if a == b:
            ax1.text(b + 2.0, yi, f"{b}%", va="center", ha="left", fontsize=7.8, color="#0F172A")
        elif b > a:
            if b - a >= 8:
                ax1.text(a - 1.8, yi, f"{a}", va="center", ha="right", fontsize=7.6, color="#475569")
            ax1.text(b + 1.8, yi, f"{b}%", va="center", ha="left", fontsize=7.8, color=BLUE, fontweight="medium")
        else:
            ax1.text(a + 1.8, yi, f"{a}→{b}%", va="center", ha="left", fontsize=7.6, color=RED)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.2)
    ax1.set_xlim(-4, 108)
    ax1.set_xlabel("Per-Theme F1 Score (%, CUDA, n=2,002)")
    ax1.set_title("(a) Multi-Task Long-Tail Theme F1: v3 vs v3b Oversampling")
    ax1.axhline(5.5, color=RED, linestyle=":", linewidth=0.95, alpha=0.65, zorder=1)
    ax1.text(104, 5.72, "↑ n ≥ 16", ha="right", va="bottom", fontsize=7.4, color=SLATE)
    ax1.text(104, 5.28, "↓ rare tail (n ≤ 12)", ha="right", va="top", fontsize=7.4, color=RED)
    _clean_ax(ax1, "x")
    ax1.legend(loc="upper center", fontsize=7.8, bbox_to_anchor=(0.48, -0.18), ncol=1)

    # Panel (b): Judge rubric calibration (n=150 reference pairs)
    j_labels = ["Gemma\nv1 rubric", "Gemma\nv2 rubric\n(production)", "Qwen3.8-27B\nv3 rubric\n(robustness)"]
    exact_acc = [0.620, 0.793, 0.733]
    kappa = [0.414, 0.670, 0.575]
    lin_w_k = [np.nan, 0.758, 0.698]
    g2_k = [np.nan, 0.761, 0.853]

    xj = np.arange(len(j_labels))
    wj = 0.20

    bars_list = [
        ax2.bar(xj - 1.5 * wj, exact_acc, width=wj, color=SLATE, alpha=0.90, label="Exact agreement", zorder=3),
        ax2.bar(xj - 0.5 * wj, kappa, width=wj, color=BLUE, alpha=0.92, label="Cohen's κ (3-class)", zorder=3),
        ax2.bar(xj[1:] + 0.5 * wj, lin_w_k[1:], width=wj, color=AMBER, alpha=0.92, label="Linear-weighted κ", zorder=3),
        ax2.bar(xj[1:] + 1.5 * wj, g2_k[1:], width=wj, color=GREEN, alpha=0.92, label="Strict g=2 κ", zorder=3),
    ]
    for br in bars_list:
        for rect in br:
            h = rect.get_height()
            ax2.text(
                rect.get_x() + rect.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="#0F172A",
            )

    ax2.set_xticks(xj)
    ax2.set_xticklabels(j_labels, fontsize=8.4)
    ax2.set_ylim(0.25, 0.98)
    ax2.set_ylabel("Agreement / Cohen's κ")
    ax2.set_title("(b) SLM-as-a-Judge Calibration (n=150)")
    _clean_ax(ax2, "y")
    ax2.legend(loc="upper center", fontsize=7.6, bbox_to_anchor=(0.50, -0.18), ncol=2)

    fig.subplots_adjust(left=0.16, right=0.98, top=0.90, bottom=0.26, wspace=0.24)
    fig.savefig(FIG_DIR / "fig3_multitask_and_judge_calibration.png", dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"wrote {p.name}: {p.stat().st_size:,} bytes")
