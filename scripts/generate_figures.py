"""Draw the two figures of the note from data/summary_metrics.json.

Runs headless (matplotlib Agg backend). Every plotted value is read from the JSON file, and every
bar axis starts at zero.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "data" / "summary_metrics.json").read_text(encoding="utf-8"))
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

BLUE = "#1F4E79"
GREEN = "#2E8B57"
AMBER = "#D97706"
RED = "#B91C1C"
SLATE = "#64748B"
INK = "#0F172A"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#1E293B",
        "legend.frameon": False,
        "savefig.facecolor": "white",
    }
)


def _clean(ax: plt.Axes, grid_axis: str) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / name, dpi=220, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def _all3(rows: list[dict], text: str) -> list[float]:
    """Every all-three agreement value of the rows whose comparison starts with `text`."""
    out: list[float] = []
    for r in rows:
        if r["comparison"].startswith(text):
            out += [v for k, v in r.items() if k.startswith("all3")]
    if not out:
        raise KeyError(text)
    return out


def make_fig1() -> None:
    """Output agreement (a) and the blind teacher audit (b)."""
    s1 = DATA["study1_quantization_runtime_parity"]
    q, g, ctl = s1["qwen3_5_9b"], s1["gemma_4_e4b"], s1["qwen3_5_9b_controlled_n200"]
    students = [r["exact_text_pct"] for r in s1["bf16_cuda_vs_mlx_students"]]
    rows = [
        ("Distilled students, BF16:\nCUDA vs MLX", students, GREEN),
        ("Gemma-4-E4B: 4-bit, repeated run", _all3(g, "Mac 4-bit (LM Studio) self-repeat"), BLUE),
        ("Qwen3.5-9B: 4-bit, repeated run", _all3(q, "Mac 4-bit (LM Studio) self-repeat"), BLUE),
        ("Qwen3.5-9B: same 4-bit weights,\nmlx_lm vs LM Studio", _all3(ctl, "Direct mlx_lm 4-bit (bs=1) vs LM Studio"), AMBER),
        ("Qwen3.5-9B: 4-bit vs BF16,\nno LM Studio, one at a time", _all3(ctl, "Direct mlx_lm 4-bit (bs=1) vs GPU BF16"), RED),
        ("Gemma-4-E4B: 4-bit in LM Studio\nvs BF16 on GPU", _all3(g, "Mac 4-bit (LM Studio) vs GPU BF16"), RED),
        ("Qwen3.5-9B: 4-bit in LM Studio\nvs BF16 on GPU", _all3(q, "Mac 4-bit (LM Studio) vs GPU BF16"), RED),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))
    y = np.arange(len(rows))[::-1]
    for yi, (_, v, col) in zip(y, rows):
        lo, hi = min(v), max(v)
        ax1.barh(yi, hi, height=0.62, color=col, alpha=0.35 if hi > lo else 0.92, zorder=3)
        if hi > lo:
            ax1.barh(yi, lo, height=0.62, color=col, alpha=0.92, zorder=4)
        ax1.text(hi + 1.2, yi, f"{lo:.1f}–{hi:.1f}%" if hi > lo else f"{hi:.1f}%", va="center", fontsize=8.6, color=INK)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.4)
    ax1.set_xlim(0, 118)
    ax1.set_xticks(range(0, 101, 20))
    ax1.set_xlabel("Same output on the same input (%)")
    ax1.set_title("(a) Output agreement")
    _clean(ax1, "x")
    ax1.text(0, -0.155, "Solid bar: lowest split. Pale extension: highest split.", transform=ax1.transAxes, fontsize=7.8, color=SLATE)

    teachers = [t for t in DATA["study2_blind_teacher_audit"]["teachers"] if "(v1)" not in t["model"]]
    colours = {"4-bit": RED, "BF16": BLUE, "API": GREEN}
    yb = np.arange(len(teachers))
    for yi, t in zip(yb, teachers):
        ax2.barh(yi, t["full_set_est_pct"], height=0.62, color=colours[t["precision"]], alpha=0.92, zorder=3)
        ax2.text(t["full_set_est_pct"] + 1.2, yi, f"{t['full_set_est_pct']:.1f}%", va="center", fontsize=8.6, color=INK)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([t["model"].replace("Mac ", "").replace(" (v2)", "") for t in teachers], fontsize=8.4)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Estimated blind three-field accuracy (%)")
    ax2.set_title("(b) Blind audit of candidate teachers (240 articles judged)")
    _clean(ax2, "x")
    ax2.legend(
        handles=[
            Patch(color=GREEN, label="API"),
            Patch(color=BLUE, label="BF16 on GPU"),
            Patch(color=RED, label="4-bit in LM Studio"),
        ],
        loc="upper center", fontsize=7.9, ncol=3, bbox_to_anchor=(0.46, -0.14),
    )
    fig.subplots_adjust(left=0.19, right=0.98, top=0.92, bottom=0.17, wspace=0.42)
    _save(fig, "fig1_quantization_runtime_parity.png")


def _bars(ax: plt.Axes, x: np.ndarray, vals: list[float | None], width: float, colour: str, label: str) -> None:
    """Bars with the value written inside, so nothing collides with a reference line."""
    for i, (xi, v) in enumerate(zip(x, vals)):
        if v is None:
            ax.text(xi, 1.5, "not run", ha="center", va="bottom", fontsize=7.4, color=SLATE, rotation=90)
            continue
        ax.bar(xi, v, width=width, color=colour, alpha=0.92, zorder=3, label=label if i == 0 else None)
        ax.text(xi, v - 2.0, f"{v:.1f}", ha="center", va="top", fontsize=8.0, color="white", fontweight="bold", zorder=5)


def make_fig2() -> None:
    """Teacher and data size (a), student size (b)."""
    s3 = DATA["study3_distillation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6))
    w = 0.36

    cfg = {c["config"]: c for c in s3["scaling_qwen3_1_7b"]}
    picks = [
        ("Mac 4-bit 9B teacher (115K)", "4-bit 9B teacher\n115,000 rows, 1 pass"),
        ("GD1 9.6K (1 ep)", "API teacher\n9,585 rows, 1 pass"),
        ("GD1 54.8K hard (2 ep)", "API teacher\n54,765 rows, 2 passes"),
        ("GD1 96.8K hard (2 ep, selected)", "API teacher\n96,816 rows, 2 passes"),
    ]
    x = np.arange(len(picks))
    _bars(ax1, x - w / 2, [cfg[k]["blind_est_pct"] for k, _ in picks], w, BLUE, "Blind accuracy (240 judged)")
    _bars(ax1, x + w / 2, [cfg[k]["gd1_all3_pct"] for k, _ in picks], w, AMBER, "Exact agreement with the API teacher (2,002)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([v for _, v in picks], fontsize=8.0)
    ax1.set_title("(a) Teacher and data size, Qwen3-1.7B student")

    cap = {c["model"]: c for c in s3["capacity_96_8k_labelling"]}
    rel = {r["model"].split(" (")[0]: r["accuracy_pct"] for r in s3["binary_relevance_gold_n496"]}
    names = ["Qwen3-0.6B", "Qwen3.5-0.8B", "Qwen3-1.7B", "Gemma-4-E2B", "Qwen3-4B"]
    xb = np.arange(len(names))
    _bars(ax2, xb - w / 2, [cap[n]["blind_est_pct"] for n in names], w, BLUE, "Blind three-field accuracy (240 judged)")
    _bars(ax2, xb + w / 2, [rel.get(n) for n in names], w, GREEN, "Relevance accuracy (496 judged)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(names, fontsize=8.4)
    ax2.set_title("(b) Student size, same 96,816 labels")

    for ax in (ax1, ax2):
        ax.set_ylim(0, 100)
        ax.set_ylabel("Score (%)")
        ax.set_xlim(-0.55, ax.get_xticks()[-1] + 0.55)
        _clean(ax, "y")
        ax.legend(loc="upper center", fontsize=8.0, ncol=2, bbox_to_anchor=(0.50, -0.14))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.20, wspace=0.13)
    _save(fig, "fig2_distillation_scaling_pareto.png")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"wrote {p.name}: {p.stat().st_size:,} bytes")
