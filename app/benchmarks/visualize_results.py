"""Charts from the newest evaluation results (results/eval_*.json).

    python app/benchmarks/visualize_results.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import numpy as np

# Folder of this script, so it works no matter where it is run from
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = BASE_DIR / "visualizations"

# One colour per model setup, always in this order (a colour-blind-safe palette)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlecolor": TEXT,
})


def load_latest():
    files = sorted(RESULTS_DIR.glob("eval_*.json"), key=lambda p: p.name)  # names end in date and time
    if not files:
        sys.exit("No results yet. Run: python app/benchmarks/evaluate.py")
    print(f"Using {files[-1].name}")
    return json.loads(files[-1].read_text(encoding="utf-8"))


def grouped_bars(ax, groups, series, values):
    """values[s][g] in percent; None draws nothing and says n/a."""
    x = np.arange(len(groups))
    width = 0.8 / len(series)
    for i, name in enumerate(series):
        offsets = x + (i - (len(series) - 1) / 2) * width
        for xo, v in zip(offsets, values[i]):
            if v is None:
                ax.text(xo, 2, "n/a", ha="center", va="bottom", fontsize=8, color=MUTED)
                continue
            ax.bar(xo, v, width * 0.92, color=COLORS[i], label=name if xo == offsets[0] else None)
            ax.text(xo, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("correct (%)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[i]) for i in range(len(series))]
    ax.legend(handles, series, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(series), frameon=False)


def save(fig, name):
    CHARTS_DIR.mkdir(exist_ok=True)
    path = CHARTS_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def main():
    data = load_latest()
    variants = data["variants"]
    if len(variants) > len(COLORS):
        sys.exit(f"The charts have colours for {len(COLORS)} setups; this file has {len(variants)}. "
                 "Evaluate fewer models at a time.")
    labels = [v["label"] for v in variants]
    s = [v["summary"] for v in variants]

    # 1. accuracy by task
    groups = ["Factual", "Reasoning", "Hard reasoning", "Tool use", "Structured output\n(schema enforced)"]
    values = [[x["factual_accuracy"], x["reasoning_accuracy"], x.get("hard_reasoning_accuracy"), x["tool_success"],
               x["structured"].get("schema enforced", {}).get("correct")] for x in s]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    grouped_bars(ax, groups, labels, values)
    ax.set_title("Answer quality by task", loc="left")
    save(fig, "quality_by_task.png")

    # 2. tool use step by step
    groups = ["Right tool\n(or none)", "Right arguments", "Right final answer"]
    values = [[x["right_tool"], x["right_arguments"], x["right_final_answer"]] for x in s]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    grouped_bars(ax, groups, labels, values)
    ax.set_title(f"Tool use ({data['questions']['tools']} tasks)", loc="left")
    save(fig, "tool_use.png")

    # 3. quality against speed: one dot per setup, named next to it
    fig, ax = plt.subplots(figsize=(8, 5))
    placed = []  # (seconds, score) of labels already drawn, to move close ones apart
    longest = max((x["speed"]["median_seconds_per_answer"] for x in s if "speed" in x), default=1) or 1
    for i, (label, x) in enumerate(zip(labels, s)):
        if "speed" not in x:
            continue
        parts = [x["factual_accuracy"], x["reasoning_accuracy"], x.get("hard_reasoning_accuracy"), x["tool_success"],
                 x["structured"].get("schema enforced", {}).get("correct")]
        parts = [p for p in parts if p is not None]
        score = sum(parts) / len(parts)
        seconds = x["speed"]["median_seconds_per_answer"]
        ax.scatter(seconds, score, s=90, color=COLORS[i], edgecolor="white", linewidth=2, zorder=3)
        close = sum(1 for px, py in placed if abs(px - seconds) < 0.15 * longest and abs(py - score) < 8)
        placed.append((seconds, score))
        ax.annotate(f"{label}\n{score:.0f}%, {seconds:.1f} s", (seconds, score), xytext=(8, -4 - 26 * close),
                    textcoords="offset points", fontsize=9, color=TEXT, va="top" if close else "center",
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6} if close else None)
    ax.set_xlabel("median seconds per answer (lower is faster)")
    ax.set_ylabel("average accuracy over the 5 task groups (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(0, longest * 1.35)  # room for the labels on the right
    ax.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Quality against speed", loc="left")
    save(fig, "quality_vs_speed.png")


if __name__ == "__main__":
    main()
