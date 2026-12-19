"""Figures for research/README.md, generated from the JSON files in research/results/.

    python research/figures/make_figures.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"

TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA, NEUTRAL = "#257de0", "#f47230", "#00b894", "#b4b4b4"
SETTINGS = [(5, 1), (10, 1), (10, 5)]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_2,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "figure.facecolor": SURFACE,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def load(name):
    return json.loads((RESULTS / name).read_text())


def setting_label(n, k):
    return f"{n}-way {k}-shot"


def paired_bars(ax, before, after, labels, before_name, after_name):
    x = np.arange(len(labels))
    w = 0.36
    for offset, values, color, name in ((-w / 2, before, NEUTRAL, before_name), (w / 2, after, BLUE, after_name)):
        bars = ax.bar(x + offset, values, w - 0.03, color=color, label=name, zorder=2)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9, color=TEXT)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_ylim(0, max(max(before), max(after)) * 1.15)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0.2)


def fig_detection():
    rows = load("results_baseline.json")

    def acc(version, n, k):
        for r in rows:
            folder = r.get("landmarks_dir", "")
            if (r["checkpoint"].endswith("weights.h5") and r["n_episodes"] == 1000 and not r.get("use_presence")
                    and folder.endswith(version) and (r["n_way"], r["k_shot"]) == (n, k)):
                return 100 * r["mean_accuracy"]
        raise KeyError((version, n, k))

    fig, ax = plt.subplots(figsize=(6, 3.4))
    paired_bars(ax, [acc("wlasl_landmarks", n, k) for n, k in SETTINGS],
                [acc("wlasl_landmarks_v2", n, k) for n, k in SETTINGS],
                [setting_label(n, k) for n, k in SETTINGS], "Zero-filled missing hands", "Pose hold + window drop")
    ax.set_title("Handling failed hand detections", loc="left", fontweight="bold", pad=26)
    fig.savefig(HERE / "fig_detection.png")


def fig_latency():
    rows = sorted(load("results_latency.json"), key=lambda r: r["n_classes"])
    n = [r["n_classes"] for r in rows]
    per_rec = [r["ms_per_query_per_recording"] for r in rows]
    dba = [r["ms_per_query_dba"] for r in rows]

    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for values, color, name in ((per_rec, NEUTRAL, "One prototype per recording"), (dba, BLUE, "One DBA prototype per sign")):
        ax.plot(n, values, color=color, linewidth=2, marker="o", markersize=6, zorder=2)
        ax.annotate(name, (n[-1], values[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.annotate(f"{per_rec[-1] / dba[-1]:.1f}x faster", (n[-1], (per_rec[-1] + dba[-1]) / 2), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT_2)
    ax.set_xticks(n)
    ax.set_xlabel("Registered signs (5 recordings each)")
    ax.set_ylabel("Matching time per query (ms)")
    ax.set_title("Matching cost grows with vocabulary size", loc="left", fontweight="bold")
    fig.savefig(HERE / "fig_latency.png")


def fig_continuous():
    rows = load("results_continuous.json")

    def pick(strategy, debounce, q=None, threshold=None):
        for r in rows:
            if r["strategy"] == strategy and r["debounce"] == debounce and r.get("auto_threshold_q") == q:
                if threshold is None or abs(r["threshold"] - threshold) < 1e-6:
                    return r
        raise KeyError((strategy, debounce, q, threshold))

    configs = [
        ("As shipped\nfixed 0.9", pick("per_recording", 1, threshold=0.9)),
        ("Hand-tuned\n0.35 + debounce", pick("per_recording", 3, threshold=0.35)),
        ("DBA prototypes\nhand-tuned 0.35", pick("dba", 3, threshold=0.35)),
        ("DBA prototypes\ncalibrated", pick("dba", 3, q=0.5)),
    ]
    labels = [c[0] for c in configs]
    parts = [("Substitutions", "sub_rate", BLUE), ("Deletions", "del_rate", AQUA), ("Insertions", "ins_rate", ORANGE)]

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    bottom = np.zeros(len(configs))
    for name, key, color in parts:
        values = np.array([100 * c[1][key] for c in configs])
        ax.bar(labels, values, 0.55, bottom=bottom, color=color, label=name,
               edgecolor=SURFACE, linewidth=1.5, zorder=2)
        bottom += values
    for i, (_, row) in enumerate(configs):
        ax.annotate(f"{100 * row['WER']:.1f}%", (i, bottom[i]), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=9, color=TEXT)
    ax.set_ylabel("Word error rate (%)")
    ax.set_ylim(0, 310)
    ax.legend(loc="upper right")
    ax.set_title("Continuous signing: error rate by decoder setting", loc="left", fontweight="bold")
    fig.savefig(HERE / "fig_continuous.png")


def fig_transfer():
    rows = load("results_ft_transfer.json")

    def acc(model, n, k):
        for r in rows:
            if r["model"] == model and r["subset"] == "clean11" and (r["n_way"], r["k_shot"]) == (n, k):
                return 100 * r["mean_accuracy"]
        raise KeyError((model, n, k))

    fig, ax = plt.subplots(figsize=(6, 3.4))
    paired_bars(ax, [acc("baseline", n, k) for n, k in SETTINGS],
                [acc("soft_g0.1_l2_r3_ep30", n, k) for n, k in SETTINGS],
                [setting_label(n, k) for n, k in SETTINGS], "Original encoder", "Fine-tuned: Soft-DTW + L2")
    ax.set_title("Accuracy on signs never seen in training", loc="left", fontweight="bold", pad=26)
    fig.savefig(HERE / "fig_transfer.png")


def fig_calibration():
    data = load("calibration_scores.json")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bins = np.linspace(0, 1.2, 37)
    handles = []
    for key, color, name in (("per_recording", NEUTRAL, "Per-recording"), ("dba", BLUE, "DBA")):
        ax.hist(data[key]["scores"], bins=bins, histtype="step", linewidth=2, color=color, zorder=2)
        t = data[key]["threshold"]
        ax.axvline(t, color=color, linewidth=1.5, linestyle=(0, (4, 2)), zorder=3)
        handles.append(plt.Line2D([], [], color=color, linewidth=2, label=f"{name} (threshold {t:.2f}, dashed)"))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.4)
    ax.legend(handles=handles, loc="upper right", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=1)
    ax.set_xlabel("Leave-one-out score of a genuine sign (normalized DTW cost)")
    ax.set_ylabel("Recordings")
    ax.set_title("Thresholds fitted from the user's own recordings", loc="left", fontweight="bold")
    fig.savefig(HERE / "fig_calibration.png")


if __name__ == "__main__":
    for make in (fig_detection, fig_latency, fig_continuous, fig_transfer, fig_calibration):
        make()
        print(make.__name__)
