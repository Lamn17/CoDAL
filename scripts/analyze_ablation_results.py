"""Summarize and plot the controlled CoDAL ablation archive.

The archive contains a 2x2 comparison of the acquisition score and coverage
rule on CoOp, three representative datasets, three seeds, and five rounds.
This script does not launch training; it only reads summary/config files.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_paper_figures import FIGURE_ROOT, OUTPUT_ROOT, apply_style, save_figure


ROOT = Path(__file__).resolve().parents[1]
ABLATION_ROOT = OUTPUT_ROOT / "ablation_100"
ANALYSIS_ROOT = ROOT / "results_analysis"

DATASETS = [
    ("DTD", "DTD"),
    ("Caltech-101", "Caltech-101"),
    ("Flowers102", "Flowers-102"),
]

VARIANT_ORDER = [
    "utility_conditional",
    "utility_vanilla",
    "entropy_conditional",
    "entropy_vanilla",
]
VARIANT_LABELS = {
    "utility_conditional": "CoDAL (Utility + Conditional)",
    "utility_vanilla": "Utility + Vanilla",
    "entropy_conditional": "Entropy + Conditional",
    "entropy_vanilla": "Entropy + Vanilla",
}
VARIANT_COLORS = {
    "utility_conditional": "#B64342",
    "utility_vanilla": "#777777",
    "entropy_conditional": "#F0A33A",
    "entropy_vanilla": "#0F4D92",
}
VARIANT_MARKERS = {
    "utility_conditional": "s",
    "utility_vanilla": "D",
    "entropy_conditional": "^",
    "entropy_vanilla": "o",
}


def load_records() -> list[dict]:
    records: list[dict] = []
    for summary_path in sorted(ABLATION_ROOT.glob("*/*/seed_*/summary.json")):
        config_path = summary_path.parent / "config.json"
        summary = json.loads(summary_path.read_text())
        config = json.loads(config_path.read_text())
        score = config["active_learning"]["codal_score"]
        coverage = config["active_learning"]["codal_coverage"]
        variant = f"{score}_{coverage}"
        rounds = sorted(summary["rounds"], key=lambda row: row["round"])
        accuracy = [float(row["best_test_accuracy"]) for row in rounds]
        x = np.arange(len(accuracy), dtype=float)
        aulc = float(np.trapezoid(accuracy, x) / (x[-1] - x[0]))
        records.append(
            {
                "variant": variant,
                "variant_label": VARIANT_LABELS[variant],
                "dataset": summary["dataset"],
                "seed": int(summary["seed"]),
                "rounds": accuracy,
                "final_accuracy": accuracy[-1],
                "aulc": aulc,
            }
        )
    return records


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(np.mean(array)), float(np.std(array, ddof=1))


def write_csv_outputs(records: list[dict]) -> None:
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        by_group[(record["variant"], record["dataset"])].append(record)

    seed_rows = []
    summary_rows = []
    for record in records:
        seed_rows.append(
            {
                "variant": record["variant"],
                "variant_label": record["variant_label"],
                "dataset": record["dataset"],
                "seed": record["seed"],
                "final_accuracy": record["final_accuracy"],
                "aulc": record["aulc"],
                **{f"round_{index + 1}_accuracy": value for index, value in enumerate(record["rounds"])},
            }
        )

    for variant in VARIANT_ORDER:
        for dataset, _ in DATASETS:
            group = by_group[(variant, dataset)]
            final_mean, final_std = mean_std([row["final_accuracy"] for row in group])
            aulc_mean, aulc_std = mean_std([row["aulc"] for row in group])
            summary_rows.append(
                {
                    "variant": variant,
                    "variant_label": VARIANT_LABELS[variant],
                    "dataset": dataset,
                    "n_seeds": len(group),
                    "final_accuracy_mean": final_mean,
                    "final_accuracy_std": final_std,
                    "aulc_mean": aulc_mean,
                    "aulc_std": aulc_std,
                }
            )

    with (ANALYSIS_ROOT / "ablation_by_seed.csv").open("w", newline="") as handle:
        fields = list(seed_rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(seed_rows)

    with (ANALYSIS_ROOT / "ablation_summary.csv").open("w", newline="") as handle:
        fields = list(summary_rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)


def make_curve_figure(records: list[dict]) -> None:
    apply_style()
    by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        by_group[(record["variant"], record["dataset"])].append(record)

    # This figure is inserted at two-column width so the three dataset panels
    # remain readable without adding a mostly empty reference page.
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.75), sharex=True)
    for index, (dataset, label) in enumerate(DATASETS):
        axis = axes[index]
        all_lows: list[float] = []
        all_highs: list[float] = []
        for variant in VARIANT_ORDER:
            group = by_group[(variant, dataset)]
            curves = np.asarray([row["rounds"] for row in group], dtype=float)
            means = np.mean(curves, axis=0)
            stds = np.std(curves, axis=0, ddof=1)
            x = np.arange(1, len(means) + 1)
            all_lows.extend((means - stds).tolist())
            all_highs.extend((means + stds).tolist())
            axis.plot(
                x,
                means,
                color=VARIANT_COLORS[variant],
                linewidth=1.65 if variant == "utility_conditional" else 1.1,
                marker=VARIANT_MARKERS[variant],
                markersize=3.9,
                markerfacecolor="white",
                markeredgecolor=VARIANT_COLORS[variant],
                markeredgewidth=0.8,
                label=VARIANT_LABELS[variant],
                zorder=3,
            )
            axis.fill_between(
                x,
                means - stds,
                means + stds,
                color=VARIANT_COLORS[variant],
                alpha=0.12 if variant == "utility_conditional" else 0.07,
                linewidth=0,
                zorder=1,
            )
        axis.set_title(label, pad=4)
        axis.set_xlabel("Cumulative label budget (%)")
        axis.set_xticks(range(1, 6))
        axis.set_xlim(0.85, 5.15)
        axis.set_axisbelow(True)
        if index == 0:
            axis.set_ylabel("Accuracy (%)")
        span = max(all_highs) - min(all_lows)
        margin = max(0.7, 0.10 * span)
        axis.set_ylim(min(all_lows) - margin, max(all_highs) + margin)

    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=4,
        frameon=True,
        framealpha=0.90,
        facecolor="white",
        edgecolor="#CFCECE",
        borderpad=0.45,
        handlelength=1.7,
        columnspacing=1.0,
        fontsize=6.5,
    )
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.27, top=0.88, wspace=0.22)
    save_figure(fig, "codal_ablation_curves")


def main() -> None:
    records = load_records()
    expected = len(VARIANT_ORDER) * len(DATASETS) * 3
    if len(records) != expected:
        raise SystemExit(f"Expected {expected} ablation summaries, found {len(records)}.")
    if any(len(record["rounds"]) != 5 for record in records):
        raise SystemExit("At least one ablation summary does not contain five rounds.")
    write_csv_outputs(records)
    make_curve_figure(records)
    print(f"Analyzed {len(records)} ablation summaries and wrote the figure/CSVs.")


if __name__ == "__main__":
    main()
