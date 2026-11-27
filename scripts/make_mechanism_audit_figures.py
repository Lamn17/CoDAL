#!/usr/bin/env python3
"""Create clean single-panel bar charts for the mechanism audit.

The chart contains only the focal local-improvement comparison.  Query-state
composition and interpretation belong in the paper text, not in the figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FOCAL_CELLS = ("confident_conflict", "both_diffuse")
CELL_LABELS = {
    "confident_conflict": "Confident conflict",
    "both_diffuse": "Both diffuse",
}
CELL_COLORS = {
    "confident_conflict": "#B64342",
    "both_diffuse": "#9E9E9E",
}
METHOD_ORDER = ("CoDAL", "CEC", "BADGE", "CoreSet", "Entropy", "CB+SQ")


def publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.labelsize": 8,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.8,
            "legend.frameon": False,
            "legend.fontsize": 6.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def ordered_methods(frame: pd.DataFrame) -> list[str]:
    present = set(frame["method"].dropna().astype(str))
    ordered = [method for method in METHOD_ORDER if method in present]
    ordered.extend(method for method in sorted(present) if method not in ordered)
    return ordered


def seed_mean_ci(
    frame: pd.DataFrame, method: str, cell: str
) -> tuple[float, float | None, int]:
    selected = frame[(frame["method"] == method) & (frame["cell"] == cell)]
    if selected.empty:
        return float("nan"), None, 0
    by_seed = selected.groupby("seed")["local_nll_improvement"].mean().dropna()
    if by_seed.empty:
        return float("nan"), None, 0
    mean = float(by_seed.mean())
    if len(by_seed) < 2:
        return mean, None, int(len(by_seed))
    ci = float(1.96 * by_seed.std(ddof=1) / np.sqrt(len(by_seed)))
    return mean, ci, int(len(by_seed))


def plot_audit(csv_path: Path, output_stem: Path, dataset_label: str) -> list[Path]:
    frame = pd.read_csv(csv_path)
    required = {"method", "seed", "cell", "local_nll_improvement"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
    frame["method"] = frame["method"].astype(str)
    frame["cell"] = frame["cell"].astype(str)
    frame["local_nll_improvement"] = pd.to_numeric(
        frame["local_nll_improvement"], errors="coerce"
    )
    frame = frame[np.isfinite(frame["local_nll_improvement"])].copy()
    methods = ordered_methods(frame)
    if not methods:
        raise ValueError(f"No methods found in {csv_path}")

    publication_style()
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    x = np.arange(len(methods), dtype=float)
    width = 0.34
    all_bounds: list[float] = [0.0]

    for cell_index, cell in enumerate(FOCAL_CELLS):
        positions = x + (cell_index - 0.5) * width
        means: list[float] = []
        errors: list[float] = []
        seed_counts: list[int] = []
        for method in methods:
            mean, ci, n_seed = seed_mean_ci(frame, method, cell)
            means.append(mean)
            errors.append(0.0 if ci is None else ci)
            seed_counts.append(n_seed)
            if np.isfinite(mean):
                all_bounds.extend([mean - errors[-1], mean + errors[-1]])

        finite_means = np.asarray(means, dtype=float)
        visible = np.isfinite(finite_means)
        bars = ax.bar(
            positions[visible],
            finite_means[visible],
            width=width,
            color=CELL_COLORS[cell],
            edgecolor="white",
            linewidth=0.55,
            yerr=np.asarray(errors, dtype=float)[visible],
            error_kw={
                "ecolor": "#404040",
                "elinewidth": 0.8,
                "capsize": 2.2,
                "capthick": 0.8,
            },
            label=CELL_LABELS[cell],
            zorder=3,
        )

        # Numeric annotations are the only in-plot notation.  For a state that
        # was absent from the archived audit, show n/a instead of implying 0.
        visible_index = 0
        for method_index, mean in enumerate(means):
            if not np.isfinite(mean):
                ax.text(
                    positions[method_index],
                    0.0,
                    "n/a",
                    ha="center",
                    va="bottom",
                    fontsize=5.7,
                    color=CELL_COLORS[cell],
                    fontstyle="italic",
                    zorder=4,
                )
                continue
            error = errors[method_index]
            label_y = mean + error + 0.008 if mean >= 0 else mean - error - 0.008
            ax.text(
                positions[method_index],
                label_y,
                f"{mean:+.2f}",
                ha="center",
                va="bottom" if mean >= 0 else "top",
                fontsize=5.7,
                color="#303030",
                zorder=4,
            )
            visible_index += 1

    ax.axhline(0.0, color="#4D4D4D", linewidth=0.75, zorder=2)
    ax.set_xticks(x, methods)
    ax.set_xlabel("Acquisition method")
    ax.set_ylabel(r"Local $\Delta$NLL")
    ax.tick_params(axis="x", labelsize=7.0, pad=2)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=2,
        columnspacing=0.8,
        handlelength=1.0,
        handletextpad=0.35,
        borderaxespad=0,
    )

    low = min(all_bounds)
    high = max(all_bounds)
    span = max(high - low, 0.08)
    lower = low - 0.15 * span
    upper = high + 0.20 * span
    if lower > -0.01:
        lower = -0.01
    if upper < 0.01:
        upper = 0.01
    ax.set_ylim(lower, upper)
    fig.subplots_adjust(left=0.18, right=0.985, top=0.79, bottom=0.20)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    for suffix in (".pdf", ".png"):
        path = output_stem.with_suffix(suffix)
        fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.035)
        saved.append(path)
    plt.close(fig)
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("results_analysis/mechanism_audit"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("IEEE_Transactions_Templete/Figures/mechanism_audit"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    jobs = (
        ("fig1a_caltech101.csv", "fig1a_caltech101", "Caltech-101"),
        ("fig1a_dtd.csv", "fig1a_dtd", "DTD"),
    )
    for input_name, output_name, label in jobs:
        input_path = args.input_dir / input_name
        if not input_path.exists():
            raise SystemExit(f"Missing input CSV: {input_path}")
        saved = plot_audit(input_path, args.output_dir / output_name, label)
        print("Saved:", ", ".join(str(path) for path in saved))


if __name__ == "__main__":
    main()
