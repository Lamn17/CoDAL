"""Generate IEEE-style active-learning figures from archived JSON summaries.

The plots intentionally use only round-level summary files.  Per-sample
posterior/conflict diagnostics are not inferred because they are not archived.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs"
FIGURE_ROOT = ROOT / "IEEE_Transactions_Templete" / "Figures"

# Palette from the repository publication-figure guide.
COLORS = {
    "CoDAL": "#B64342",
    "CEC": "#0F4D92",
    "ALFA-Mix": "#8BCF8B",
    "Entropy": "#9A4D8E",
    "Random": "#CFCECE",
    "CoreSet": "#3775BA",
    "BADGE": "#42949E",
    "GCNAL": "#E9A6A1",
    "CBSQ": "#F0A33A",
}

MARKERS = {
    "CoDAL": "s",
    "CEC": "o",
    "ALFA-Mix": "^",
    "Entropy": "D",
    "Random": "x",
    "CoreSet": "P",
    "BADGE": "v",
    "GCNAL": "h",
    "CBSQ": "*",
}

# Display names used in paper legends.  Keep the canonical method keys above
# unchanged because they are also used to load the archived result folders.
DISPLAY_LABELS = {
    "CoreSet": "Core-set",
}

DATASETS_COOP = [
    ("DTD", "DTD"),
    ("CALTECH101", "Caltech-101"),
    ("EUROSAT", "EuroSAT"),
    ("FGVC_AIRCRAFT", "FGVC-Aircraft"),
    ("FLOWERS102", "Flowers-102"),
    ("UCF101", "UCF-101"),
]

DATASETS_TRANSFER = [
    ("DTD", "DTD"),
    ("FLOWERS102", "Flowers-102"),
    ("UCF101", "UCF-101"),
]

# Keep the CoOp figures visually consistent with the APT/MaPLe transfer
# figure.  The full six-dataset CoOp results remain in the tables and analysis
# files; this list controls only the compact representative-dataset plots.
DATASETS_COOP_REPRESENTATIVE = DATASETS_TRANSFER

COOP_ROOTS = {
    "Random": OUTPUT_ROOT / "coop_random_cfg_69a4b500331c",
    "Entropy": OUTPUT_ROOT / "coop_entropy_cfg_67ed89e10344",
    "CoreSet": OUTPUT_ROOT / "coop_200ep_5rounds" / "coop_coreset_cfg_60d657f66ff7",
    "BADGE": OUTPUT_ROOT / "coop_200ep_5rounds" / "coop_badge_cfg_1c0d81066dc1",
    "ALFA-Mix": OUTPUT_ROOT / "coop_200ep_5rounds" / "coop_alfamix_cfg_10b46cb1b004",
    "GCNAL": OUTPUT_ROOT / "coop_200ep_5rounds" / "coop_gcnal_cfg_6469576d64c2",
    "CBSQ": OUTPUT_ROOT / "coop_cbsq_cfg_7042b2cb7b1a",
    "CEC": OUTPUT_ROOT / "coop_cec_cfg_f8d46f9f144e",
    "CoDAL": OUTPUT_ROOT / "coop_codal_cfg_50bcc2212228",
}

TRANSFER_ROOTS = {
    "APT": {
        "Random": OUTPUT_ROOT / "apt_random_cfg_dd1550f7ec46",
        "Entropy": OUTPUT_ROOT / "apt_entropy_cfg_871820a8f843",
        "CoreSet": OUTPUT_ROOT / "apt_coreset_cfg_99fb731b63f0",
        "BADGE": OUTPUT_ROOT / "apt_badge_cfg_0edebdb98513",
        "CEC": OUTPUT_ROOT / "apt_cec_cfg_7ca119a5d06f",
        "CoDAL": OUTPUT_ROOT / "apt_codal_cfg_9c2af1518979",
        "CBSQ": OUTPUT_ROOT / "apt_cbsq_cfg_c79f75c08846",
    },
    "MaPLe": {
        "Random": OUTPUT_ROOT / "maple_random_cfg_706cf416eb7d",
        "Entropy": OUTPUT_ROOT / "maple_entropy_cfg_f2d858122fd0",
        "CoreSet": OUTPUT_ROOT / "maple_coreset_cfg_961894167625",
        "BADGE": OUTPUT_ROOT / "maple_badge_cfg_2afaaf55549b",
        "CEC": OUTPUT_ROOT / "maple_cec_cfg_6d72bde8bdc0",
        "CoDAL": OUTPUT_ROOT / "maple_codal_cfg_8b3d2501645d",
        "CBSQ": OUTPUT_ROOT / "maple_cbsq_cfg_2bf6114986d6",
    },
}


def canonical_dataset(name: str) -> str:
    value = name.upper().replace("-", "_")
    aliases = {
        "CALTECH_101": "CALTECH101",
        "FLOWER102": "FLOWERS102",
    }
    return aliases.get(value, value)


def load_root(root: Path) -> dict[str, dict[int, list[float]]]:
    """Return dataset -> round -> seed values for one method root."""
    values: dict[str, dict[int, list[float]]] = {}
    for path in sorted(root.glob("*/*/summary.json")):
        summary = json.loads(path.read_text())
        dataset = canonical_dataset(summary["dataset"])
        by_round = values.setdefault(dataset, {})
        for row in summary["rounds"]:
            by_round.setdefault(int(row["round"]), []).append(
                float(row["best_test_accuracy"])
            )
    return values


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 9.0,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#CFCECE",
            "grid.alpha": 0.55,
            "grid.linewidth": 0.55,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.0,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def curve(values: dict[str, dict[int, list[float]]], dataset: str):
    by_round = values.get(dataset, {})
    rounds = sorted(by_round)
    if len(rounds) < 5:
        return None
    rounds = rounds[:5]
    means = np.array([np.mean(by_round[r]) for r in rounds])
    stds = np.array([np.std(by_round[r], ddof=1) for r in rounds])
    return np.arange(1, len(rounds) + 1), means, stds


def plot_panel(
    axis: plt.Axes,
    loaded: dict[str, dict[str, dict[int, list[float]]]],
    dataset: str,
    methods: list[str],
    show_legend: bool = False,
) -> None:
    lows: list[float] = []
    highs: list[float] = []
    handles = []
    labels = []
    for method in methods:
        data = curve(loaded[method], dataset)
        if data is None:
            continue
        x, means, stds = data
        lows.extend((means - stds).tolist())
        highs.extend((means + stds).tolist())
        display_label = DISPLAY_LABELS.get(method, method)
        line, = axis.plot(
            x,
            means,
            color=COLORS[method],
            linewidth=1.45 if method == "CoDAL" else 1.0,
            marker=MARKERS[method],
            markersize=3.7,
            markerfacecolor="white",
            markeredgecolor=COLORS[method],
            markeredgewidth=0.75,
            label=display_label,
            zorder=3,
        )
        axis.fill_between(
            x,
            means - stds,
            means + stds,
            color=COLORS[method],
            alpha=0.12 if method == "CoDAL" else 0.08,
            linewidth=0,
            zorder=1,
        )
        handles.append(line)
        labels.append(display_label)

    axis.set_xticks(range(1, 6))
    axis.set_xlim(0.85, 5.15)
    axis.set_title(dataset, pad=4)
    if lows:
        span = max(highs) - min(lows)
        margin = max(0.7, 0.10 * span)
        axis.set_ylim(min(lows) - margin, max(highs) + margin)
    axis.set_axisbelow(True)

    if show_legend and handles:
        axis.legend(handles, labels, frameon=False)


def add_shared_legend(
    fig: plt.Figure,
    handles: list,
    labels: list[str],
    ncol: int,
    anchor_y: float = 0.015,
) -> None:
    """Place one compact legend outside the axes so it never covers curves."""
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, anchor_y),
        ncol=ncol,
        frameon=True,
        framealpha=0.90,
        facecolor="white",
        edgecolor="#CFCECE",
        borderpad=0.45,
        handlelength=1.7,
        columnspacing=0.8,
        fontsize=6.2,
    )


def save_figure(fig: plt.Figure, stem: str | list[str]) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    stems = [stem] if isinstance(stem, str) else stem
    for current_stem in stems:
        fig.savefig(FIGURE_ROOT / f"{current_stem}.pdf")
        fig.savefig(FIGURE_ROOT / f"{current_stem}.png", dpi=300)
    plt.close(fig)


def make_coop_figure() -> None:
    loaded = {method: load_root(root) for method, root in COOP_ROOTS.items()}
    methods = ["Random", "Entropy", "CoreSet", "BADGE", "ALFA-Mix", "GCNAL", "CBSQ", "CEC", "CoDAL"]
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.85), sharex=True)
    for index, (dataset, label) in enumerate(DATASETS_COOP_REPRESENTATIVE):
        axis = axes.flat[index]
        plot_panel(axis, loaded, dataset, methods)
        axis.set_title(label, pad=4)
        axis.set_xlabel("Cumulative label budget (%)")
        if index == 0:
            axis.set_ylabel("Accuracy (%)")
    handles, labels = axes.flat[-1].get_legend_handles_labels()
    add_shared_legend(fig, handles, labels, ncol=5)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.28, top=0.88, wspace=0.22)
    # Keep the historical filename used for the AULC panel, but store the
    # more informative round-level curves there as requested for the paper.
    save_figure(fig, ["coop_learning_curves", "coop_aulc_comparison"])


def make_transfer_figure() -> None:
    methods = ["Random", "Entropy", "CoreSet", "BADGE", "CBSQ", "CEC", "CoDAL"]
    loaded = {
        learner: {method: load_root(root) for method, root in roots.items()}
        for learner, roots in TRANSFER_ROOTS.items()
    }
    # Keep the original horizontal 2x3 presentation for the transfer figure.
    fig, axes = plt.subplots(2, 3, figsize=(8.0, 4.7), sharex=True)
    for row, learner in enumerate(["APT", "MaPLe"]):
        for col, (dataset, label) in enumerate(DATASETS_TRANSFER):
            axis = axes[row, col]
            plot_panel(axis, loaded[learner], dataset, methods)
            axis.set_title(f"{learner} — {label}", pad=4)
            if row == 1:
                axis.set_xlabel("Cumulative label budget (%)")
            if col == 0:
                axis.set_ylabel("Accuracy (%)")
    handles, labels = axes[0, 2].get_legend_handles_labels()
    add_shared_legend(fig, handles, labels, ncol=4)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.25, top=0.92, wspace=0.20, hspace=0.36)
    save_figure(fig, "prompt_learner_transfer")


def main() -> None:
    apply_style()
    make_coop_figure()
    make_transfer_figure()
    print(f"Wrote figures to {FIGURE_ROOT}")


if __name__ == "__main__":
    main()
