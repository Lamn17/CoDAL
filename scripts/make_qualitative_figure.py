"""Plot qualitative test predictions of zero-shot CLIP, CEC, and CoDAL.

Reads the JSON files written by ``qualitative_predictions.py`` and the
examples chosen in ``results_analysis/qualitative/selected.json`` (sampled
with a fixed seed inside each agreement category, not picked by hand).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.image import imread
from matplotlib.lines import Line2D

from make_paper_figures import apply_style, save_figure


ROOT = Path(__file__).resolve().parents[1]
QUAL_ROOT = ROOT / "results_analysis" / "qualitative"
DATASETS = [("DTD", "DTD", "DTD"), ("FLOWERS102", "Flowers102", "Flowers-102")]
METHODS = [("Zero-shot", "Zero-shot"), ("CEC", "CEC"), ("CoDAL", "CoDAL")]
GROUPS = [
    ("codal_only", "CoDAL correct, CEC wrong"),
    ("both_fix_zs", "Both correct, zero-shot wrong"),
    ("cec_only", "CEC correct, CoDAL wrong"),
]
WRONG = "#B3261E"
TEXT = "#222222"
MUTED = "#666666"


def pretty(name: str) -> str:
    return name.replace("_", " ")


def square(image):
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return image[top:top + side, left:left + side]


def ordered(examples: list[dict]) -> list[dict]:
    rank = {key: index for index, (key, _) in enumerate(GROUPS)}
    return sorted(examples, key=lambda example: rank[example["cat"]])


def main() -> None:
    apply_style()
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"]})
    selected = json.loads((QUAL_ROOT / "selected.json").read_text())
    columns = max(len(selected[key]) for key, _, _ in DATASETS)
    fig, axes = plt.subplots(len(DATASETS), columns, figsize=(7.16, 4.55))

    for row, (key, folder, label) in enumerate(DATASETS):
        data = json.loads((QUAL_ROOT / f"qual_{key}.json").read_text())
        names = data["classnames"]
        for col, example in enumerate(ordered(selected[key])):
            axis = axes[row, col]
            index = example["idx"]
            truth = data["labels"][index]
            axis.imshow(square(imread(QUAL_ROOT / "images" / folder / example["path"])))
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color("#9A9A9A")
            if col == 0:
                axis.set_ylabel(label, fontsize=8.5, labelpad=4)

            rows = [("GT", pretty(names[truth]), TEXT)]
            for method_key, method_label in METHODS:
                pred = data["methods"][method_key]["pred"][index]
                rows.append((method_label, pretty(names[pred]), TEXT if pred == truth else WRONG))
            for line, (name, value, color) in enumerate(rows):
                y = -0.05 - 0.098 * line
                axis.text(0.0, y, name, transform=axis.transAxes, fontsize=6.6, color=MUTED, va="top", ha="left")
                axis.text(0.40, y, value, transform=axis.transAxes, fontsize=6.6, color=color, va="top", ha="left")

    fig.subplots_adjust(left=0.035, right=0.995, top=0.925, bottom=0.115, wspace=0.10, hspace=0.62)

    # Group headers spanning the columns of each agreement category.
    categories = [example["cat"] for example in ordered(selected[DATASETS[0][0]])]
    for key, title in GROUPS:
        cols = [index for index, cat in enumerate(categories) if cat == key]
        if not cols:
            continue
        left = axes[0, cols[0]].get_position().x0
        right = axes[0, cols[-1]].get_position().x1
        top = axes[0, cols[0]].get_position().y1
        fig.add_artist(Line2D([left, right], [top + 0.012, top + 0.012], color=TEXT, linewidth=0.5))
        fig.text((left + right) / 2, top + 0.020, title, ha="center", va="bottom", fontsize=7.2, color=TEXT)

    save_figure(fig, "qualitative_predictions")


if __name__ == "__main__":
    main()
