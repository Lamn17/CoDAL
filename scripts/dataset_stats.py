#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from rich.console import Console
from rich.table import Table


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {
    "train": "train",
    "val": "val",
    "eval": "val",
    "test": "test",
}
ORDERED_SPLITS = ("train", "val", "test")


@dataclass
class DatasetStats:
    name: str
    classes: int
    train: int
    val: int
    test: int
    total: int
    avg_per_class: float
    med_per_class: float
    ratio: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print dataset statistics with Rich tables.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("datasets"),
        help="Datasets root directory (default: datasets)",
    )
    return parser.parse_args()


def collect_class_image_counts(split_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for p in split_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            rel = p.relative_to(split_dir)
            if len(rel.parts) >= 2:
                class_name = rel.parts[0]
            else:
                class_name = "__root__"
            counts[class_name] = counts.get(class_name, 0) + 1
    return counts


def make_ratio(train: int, val: int, test: int) -> str:
    values = [train, val, test]
    if sum(values) == 0:
        return "0.0 : 0.0 : 0.0"
    total = sum(values)

    # Convert to "tenths of 10" (sum must be exactly 100 -> 10.0).
    raw = [(v * 100.0) / total for v in values]
    tenths = [int(x) for x in raw]
    remain = 100 - sum(tenths)

    # Largest-remainder method for stable rounding with exact sum.
    order = sorted(range(len(values)), key=lambda i: (raw[i] - tenths[i]), reverse=True)
    for i in range(remain):
        tenths[order[i % len(order)]] += 1

    reduced = [t / 10.0 for t in tenths]
    return f"{reduced[0]:.1f} : {reduced[1]:.1f} : {reduced[2]:.1f}"


def scan_dataset(dataset_dir: Path) -> DatasetStats:
    split_counts = {name: 0 for name in ORDERED_SPLITS}
    class_counts: dict[str, int] = {}

    for child in sorted(dataset_dir.iterdir()):
        if not child.is_dir():
            continue
        mapped = SPLIT_ALIASES.get(child.name.lower())
        if mapped is None:
            continue
        split_class_counts = collect_class_image_counts(child)
        split_counts[mapped] += sum(split_class_counts.values())
        for class_name, image_count in split_class_counts.items():
            class_counts[class_name] = class_counts.get(class_name, 0) + image_count

    total = split_counts["train"] + split_counts["val"] + split_counts["test"]
    class_count = len(class_counts)
    avg_per_class = total / class_count if class_count else 0.0
    med_per_class = float(median(class_counts.values())) if class_counts else 0.0

    return DatasetStats(
        name=dataset_dir.name,
        classes=class_count,
        train=split_counts["train"],
        val=split_counts["val"],
        test=split_counts["test"],
        total=total,
        avg_per_class=avg_per_class,
        med_per_class=med_per_class,
        ratio=make_ratio(split_counts["train"], split_counts["val"], split_counts["test"]),
    )


def build_main_table(rows: list[DatasetStats]) -> Table:
    table = Table(title="Dataset Statistics", show_lines=False)
    table.add_column("Dataset", style="cyan", no_wrap=True)
    table.add_column("Classes", justify="right")
    table.add_column("Train", justify="right")
    table.add_column("Val", justify="right")
    table.add_column("Test", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Avg Img/Class", justify="right")
    table.add_column("Med Img/Class", justify="right")
    table.add_column("Train:Val:Test", justify="right", no_wrap=True)

    for row in rows:
        table.add_row(
            row.name,
            f"{row.classes:,}",
            f"{row.train:,}",
            f"{row.val:,}",
            f"{row.test:,}",
            f"{row.total:,}",
            f"{row.avg_per_class:,.2f}",
            f"{row.med_per_class:,.2f}",
            row.ratio,
        )
    return table


def build_average_table(rows: list[DatasetStats]) -> Table:
    n = len(rows)
    avg_classes = sum(r.classes for r in rows) / n
    avg_train = sum(r.train for r in rows) / n
    avg_val = sum(r.val for r in rows) / n
    avg_test = sum(r.test for r in rows) / n
    avg_total = sum(r.total for r in rows) / n
    avg_img_class = sum(r.avg_per_class for r in rows) / n
    avg_med_img_class = sum(r.med_per_class for r in rows) / n

    overall_train = sum(r.train for r in rows)
    overall_val = sum(r.val for r in rows)
    overall_test = sum(r.test for r in rows)
    overall_ratio = make_ratio(overall_train, overall_val, overall_test)

    table = Table(title="Average Summary", show_lines=False)
    table.add_column("Datasets", justify="right")
    table.add_column("Avg Classes", justify="right")
    table.add_column("Avg Train", justify="right")
    table.add_column("Avg Val", justify="right")
    table.add_column("Avg Test", justify="right")
    table.add_column("Avg Total", justify="right")
    table.add_column("Avg Img/Class", justify="right")
    table.add_column("Avg Med Img/Class", justify="right")
    table.add_column("Overall Ratio", justify="right", no_wrap=True)
    table.add_row(
        str(n),
        f"{avg_classes:,.2f}",
        f"{avg_train:,.2f}",
        f"{avg_val:,.2f}",
        f"{avg_test:,.2f}",
        f"{avg_total:,.2f}",
        f"{avg_img_class:,.2f}",
        f"{avg_med_img_class:,.2f}",
        overall_ratio,
    )
    return table


def main() -> None:
    args = parse_args()
    root = args.root
    if not root.is_dir():
        raise FileNotFoundError(f"Datasets root not found: {root}")

    dataset_dirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
    if not dataset_dirs:
        raise RuntimeError(f"No dataset directories found in: {root}")

    rows = [scan_dataset(d) for d in dataset_dirs]
    rows = [r for r in rows if r.total > 0]
    if not rows:
        raise RuntimeError(f"No image files found under: {root}")

    console = Console()
    console.print(build_main_table(rows))
    console.print()
    console.print(build_average_table(rows))


if __name__ == "__main__":
    main()
