"""Analyze archived active-learning results without rerunning training.

This script turns the existing round-level JSON files into paper-ready
statistics, paired comparisons, query-cost summaries, and publication figures.
It deliberately does not modify checkpoints or launch experiments.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from scipy.stats import t as student_t
    from scipy.stats import rankdata, ttest_rel, wilcoxon
except Exception:  # pragma: no cover - the repository environment normally has scipy
    student_t = None
    rankdata = ttest_rel = wilcoxon = None

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from make_paper_figures import (  # noqa: E402
    COLORS,
    COOP_ROOTS,
    DATASETS_COOP,
    DATASETS_COOP_REPRESENTATIVE,
    DATASETS_TRANSFER,
    FIGURE_ROOT,
    OUTPUT_ROOT,
    TRANSFER_ROOTS,
    apply_style,
    save_figure,
)


ANALYSIS_ROOT = ROOT / "results_analysis"
ROUNDS = [0, 1, 2, 3, 4]
ROUND_LABELS = {round_id: index + 1 for index, round_id in enumerate(ROUNDS)}
METHOD_ORDER = ["Random", "Entropy", "CoreSet", "BADGE", "ALFA-Mix", "GCNAL", "CBSQ", "CEC", "CoDAL"]
DISPLAY_DATASETS = {
    dataset: label for dataset, label in DATASETS_COOP + DATASETS_TRANSFER
}


def canonical_dataset(name: str) -> str:
    value = name.upper().replace("-", "_")
    aliases = {
        "CALTECH_101": "CALTECH101",
        "FLOWER102": "FLOWERS102",
    }
    return aliases.get(value, value)


def experiment_roots() -> list[tuple[str, str, Path]]:
    roots: list[tuple[str, str, Path]] = []
    for method, path in COOP_ROOTS.items():
        roots.append(("CoOp", method, path))
    for learner, learner_roots in TRANSFER_ROOTS.items():
        for method, path in learner_roots.items():
            roots.append((learner, method, path))
    return roots


def load_metrics(learner: str, method: str, root: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(root.glob("*/*/round_*/metrics.json")):
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        dataset = canonical_dataset(path.parents[2].name)
        seed_part = path.parents[1].name
        seed = int(seed_part.split("_")[-1])
        round_id = int(payload["round"])
        rows.append(
            {
                "learner": learner,
                "method": method,
                "dataset": dataset,
                "seed": seed,
                "round": round_id,
                "round_label": ROUND_LABELS.get(round_id, round_id + 1),
                "accuracy": float(payload["best_test_accuracy"]),
                "query_seconds": float(payload.get("query_elapsed_seconds", math.nan)),
                "elapsed_seconds": float(payload.get("elapsed_seconds", math.nan)),
                "class_count_variance": float(
                    payload.get("labeled_class_count_variance", math.nan)
                ),
                "num_labeled": int(payload.get("num_labeled", 0)),
            }
        )
    return rows


def load_all_rows() -> list[dict]:
    rows: list[dict] = []
    for learner, method, root in experiment_roots():
        rows.extend(load_metrics(learner, method, root))
    return rows


def mean_std_ci(values: list[float]) -> tuple[float, float, float]:
    clean = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if clean.size == 0:
        return math.nan, math.nan, math.nan
    mean = float(np.mean(clean))
    if clean.size == 1:
        return mean, 0.0, 0.0
    std = float(np.std(clean, ddof=1))
    if student_t is None:
        critical = 1.96
    else:
        critical = float(student_t.ppf(0.975, clean.size - 1))
    ci = critical * std / math.sqrt(clean.size)
    return mean, std, float(ci)


def write_csv(filename: str, rows: list[dict], fieldnames: list[str]) -> None:
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    with (ANALYSIS_ROOT / filename).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def grouped(rows: list[dict], keys: tuple[str, ...]) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def build_aulc(rows: list[dict]) -> list[dict]:
    groups = grouped(rows, ("learner", "method", "dataset", "seed"))
    result: list[dict] = []
    for (learner, method, dataset, seed), group in sorted(groups.items()):
        by_round = {row["round"]: row for row in group}
        points = [by_round[round_id] for round_id in ROUNDS if round_id in by_round]
        if len(points) < 2:
            continue
        y = np.asarray([point["accuracy"] for point in points], dtype=float)
        x = np.arange(len(y), dtype=float)
        auc = float(np.trapezoid(y, x) / (x[-1] - x[0]))
        result.append(
            {
                "learner": learner,
                "method": method,
                "dataset": dataset,
                "seed": seed,
                "rounds_available": len(points),
                "aulc_accuracy": auc,
                "final_accuracy": float(y[-1]),
            }
        )
    return result


def summarize_aulc(aulc_rows: list[dict]) -> list[dict]:
    result: list[dict] = []
    for key, group in grouped(aulc_rows, ("learner", "method", "dataset")).items():
        learner, method, dataset = key
        values = [row["aulc_accuracy"] for row in group]
        mean, std, ci = mean_std_ci(values)
        result.append(
            {
                "learner": learner,
                "method": method,
                "dataset": dataset,
                "dataset_label": DISPLAY_DATASETS.get(dataset, dataset),
                "n_seeds": len(values),
                "aulc_mean": mean,
                "aulc_std": std,
                "aulc_ci95": ci,
            }
        )
    return sorted(result, key=lambda row: (row["learner"], row["dataset"], METHOD_ORDER.index(row["method"]) if row["method"] in METHOD_ORDER else 99))


def summarize_accuracy(rows: list[dict]) -> list[dict]:
    result: list[dict] = []
    for key, group in grouped(rows, ("learner", "method", "dataset", "round")) .items():
        learner, method, dataset, round_id = key
        values = [row["accuracy"] for row in group]
        mean, std, ci = mean_std_ci(values)
        result.append(
            {
                "learner": learner,
                "method": method,
                "dataset": dataset,
                "round": round_id,
                "round_label": ROUND_LABELS.get(round_id, round_id + 1),
                "n_seeds": len(values),
                "accuracy_mean": mean,
                "accuracy_std": std,
                "accuracy_ci95": ci,
            }
        )
    return sorted(result, key=lambda row: (row["learner"], row["dataset"], row["round"], row["method"]))


def paired_comparisons(aulc_rows: list[dict]) -> list[dict]:
    result: list[dict] = []
    rng = np.random.default_rng(20261012)
    by_cell = grouped(aulc_rows, ("learner", "dataset"))
    for (learner, dataset), cell in sorted(by_cell.items()):
        methods = {row["method"] for row in cell}
        if "CoDAL" not in methods:
            continue
        codal = {row["seed"]: row["aulc_accuracy"] for row in cell if row["method"] == "CoDAL"}
        for baseline in sorted(methods - {"CoDAL"}, key=lambda value: METHOD_ORDER.index(value) if value in METHOD_ORDER else 99):
            base = {row["seed"]: row["aulc_accuracy"] for row in cell if row["method"] == baseline}
            seeds = sorted(set(codal) & set(base))
            if not seeds:
                continue
            codal_values = np.asarray([codal[seed] for seed in seeds], dtype=float)
            base_values = np.asarray([base[seed] for seed in seeds], dtype=float)
            delta = codal_values - base_values
            if ttest_rel is None or len(seeds) < 2:
                p_value = math.nan
            else:
                p_value = float(ttest_rel(codal_values, base_values).pvalue)
            if wilcoxon is None or len(seeds) < 2 or np.allclose(delta, 0.0):
                wilcoxon_p = math.nan
            else:
                try:
                    wilcoxon_p = float(
                        wilcoxon(delta, alternative="two-sided", method="exact").pvalue
                    )
                except ValueError:
                    wilcoxon_p = math.nan
            if len(delta) >= 2:
                bootstrap_means = np.asarray(
                    [
                        np.mean(rng.choice(delta, size=len(delta), replace=True))
                        for _ in range(10000)
                    ],
                    dtype=float,
                )
                bootstrap_low, bootstrap_high = np.percentile(bootstrap_means, [2.5, 97.5])
            else:
                bootstrap_low = bootstrap_high = float(delta[0]) if len(delta) else math.nan
            result.append(
                {
                    "learner": learner,
                    "dataset": dataset,
                    "baseline": baseline,
                    "n_paired_seeds": len(seeds),
                    "codal_aulc_mean": float(np.mean(codal_values)),
                    "baseline_aulc_mean": float(np.mean(base_values)),
                    "mean_delta_codal_minus_baseline": float(np.mean(delta)),
                    "p_value_paired_t": p_value,
                    "p_value_wilcoxon_exact": wilcoxon_p,
                    "bootstrap_delta_ci95_low": float(bootstrap_low),
                    "bootstrap_delta_ci95_high": float(bootstrap_high),
                    "codal_wins": int(np.sum(delta > 0)),
                    "ties": int(np.sum(np.isclose(delta, 0.0))),
                    "codal_losses": int(np.sum(delta < 0)),
                }
            )
    for learner in sorted({row["learner"] for row in result}):
        subset = [row for row in result if row["learner"] == learner and np.isfinite(row["p_value_wilcoxon_exact"])]
        m = len(subset)
        ordered = sorted(subset, key=lambda row: row["p_value_wilcoxon_exact"])
        previous = 0.0
        for index, row in enumerate(ordered):
            adjusted = min(
                1.0,
                max(previous, row["p_value_wilcoxon_exact"] * (m - index)),
            )
            row["p_value_wilcoxon_holm"] = float(adjusted)
            row["significant_holm_05"] = int(adjusted < 0.05)
            previous = adjusted
        for row in result:
            if row["learner"] == learner and "p_value_wilcoxon_holm" not in row:
                row["p_value_wilcoxon_holm"] = math.nan
                row["significant_holm_05"] = 0
    return result


def method_ranks(aulc_summary: list[dict]) -> tuple[list[dict], list[dict]]:
    per_dataset: list[dict] = []
    for (learner, dataset), cell in grouped(aulc_summary, ("learner", "dataset")).items():
        values = np.asarray([row["aulc_mean"] for row in cell], dtype=float)
        ranks = rankdata(-values, method="average") if rankdata is not None else np.argsort(np.argsort(-values)) + 1
        for row, rank in zip(cell, ranks):
            per_dataset.append(
                {
                    "learner": learner,
                    "dataset": dataset,
                    "method": row["method"],
                    "aulc_mean": row["aulc_mean"],
                    "rank": float(rank),
                }
            )
    aggregate: list[dict] = []
    for (learner, method), cell in grouped(per_dataset, ("learner", "method")).items():
        ranks = [row["rank"] for row in cell]
        aggregate.append(
            {
                "learner": learner,
                "method": method,
                "n_datasets": len(ranks),
                "average_rank": float(np.mean(ranks)),
                "rank_std": float(np.std(ranks, ddof=1)) if len(ranks) > 1 else 0.0,
            }
        )
    return per_dataset, sorted(aggregate, key=lambda row: (row["learner"], row["average_rank"]))


def win_tie_loss(rows: list[dict]) -> list[dict]:
    result: list[dict] = []
    by_cell = grouped(rows, ("learner", "dataset", "round"))
    for (learner, dataset, round_id), cell in sorted(by_cell.items()):
        codal = {row["seed"]: row["accuracy"] for row in cell if row["method"] == "CoDAL"}
        if not codal:
            continue
        methods = sorted(
            {row["method"] for row in cell if row["method"] != "CoDAL"},
            key=lambda value: METHOD_ORDER.index(value) if value in METHOD_ORDER else 99,
        )
        for baseline in methods:
            base = {row["seed"]: row["accuracy"] for row in cell if row["method"] == baseline}
            seeds = sorted(set(codal) & set(base))
            delta = np.asarray([codal[seed] - base[seed] for seed in seeds], dtype=float)
            result.append(
                {
                    "learner": learner,
                    "dataset": dataset,
                    "round": round_id,
                    "round_label": ROUND_LABELS.get(round_id, round_id + 1),
                    "baseline": baseline,
                    "n_paired_seeds": len(seeds),
                    "wins": int(np.sum(delta > 0)),
                    "ties": int(np.sum(np.isclose(delta, 0.0))),
                    "losses": int(np.sum(delta < 0)),
                    "mean_delta": float(np.mean(delta)) if len(delta) else math.nan,
                }
            )
    return result


def summarize_query_cost(rows: list[dict]) -> list[dict]:
    result: list[dict] = []
    for key, group in grouped(rows, ("learner", "method", "dataset", "round")).items():
        learner, method, dataset, round_id = key
        output = {
            "learner": learner,
            "method": method,
            "dataset": dataset,
            "round": round_id,
            "round_label": ROUND_LABELS.get(round_id, round_id + 1),
            "n_seeds": len(group),
        }
        for source, target in [
            ("query_seconds", "query_seconds"),
            ("elapsed_seconds", "elapsed_seconds"),
            ("class_count_variance", "class_count_variance"),
        ]:
            mean, std, ci = mean_std_ci([row[source] for row in group])
            output[f"{target}_mean"] = mean
            output[f"{target}_std"] = std
            output[f"{target}_ci95"] = ci
        result.append(output)
    return sorted(result, key=lambda row: (row["learner"], row["dataset"], row["round"], row["method"]))


def make_aulc_figure(aulc_summary: list[dict]) -> None:
    apply_style()
    available = {
        (row["learner"], row["dataset"], row["method"]): row
        for row in aulc_summary
    }
    datasets = [(dataset, label) for dataset, label in DATASETS_COOP_REPRESENTATIVE]
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.85), sharey=False)
    methods = ["Random", "Entropy", "CoreSet", "BADGE", "ALFA-Mix", "GCNAL", "CBSQ", "CEC", "CoDAL"]
    colors = [COLORS.get(method, "#777777") for method in methods]
    for index, (dataset, label) in enumerate(datasets):
        axis = axes.flat[index]
        entries = [available.get(("CoOp", dataset, method), {}) for method in methods]
        x = np.arange(len(methods))
        means = np.asarray([entry.get("aulc_mean", math.nan) for entry in entries], dtype=float)
        cis = np.asarray([entry.get("aulc_ci95", 0.0) for entry in entries], dtype=float)
        axis.bar(
            x,
            means,
            yerr=cis,
            capsize=2.0,
            color=colors,
            edgecolor="#444444",
            linewidth=0.45,
            error_kw={"elinewidth": 0.7, "ecolor": "#444444"},
        )
        axis.set_title(label, pad=4)
        axis.set_xticks(x)
        axis.set_xticklabels(["R", "E", "C", "B", "A", "G", "Q", "CEC", "CoDAL"], rotation=45, ha="right")
        axis.grid(axis="y")
        axis.set_axisbelow(True)
        if index == 0:
            axis.set_ylabel("AULC (accuracy)")
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=COLORS.get(method, "#777777"), edgecolor="#444444", linewidth=0.45)
        for method in methods
    ]
    fig.legend(handles, methods, loc="lower center", ncol=5, frameon=True, framealpha=0.90,
               facecolor="white", edgecolor="#CFCECE", bbox_to_anchor=(0.5, 0.015),
               fontsize=6.2)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.29, top=0.88, wspace=0.25)
    save_figure(fig, "coop_aulc_bars")


def make_codal_diagnostics_figure(rows: list[dict]) -> None:
    apply_style()
    codal = [row for row in rows if row["learner"] == "CoOp" and row["method"] == "CoDAL"]
    groups = grouped(codal, ("dataset", "round"))
    datasets = [(dataset, label) for dataset, label in DATASETS_COOP_REPRESENTATIVE]
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.65), sharex=True)
    panels = [
        ("query_seconds", "Query time (s)"),
        ("class_count_variance", "Class-count variance"),
        ("elapsed_seconds", "Round time (s)"),
    ]
    for axis, (field, ylabel) in zip(axes, panels):
        for dataset, label in datasets:
            means = []
            stds = []
            x = np.arange(1, 6)
            for round_id in ROUNDS:
                values = [row[field] for row in groups.get((dataset, round_id), [])]
                mean, std, _ = mean_std_ci(values)
                means.append(mean)
                stds.append(std)
            axis.plot(x, means, marker="o", markersize=3.0, linewidth=1.0, label=label)
            axis.fill_between(x, np.asarray(means) - np.asarray(stds), np.asarray(means) + np.asarray(stds), alpha=0.08, linewidth=0)
        axis.set_xlabel("Cumulative label budget (%)")
        axis.set_ylabel(ylabel)
        axis.set_xticks(range(1, 6))
        axis.grid(True)
        axis.set_axisbelow(True)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=4,
        frameon=True,
        framealpha=0.9,
        fontsize=6.3,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.34, top=0.94, wspace=0.33)
    save_figure(fig, "codal_acquisition_diagnostics")


def write_report(
    rows: list[dict],
    aulc_summary: list[dict],
    paired: list[dict],
    query_summary: list[dict],
) -> None:
    lines = [
        "# Archived-results analysis",
        "",
        "This report is generated from the existing round-level JSON files; no training or baseline rerun was performed.",
        "",
        f"- Round-level records analyzed: {len(rows)}",
        f"- AULC seed records: {sum(1 for _ in build_aulc(rows))}",
        "- AULC is normalized trapezoidal integration across the five recorded rounds and is reported in accuracy percentage points.",
        "- Confidence intervals are two-sided 95% t intervals across seeds.",
        "- Paired tests compare CoDAL and each baseline on matching seeds within each dataset.",
        "- Exact paired Wilcoxon p-values are Holm-adjusted within each learner; bootstrap intervals use 10,000 deterministic resamples.",
        "",
        "## Main observations",
        "",
    ]
    for learner in ["CoOp", "APT", "MaPLe"]:
        cells = [row for row in aulc_summary if row["learner"] == learner]
        if not cells:
            continue
        deltas = [row["mean_delta_codal_minus_baseline"] for row in paired if row["learner"] == learner]
        positive = sum(value > 0 for value in deltas)
        lines.append(
            f"- {learner}: CoDAL has a positive paired AULC delta in {positive}/{len(deltas)} available dataset-baseline comparisons."
        )
    for learner in ["CoOp", "APT", "MaPLe"]:
        cells = [row for row in paired if row["learner"] == learner]
        significant = sum(row.get("significant_holm_05", 0) for row in cells)
        lines.append(
            f"- {learner}: {significant}/{len(cells)} CoDAL-vs-baseline comparisons remain significant after Holm correction using exact paired Wilcoxon tests."
        )
    codal_query = [row for row in query_summary if row["method"] == "CoDAL"]
    if codal_query:
        query_values = [row["query_seconds_mean"] for row in codal_query if np.isfinite(row["query_seconds_mean"])]
        lines.append(
            f"- CoDAL mean query time across recorded dataset-round cells: {float(np.mean(query_values)):.3f} seconds."
        )
    lines.extend(
        [
            "",
            "## Generated artifacts",
            "",
            "- coop_aulc_bars.pdf: CoOp AULC with 95% confidence intervals (not used in the main manuscript).",
            "- ablation_summary.csv and ablation_by_seed.csv: controlled 2x2 CoDAL component ablation summaries.",
            "- codal_acquisition_diagnostics.pdf: CoDAL query time, class-count variance, and round time.",
            "- paired_codal_vs_baselines.csv: paired AULC deltas, bootstrap intervals, exact Wilcoxon p-values, and Holm-adjusted p-values.",
            "- method_rank_summary.csv: average AULC rank across datasets.",
            "- win_tie_loss.csv: per-round paired outcomes.",
            "",
            "## Interpretation boundary",
            "",
            "These summaries strengthen the empirical presentation and expose stability/cost patterns. The separate three-seed 2x2 ablation evaluates the score and coverage choices, but does not establish the proposal's counterfactual utility, residual-conflict prediction, or per-sample conflict decomposition; those require saved per-sample diagnostics or targeted experiments.",
        ]
    )
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    (ANALYSIS_ROOT / "analysis_report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    rows = load_all_rows()
    if not rows:
        raise SystemExit("No metrics.json files found under the archived output roots.")
    aulc_rows = build_aulc(rows)
    aulc_summary = summarize_aulc(aulc_rows)
    accuracy_summary = summarize_accuracy(rows)
    paired = paired_comparisons(aulc_rows)
    outcomes = win_tie_loss(rows)
    query_summary = summarize_query_cost(rows)
    rank_rows, rank_summary = method_ranks(aulc_summary)

    write_csv(
        "aulc_by_seed.csv",
        aulc_rows,
        ["learner", "method", "dataset", "seed", "rounds_available", "aulc_accuracy", "final_accuracy"],
    )
    write_csv(
        "aulc_summary.csv",
        aulc_summary,
        ["learner", "method", "dataset", "dataset_label", "n_seeds", "aulc_mean", "aulc_std", "aulc_ci95"],
    )
    write_csv(
        "accuracy_summary.csv",
        accuracy_summary,
        ["learner", "method", "dataset", "round", "round_label", "n_seeds", "accuracy_mean", "accuracy_std", "accuracy_ci95"],
    )
    write_csv(
        "paired_codal_vs_baselines.csv",
        paired,
        [
            "learner",
            "dataset",
            "baseline",
            "n_paired_seeds",
            "codal_aulc_mean",
            "baseline_aulc_mean",
            "mean_delta_codal_minus_baseline",
            "p_value_paired_t",
            "p_value_wilcoxon_exact",
            "p_value_wilcoxon_holm",
            "significant_holm_05",
            "bootstrap_delta_ci95_low",
            "bootstrap_delta_ci95_high",
            "codal_wins",
            "ties",
            "codal_losses",
        ],
    )
    write_csv(
        "method_ranks_by_dataset.csv",
        rank_rows,
        ["learner", "dataset", "method", "aulc_mean", "rank"],
    )
    write_csv(
        "method_rank_summary.csv",
        rank_summary,
        ["learner", "method", "n_datasets", "average_rank", "rank_std"],
    )
    write_csv(
        "win_tie_loss.csv",
        outcomes,
        ["learner", "dataset", "round", "round_label", "baseline", "n_paired_seeds", "wins", "ties", "losses", "mean_delta"],
    )
    write_csv(
        "query_cost_summary.csv",
        query_summary,
        [
            "learner",
            "method",
            "dataset",
            "round",
            "round_label",
            "n_seeds",
            "query_seconds_mean",
            "query_seconds_std",
            "query_seconds_ci95",
            "elapsed_seconds_mean",
            "elapsed_seconds_std",
            "elapsed_seconds_ci95",
            "class_count_variance_mean",
            "class_count_variance_std",
            "class_count_variance_ci95",
        ],
    )

    make_aulc_figure(aulc_summary)
    make_codal_diagnostics_figure(rows)
    write_report(rows, aulc_summary, paired, query_summary)

    print(f"Analyzed {len(rows)} round records and {len(aulc_rows)} seed-level AULC records.")
    print(f"Wrote CSV/Markdown outputs to {ANALYSIS_ROOT}")
    print(f"Wrote figures to {FIGURE_ROOT}")


if __name__ == "__main__":
    main()
