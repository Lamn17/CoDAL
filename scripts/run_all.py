import os
import sys
import json
import argparse
import subprocess
import csv
from typing import List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    derive_config_name,
    derive_effective_config_name,
    load_config_file,
    merge_configs,
    parse_override_arguments,
)
from src.logger import logger, setup_logging


DATASETS = {
    "Caltech-101": "datasets/Caltech-101",
    "DTD": "datasets/DTD",
    "EuroSAT": "datasets/EuroSAT",
    "FGVC-Aircraft": "datasets/FGVC-Aircraft",
    "Flowers102": "datasets/Flowers102",
    "OxfordPets": "datasets/OxfordPets",
    "StanfordCars": "datasets/StanfordCars",
    "UCF101": "datasets/UCF101",
}

CODAL_STUDY_DATASETS = [
    "EuroSAT",
    "OxfordPets",
    "DTD",
    "UCF101",
    "Flowers102",
    "StanfordCars",
]

SEEDS = [1, 2, 3, 4, 5]

REPORT_ROUNDS = {1: "1%", 2: "2%", 5: "5%"}


def resolve_config_path(config_name: str, configs_dir: str) -> str:
    if config_name.endswith(".yaml"):
        return config_name if os.path.isabs(config_name) or os.path.exists(config_name) else os.path.join(configs_dir, config_name)

    if "_" in config_name and "/" not in config_name:
        method, strategy = config_name.split("_", 1)
        nested_path = os.path.join(configs_dir, strategy, f"{method}.yaml")
        if os.path.exists(nested_path):
            return nested_path

    return os.path.join(configs_dir, f"{config_name}.yaml")


def get_config_name(config_name: str, configs_dir: str, extra_args: List[str] = None) -> str:
    config_path = resolve_config_path(config_name, configs_dir)
    config = load_config_file(config_path)
    if extra_args:
        config = merge_configs(config, parse_override_arguments(extra_args))
    config["_config_name"] = derive_config_name(config_path)
    return derive_effective_config_name(config)


def parse_args():
    parser = argparse.ArgumentParser(description="Run all AL experiments (calls run_experiment.py)")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["codal/coop", "random/coop", "entropy/coop", "coreset/coop"],
    )
    parser.add_argument("--datasets", nargs="+", default=CODAL_STUDY_DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--configs_dir", default="configs")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def run_single(config_name: str, dataset_name: str, dataset_root: str, seed: int,
               configs_dir: str, dry_run: bool, extra_args: List[str]) -> int:
    config_path = resolve_config_path(config_name, configs_dir)
    display_name = get_config_name(config_name, configs_dir)
    cmd = [
        sys.executable,
        os.path.join("scripts", "run_experiment.py"),
        "--config", config_path,
        "--data.dataset_name", dataset_name,
        "--data.root", dataset_root,
        "--data.seed", str(seed),
    ] + extra_args

    logger.info(f"→ {display_name} | {dataset_name} | seed={seed}")
    if dry_run:
        logger.info(f"  [dry_run] {' '.join(cmd)}")
        return 0

    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return result.returncode


def collect_results(configs: List[str], datasets: List[str], seeds: List[int],
                    configs_dir: str, output_dir: str, extra_args: List[str]) -> List[Dict[str, Any]]:
    rows = []
    for config_name in configs:
        output_name = get_config_name(config_name, configs_dir, extra_args)
        for dataset_name in datasets:
            accs_per_round: Dict[int, List[float]] = {}
            for seed in seeds:
                summary_path = os.path.join(
                    output_dir, output_name, dataset_name, f"seed_{seed}", "summary.json"
                )
                if not os.path.exists(summary_path):
                    continue
                with open(summary_path) as f:
                    summary = json.load(f)
                for rdata in summary.get("rounds", []):
                    r_idx = rdata["round"]
                    acc = rdata.get("best_test_accuracy", 0.0)
                    accs_per_round.setdefault(r_idx, []).append(acc)

            for r_idx, label in REPORT_ROUNDS.items():
                accs = accs_per_round.get(r_idx, [])
                if not accs:
                    continue
                import statistics
                mean_acc = statistics.mean(accs)
                std_acc = statistics.stdev(accs) if len(accs) > 1 else 0.0
                rows.append({
                    "config": output_name,
                    "dataset": dataset_name,
                    "budget": label,
                    "mean_acc": round(mean_acc, 2),
                    "std_acc": round(std_acc, 2),
                    "n_seeds": len(accs),
                })
    return rows


def export_csv(rows: List[Dict[str, Any]], output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "table1_results.csv")
    if not rows:
        logger.warning("No results to export.")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.success(f"Results saved to {path}")


def main():
    args = parse_args()
    setup_logging(debug=args.debug)

    datasets_filtered = {k: v for k, v in DATASETS.items() if k in args.datasets}
    total = len(args.configs) * len(datasets_filtered) * len(args.seeds)
    done = 0
    failed = 0
    run_extra_args = ["--debug"] if args.debug else []

    logger.info(f"Running {total} experiments: {len(args.configs)} configs × {len(datasets_filtered)} datasets × {len(args.seeds)} seeds")

    for config_name in args.configs:
        for dataset_name, dataset_root in datasets_filtered.items():
            for seed in args.seeds:
                rc = run_single(
                    config_name=config_name,
                    dataset_name=dataset_name,
                    dataset_root=dataset_root,
                    seed=seed,
                    configs_dir=args.configs_dir,
                    dry_run=args.dry_run,
                    extra_args=run_extra_args,
                )
                done += 1
                if rc != 0:
                    failed += 1
                    logger.warning(f"FAILED: {config_name} {dataset_name} seed={seed}")
                logger.info(f"Progress: {done}/{total} ({failed} failed)")

    logger.section("Aggregating results", "eval")
    rows = collect_results(
        args.configs,
        list(datasets_filtered.keys()),
        args.seeds,
        args.configs_dir,
        args.output_dir,
        [],
    )
    export_csv(rows, args.output_dir)

    if rows:
        logger.comparison_table(
            rows=[{
                "Config": r["config"],
                "Dataset": r["dataset"],
                "Budget": r["budget"],
                "Acc (mean±std)": f"{r['mean_acc']:.2f}±{r['std_acc']:.2f}",
            } for r in rows],
            columns=["Config", "Dataset", "Budget", "Acc (mean±std)"],
            title="Table 1 Results",
        )


if __name__ == "__main__":
    main()
