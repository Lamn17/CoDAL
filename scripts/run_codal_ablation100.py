"""Run the targeted 2x2 CoDAL ablation on a GPU archive.

The experiment intentionally covers only CoOp, three representative datasets,
and three paired seeds. It does not rerun the existing baseline benchmark.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


VARIANTS = {
    "entropy_vanilla": ("entropy", "vanilla"),
    "entropy_conditional": ("entropy", "conditional"),
    "utility_vanilla": ("utility", "vanilla"),
    "utility_conditional": ("utility", "conditional"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--data_root", type=Path, default=Path("/media/huy/data1tb/novamix-datasets"))
    parser.add_argument("--datasets", nargs="+", default=["DTD", "Caltech-101", "Flowers102"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 10, 100])
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--num_rounds", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/ablation_100"))
    parser.add_argument("--checkpoint_dir", type=Path, default=Path("checkpoints/ablation_100"))
    parser.add_argument("--log_dir", type=Path, default=Path("outputs/ablation_100_logs"))
    parser.add_argument("--continue_on_error", action="store_true")
    return parser.parse_args()


def expected_summary(args: argparse.Namespace, variant: str, dataset: str, seed: int) -> Path:
    score, coverage = VARIANTS[variant]
    fingerprint = f"{variant}"
    return args.output_dir / fingerprint / dataset / f"seed_{seed}" / "summary.json"


def command(args: argparse.Namespace, variant: str, dataset: str, seed: int) -> list[str]:
    score, coverage = VARIANTS[variant]
    return [
        sys.executable,
        "scripts/run_experiment.py",
        "--config", "configs/codal/coop.yaml",
        "--data.dataset_name", dataset,
        "--data.root", str(args.data_root / dataset),
        "--data.seed", str(seed),
        "--data.num_workers", str(args.num_workers),
        "--training.epochs", str(args.epochs),
        "--active_learning.num_rounds", str(args.num_rounds),
        "--active_learning.codal_score", score,
        "--active_learning.codal_coverage", coverage,
        "--logging.output_dir", str(args.output_dir),
        "--logging.interval", "20",
        "--checkpoint.cache_dir", str(args.checkpoint_dir),
    ]


def main() -> None:
    args = parse_args()
    args.repo = args.repo.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (variant, dataset, seed)
        for variant in args.variants
        for dataset in args.datasets
        for seed in args.seeds
    ]
    failures: list[tuple[str, str, int, int]] = []
    for index, (variant, dataset, seed) in enumerate(jobs, start=1):
        log_path = args.log_dir / f"{variant}__{dataset}__seed_{seed}.log"
        print(f"[{index}/{len(jobs)}] {variant} | {dataset} | seed={seed}", flush=True)
        with log_path.open("a", encoding="utf-8") as log:
            result = subprocess.run(
                command(args, variant, dataset, seed),
                cwd=args.repo,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            failures.append((variant, dataset, seed, result.returncode))
            print(f"  FAILED with exit code {result.returncode}", flush=True)
            if not args.continue_on_error:
                raise SystemExit(result.returncode)
        else:
            print("  done", flush=True)
    if failures:
        print("Failures:", file=sys.stderr)
        for variant, dataset, seed, code in failures:
            print(f"  {variant} {dataset} seed={seed}: {code}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
