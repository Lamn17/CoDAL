#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import random
import sys
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from statistics import mean, stdev
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from rich.console import Console
from rich.table import Table

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import ConfigNode
from src.strategies import QueryContext, build_strategy


warnings.filterwarnings("ignore", message="CUDA initialization:.*")


BASELINES = [
    "random",
    "entropy",
    "coreset",
    "cec",
    "rrcec",
    "novamix",
    "badge",
    "alfamix",
    "gcnal",
    "cbsq",
    "codal",
]

DEFAULT_REPEAT_SEEDS = [1, 10, 100]


@dataclass
class BenchmarkResult:
    strategy: str
    params: int
    mean_seconds: float
    std_seconds: float
    repeats: int


class SyntheticDataset:
    def __init__(self, targets: torch.Tensor):
        self.targets = [int(x) for x in targets.tolist()]

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        return index, self.targets[index]


class NoCacheQueryContext(QueryContext):
    @property
    def unlabeled_features(self) -> torch.Tensor:
        return self.trainer.extract_features(self.train_dataset, self.unlabeled_indices)

    @property
    def labeled_features(self) -> torch.Tensor:
        return self.trainer.extract_features(self.train_dataset, self.labeled_indices)

    @property
    def unlabeled_logits(self) -> torch.Tensor:
        return self.trainer.extract_logits(self.train_dataset, self.unlabeled_indices)

    @property
    def unlabeled_probs(self) -> torch.Tensor:
        return F.softmax(self.unlabeled_logits, dim=-1)

    @property
    def labeled_labels(self) -> torch.Tensor:
        return self.trainer.extract_labels(self.train_dataset, self.labeled_indices)

    @property
    def unlabeled_gradient_embeddings(self) -> torch.Tensor:
        return self.trainer.extract_gradient_embeddings(self.train_dataset, self.unlabeled_indices)

    @property
    def text_features(self) -> torch.Tensor:
        text_features, _ = self.trainer.get_text_features_with_grad()
        return text_features.detach()


class _NoOpOptimizer:
    def zero_grad(self) -> None:
        return None


def count_optimizer_params(params) -> int:
    if isinstance(params, torch.Tensor):
        return int(params.numel())

    total = 0
    for item in params:
        if isinstance(item, dict):
            total += count_optimizer_params(item.get("params", []))
        elif isinstance(item, torch.Tensor):
            total += int(item.numel())
    return total


@contextmanager
def record_optimizer_params():
    original_adam = torch.optim.Adam
    counts = []

    class RecordingAdam(original_adam):
        def __init__(self, params, *args, **kwargs):
            materialized = list(params) if not isinstance(params, (list, tuple)) else params
            counts.append(count_optimizer_params(materialized))
            super().__init__(materialized, *args, **kwargs)

    torch.optim.Adam = RecordingAdam
    try:
        yield counts
    finally:
        torch.optim.Adam = original_adam


class SyntheticTrainer:
    def __init__(
        self,
        features: torch.Tensor,
        targets: torch.Tensor,
        num_classes: int,
        device: torch.device,
    ):
        self.features = features.float()
        self.targets = targets.long()
        self.num_classes = num_classes
        self.device = device
        self.logit_scale = torch.tensor(10.0, device=device)
        self.base_text_features = F.normalize(
            torch.randn(num_classes, features.shape[1], device=device),
            dim=-1,
        )
        self.prompt_delta = torch.nn.Parameter(
            0.01 * torch.randn(num_classes, features.shape[1], device=device)
        )
        self.optimizer = _NoOpOptimizer()

    def _index_tensor(self, indices: Iterable[int]) -> torch.Tensor:
        return torch.as_tensor(list(indices), dtype=torch.long)

    def extract_features(self, train_dataset, indices: Iterable[int]) -> torch.Tensor:
        idx = self._index_tensor(indices)
        return self.features[idx].to(self.device)

    def extract_labels(self, train_dataset, indices: Iterable[int]) -> torch.Tensor:
        idx = self._index_tensor(indices)
        return self.targets[idx].cpu()

    def get_prompt_parameters(self) -> list[torch.nn.Parameter]:
        return [self.prompt_delta]

    def get_text_features_with_grad(self):
        text_features = F.normalize(self.base_text_features + self.prompt_delta, dim=-1)
        return text_features, self.logit_scale

    def forward_from_features(self, features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            text_features, logit_scale = self.get_text_features_with_grad()
            image_features = F.normalize(features.to(self.device).float(), dim=-1)
            return logit_scale * image_features @ text_features.detach().t()

    def forward_from_features_with_grad(
        self,
        features: torch.Tensor,
        detach_features: bool = True,
    ) -> torch.Tensor:
        text_features, logit_scale = self.get_text_features_with_grad()
        image_features = features.to(self.device).float()
        if detach_features:
            image_features = image_features.detach()
        image_features = F.normalize(image_features, dim=-1)
        return logit_scale * image_features @ text_features.t()

    def extract_logits(self, train_dataset, indices: Iterable[int]) -> torch.Tensor:
        features = self.extract_features(train_dataset, indices)
        return self.forward_from_features(features).detach().cpu()

    def extract_gradient_embeddings(self, train_dataset, indices: Iterable[int]) -> torch.Tensor:
        features = self.extract_features(train_dataset, indices)
        logits = self.forward_from_features(features)
        probs = F.softmax(logits, dim=-1)
        pseudo = probs.argmax(dim=-1)
        probs = probs.clone()
        probs[torch.arange(probs.shape[0], device=probs.device), pseudo] -= 1.0
        grad_embeddings = probs.unsqueeze(2) * features.unsqueeze(1)
        return grad_embeddings.flatten(1).detach().cpu()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark computational cost for active-learning query strategies only."
    )
    parser.add_argument("--pool-size", type=int, default=100, help="Number of unlabeled images.")
    parser.add_argument("--labeled-size", type=int, default=20, help="Number of labeled images.")
    parser.add_argument("--budget", type=int, default=10, help="Query budget per call.")
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--classes", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3, help="Timed query repeats.")
    parser.add_argument("--warmup", type=int, default=0, help="Untimed warmup repeats.")
    parser.add_argument(
        "--repeat-seeds",
        nargs="+",
        type=int,
        default=DEFAULT_REPEAT_SEEDS,
        help="Deterministic seeds used for timed repeats.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--strategies", nargs="+", default=BASELINES, choices=BASELINES)
    parser.add_argument(
        "--gcnal-train-epochs",
        type=int,
        default=20,
        help="GCN-AL epochs used inside query for this benchmark.",
    )
    parser.add_argument(
        "--alfamix-n-iters",
        type=int,
        default=10,
        help="ALFAMix learnable-alpha iterations used inside query.",
    )
    parser.add_argument(
        "--alfamix-closed-form",
        action="store_true",
        help="Use ALFAMix closed-form mode instead of the learnable-alpha step.",
    )
    return parser.parse_args()


def set_seed(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def set_deterministic() -> None:
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def repeat_seeds(args: argparse.Namespace) -> list[int]:
    if args.repeats != len(args.repeat_seeds):
        raise ValueError(
            f"--repeats ({args.repeats}) must match --repeat-seeds "
            f"({len(args.repeat_seeds)} seeds: {args.repeat_seeds})"
        )
    return list(args.repeat_seeds)


def make_context(args: argparse.Namespace, strategy: str, device: torch.device) -> QueryContext:
    total = args.labeled_size + args.pool_size
    features = F.normalize(torch.randn(total, args.feature_dim), dim=-1)
    targets = torch.arange(total) % args.classes
    targets = targets[torch.randperm(total)]
    dataset = SyntheticDataset(targets)
    trainer = SyntheticTrainer(features, targets, args.classes, device)

    al_cfg = {
        "strategy": strategy,
        "allow_random_init": False,
        "alfamix_use_iterative": not args.alfamix_closed_form,
        "alfamix_n_iters": args.alfamix_n_iters,
        "alfamix_iter_batch_size": args.pool_size,
        "alfamix_alpha_cap": 1.0,
        "gcnal_train_epochs": args.gcnal_train_epochs,
        "gcnal_subset_size": args.pool_size,
        "novamix_openclip_models": [],
        "novamix_temperature": 0.01,
        "novamix_alpha_grid": [0.1, 0.2, 0.3, 0.4, 0.5],
        "novamix_disagreement_weight": 1.0,
        "novamix_mix_weight": 1.0,
        "novamix_batch_size": 256,
        "cec_k": min(10, max(1, args.pool_size - 1)),
        "cec_N": min(10, args.pool_size),
        "codal_beta": 1.0,
    }
    cfg = ConfigNode({"active_learning": al_cfg})

    labeled_indices = list(range(args.labeled_size))
    unlabeled_indices = list(range(args.labeled_size, total))
    return NoCacheQueryContext(
        trainer=trainer,
        train_dataset=dataset,
        labeled_indices=labeled_indices,
        unlabeled_indices=unlabeled_indices,
        budget=args.budget,
        device=device,
        cfg=cfg,
    )


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_strategy(
    args: argparse.Namespace,
    strategy_name: str,
    device: torch.device,
) -> BenchmarkResult:
    times = []
    seeds = repeat_seeds(args)
    params_seen = []

    for repeat_idx in range(args.warmup + args.repeats):
        seed = seeds[repeat_idx - args.warmup] if repeat_idx >= args.warmup else seeds[0]
        set_seed(seed, device)
        strategy = build_strategy(strategy_name, ConfigNode({"active_learning": {"strategy": strategy_name}}))
        ctx = make_context(args, strategy_name, device)

        synchronize(device)
        start = time.perf_counter()
        with record_optimizer_params() as optimizer_param_counts:
            strategy.query(ctx)
        synchronize(device)
        elapsed = time.perf_counter() - start

        if repeat_idx >= args.warmup:
            times.append(elapsed)
            params_seen.append(max(optimizer_param_counts, default=0))

    return BenchmarkResult(
        strategy=strategy_name,
        params=max(params_seen, default=0),
        mean_seconds=mean(times),
        std_seconds=stdev(times) if len(times) > 1 else 0.0,
        repeats=len(times),
    )


def build_table(results: list[BenchmarkResult], args: argparse.Namespace) -> Table:
    title = (
        "AL Strategy Computational Cost "
        f"(pool={args.pool_size}, budget={args.budget}, "
        f"seeds={','.join(map(str, args.repeat_seeds))})"
    )
    table = Table(title=title, show_lines=False)
    table.add_column("Baseline", style="cyan", no_wrap=True)
    table.add_column("Params", justify="right")
    table.add_column("Query Time (ms)", justify="right")
    table.add_column("FPS", justify="right")

    for row in results:
        fps = args.pool_size / row.mean_seconds if row.mean_seconds > 0 else float("inf")
        table.add_row(
            row.strategy,
            f"{row.params:,}",
            f"{row.mean_seconds * 1000.0:.2f} ± {row.std_seconds * 1000.0:.2f}",
            f"{fps:,.2f}",
        )
    return table


def main() -> None:
    args = parse_args()
    set_deterministic()
    if args.pool_size < args.budget:
        raise ValueError("--pool-size must be >= --budget")
    if args.classes < 2:
        raise ValueError("--classes must be >= 2")

    device = torch.device(args.device)
    console = Console()
    console.print("[bold]Baselines:[/bold] " + ", ".join(args.strategies))

    results = [
        benchmark_strategy(args, strategy_name, device)
        for strategy_name in args.strategies
    ]
    console.print(build_table(results, args))


if __name__ == "__main__":
    main()
