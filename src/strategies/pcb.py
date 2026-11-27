"""Pseudo-Class Balance (PCB) acquisition for active prompt learning.

PCB is a two-stage wrapper around a conventional active-learning strategy.
The base strategy first produces an informative candidate pool.  The current
prompt learner pseudo-labels that pool, after which PCB samples toward the
least represented true class in the labeled set.

Paper: "Active Prompt Learning in Vision Language Models" (CVPR 2024).
"""

import math
import random
from typing import Dict, List, Type

import torch

from src.strategies.base import BaseStrategy, QueryContext
from src.strategies.badge import BadgeStrategy
from src.strategies.coreset import CoreSetStrategy
from src.strategies.entropy import EntropyStrategy


_PCB_BASE_STRATEGIES: Dict[str, Type[BaseStrategy]] = {
    "entropy": EntropyStrategy,
    "coreset": CoreSetStrategy,
    "badge": BadgeStrategy,
}


class PCBStrategy(BaseStrategy):
    """Apply pseudo-class balancing to an informative candidate subset."""

    def __init__(self, cfg):
        super().__init__(cfg)
        al_cfg = self.cfg.get("active_learning", {})
        base_name = str(al_cfg.get("pcb_base_strategy", "badge")).lower()
        if base_name not in _PCB_BASE_STRATEGIES:
            available = list(_PCB_BASE_STRATEGIES)
            raise ValueError(
                f"Unknown PCB base strategy '{base_name}'. Available: {available}"
            )
        self.base_name = base_name
        self.base_strategy = _PCB_BASE_STRATEGIES[base_name](self.cfg)
        self.last_query_stats = {}

    def _candidate_count(
        self,
        pool_size: int,
        initial_pool_size: int,
        budget: int,
    ) -> int:
        al_cfg = self.cfg.get("active_learning", {})
        gamma = float(al_cfg.get("pcb_gamma", 0.1))
        if not 0.0 < gamma <= 1.0:
            raise ValueError("active_learning.pcb_gamma must be in (0, 1].")
        # The released implementation computes this once from the original
        # training pool, so the target candidate count stays fixed by round.
        # Clamp it to the remaining pool and keep at least the query budget.
        return min(
            pool_size,
            max(budget, int(math.floor(gamma * initial_pool_size))),
        )

    def _query(self, ctx: QueryContext) -> List[int]:
        budget = min(ctx.budget, len(ctx.unlabeled_indices))
        if budget <= 0:
            return []

        pool_size = len(ctx.unlabeled_indices)
        initial_pool_size = pool_size + len(ctx.labeled_indices)
        candidate_count = self._candidate_count(
            pool_size,
            initial_pool_size,
            budget,
        )
        candidate_ctx = QueryContext(
            trainer=ctx.trainer,
            train_dataset=ctx.train_dataset,
            labeled_indices=list(ctx.labeled_indices),
            unlabeled_indices=list(ctx.unlabeled_indices),
            budget=candidate_count,
            device=ctx.device,
            cfg=ctx.cfg,
        )
        if hasattr(ctx, "round_idx"):
            candidate_ctx.round_idx = ctx.round_idx

        candidates = list(dict.fromkeys(self.base_strategy.query(candidate_ctx)))
        candidate_set = set(candidates)
        if len(candidates) < candidate_count:
            remaining = [
                index for index in ctx.unlabeled_indices if index not in candidate_set
            ]
            fill_count = min(candidate_count - len(candidates), len(remaining))
            candidates.extend(random.sample(remaining, fill_count))

        logits = ctx.trainer.extract_logits(ctx.train_dataset, candidates)
        pseudo_labels = logits.argmax(dim=-1).detach().cpu().long()

        labeled_labels = ctx.labeled_labels.detach().cpu().long()
        num_classes = int(logits.shape[1])
        estimated_counts = torch.bincount(
            labeled_labels,
            minlength=num_classes,
        ).long()

        available = set(range(len(candidates)))
        selected_local: List[int] = []
        fallback_count = 0

        while len(selected_local) < budget and available:
            target_class = int(estimated_counts.argmin().item())
            matching = [
                local_index
                for local_index in available
                if int(pseudo_labels[local_index].item()) == target_class
            ]
            if matching:
                chosen = random.choice(matching)
                estimated_counts[target_class] += 1
            else:
                # Match the released implementation: when the candidate pool
                # has no sample for the least represented class, fall back to a
                # random remaining candidate without changing that class count.
                chosen = random.choice(tuple(available))
                fallback_count += 1

            available.remove(chosen)
            selected_local.append(chosen)

        selected = [candidates[local_index] for local_index in selected_local]
        self.last_query_stats = {
            "base_strategy": self.base_name,
            "gamma": float(
                self.cfg.get("active_learning", {}).get("pcb_gamma", 0.1)
            ),
            "candidate_count": len(candidates),
            "fallback_count": fallback_count,
            "pseudo_class_counts": torch.bincount(
                pseudo_labels,
                minlength=num_classes,
            ).tolist(),
            "estimated_class_counts_after_query": estimated_counts.tolist(),
        }
        return selected
