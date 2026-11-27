from typing import List

import torch
from src.strategies.base import BaseStrategy, QueryContext


class EntropyStrategy(BaseStrategy):
    def _query(self, ctx: QueryContext) -> List[int]:
        probs = ctx.unlabeled_probs
        entropy = -(probs * probs.clamp(min=1e-8).log()).sum(dim=-1)
        budget = min(ctx.budget, len(ctx.unlabeled_indices))
        topk_local = entropy.topk(budget).indices.tolist()
        return [ctx.unlabeled_indices[i] for i in topk_local]
