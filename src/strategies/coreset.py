from typing import List

import torch
from src.strategies.base import BaseStrategy, QueryContext


class CoreSetStrategy(BaseStrategy):
    def _query(self, ctx: QueryContext) -> List[int]:
        unlabeled_feats = ctx.unlabeled_features.float()
        labeled_feats = ctx.labeled_features.float()

        budget = min(ctx.budget, len(ctx.unlabeled_indices))
        min_dists = torch.cdist(unlabeled_feats, labeled_feats).min(dim=1).values

        selected_local = []
        for _ in range(budget):
            idx = int(min_dists.argmax().item())
            selected_local.append(idx)
            new_dists = torch.cdist(
                unlabeled_feats, unlabeled_feats[idx: idx + 1]
            ).squeeze(1)
            min_dists = torch.min(min_dists, new_dists)

        return [ctx.unlabeled_indices[i] for i in selected_local]
