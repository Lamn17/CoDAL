import random
from typing import List

from src.strategies.base import BaseStrategy, QueryContext


class RandomStrategy(BaseStrategy):
    def _query(self, ctx: QueryContext) -> List[int]:
        return random.sample(ctx.unlabeled_indices, min(ctx.budget, len(ctx.unlabeled_indices)))
