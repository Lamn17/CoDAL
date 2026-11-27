from typing import List

import torch

from src.strategies.base import BaseStrategy, QueryContext


def _as_device(device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


def _chunk_size(ctx: QueryContext) -> int:
    al_cfg = ctx.cfg.get("active_learning", {})
    return int(al_cfg.get("badge_chunk_size", 4096))


def _init_centers(X: torch.Tensor, K: int, device: torch.device, chunk_size: int) -> List[int]:
    n = X.shape[0]
    if n == 0 or K <= 0:
        return []

    chunk_size = max(1, chunk_size)

    norms = torch.empty(n, dtype=torch.float32, device=device)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = X[start:end].to(device=device, dtype=torch.float32, non_blocking=True)
        norms[start:end] = chunk.norm(dim=1)

    first = int(norms.argmax().item())
    centers = [first]

    sq_dists = torch.full((n,), float("inf"), dtype=torch.float32, device=device)

    for _ in range(K - 1):
        last_center = X[centers[-1]].to(device=device, dtype=torch.float32, non_blocking=True).unsqueeze(0)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            chunk = X[start:end].to(device=device, dtype=torch.float32, non_blocking=True)
            new_dists = torch.cdist(chunk, last_center).squeeze(1).pow(2)
            sq_dists[start:end] = torch.minimum(sq_dists[start:end], new_dists)

        total = sq_dists.sum()
        if total <= 0:
            break

        probs = sq_dists / total
        next_idx = int(torch.multinomial(probs, 1).item())
        centers.append(next_idx)

    return centers


class BadgeStrategy(BaseStrategy):
    def _query(self, ctx: QueryContext) -> List[int]:
        budget = min(ctx.budget, len(ctx.unlabeled_indices))
        grad_embs = ctx.unlabeled_gradient_embeddings.float()
        chosen_local = _init_centers(
            grad_embs,
            budget,
            device=_as_device(ctx.device),
            chunk_size=_chunk_size(ctx),
        )
        return [ctx.unlabeled_indices[i] for i in chosen_local]
