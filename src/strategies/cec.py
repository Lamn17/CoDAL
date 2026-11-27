from typing import List

import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

from src.strategies.base import BaseStrategy, QueryContext


class CECStrategy(BaseStrategy):
    def _calibrate_entropy(self, probs: torch.Tensor, N: int) -> torch.Tensor:
        K = probs.shape[1]
        Q = torch.zeros(K, dtype=probs.dtype)
        for i in range(K):
            col = probs[:, i]
            topk_vals = col.topk(min(N, len(col))).values
            Q[i] = topk_vals.mean()
        Q = Q.clamp(min=1e-8)
        cal = probs / Q.unsqueeze(0)
        cal = cal / cal.sum(dim=1, keepdim=True).clamp(min=1e-8)
        entropy = -(cal * cal.clamp(min=1e-8).log()).sum(dim=-1)
        return entropy

    def _neighbor_uncertainty(
        self,
        features: torch.Tensor,
        cal_entropy: torch.Tensor,
        k: int,
        alpha: float,
    ) -> torch.Tensor:
        cal_entropy = cal_entropy.to(features.device)
        z = F.normalize(features.float(), dim=-1)
        sq_dists = torch.cdist(z, z, p=2).pow(2)
        k_actual = min(k, z.shape[0] - 1)
        topk_dists, topk_idx = sq_dists.topk(k_actual + 1, dim=1, largest=False)
        topk_dists = topk_dists[:, 1:]
        topk_idx = topk_idx[:, 1:]
        weights = torch.exp(-alpha * topk_dists)
        neighbor_entropy = cal_entropy[topk_idx]
        h_nn = (weights * neighbor_entropy).sum(dim=1) / k_actual
        return h_nn

    def _weighted_kmeans(
        self,
        features: torch.Tensor,
        weights: torch.Tensor,
        n_clusters: int,
    ) -> List[int]:
        X = features.detach().float().cpu().numpy()
        w = weights.detach().float().cpu().numpy()
        w = w / w.sum()
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=0)
        km.fit(X, sample_weight=w)
        centers = torch.from_numpy(km.cluster_centers_).float()
        feats = torch.from_numpy(X).float()
        dists = torch.cdist(feats, centers)
        selected = []
        for c in range(n_clusters):
            mask = torch.zeros(len(feats), dtype=torch.bool)
            labels = torch.from_numpy(km.labels_)
            mask[labels == c] = True
            cluster_dists = dists[:, c].clone()
            cluster_dists[~mask] = float("inf")
            selected.append(int(cluster_dists.argmin().item()))
        return selected

    def _query(self, ctx: QueryContext) -> List[int]:
        al_cfg = self.cfg.get("active_learning", {})
        N = int(al_cfg.get("cec_N", 10))
        k = int(al_cfg.get("cec_k", 10))
        alpha = float(al_cfg.get("cec_alpha", 1.0))

        probs = ctx.unlabeled_probs.float()
        features = ctx.unlabeled_features.float()

        cal_entropy = self._calibrate_entropy(probs, N).to(features.device)
        h_nn = self._neighbor_uncertainty(features, cal_entropy, k, alpha)
        uncertainty = cal_entropy + h_nn

        budget = min(ctx.budget, len(ctx.unlabeled_indices))
        local_indices = self._weighted_kmeans(features, uncertainty, budget)

        seen = set()
        unique_local = []
        for idx in local_indices:
            if idx not in seen:
                seen.add(idx)
                unique_local.append(idx)

        if len(unique_local) < budget:
            remaining = [i for i in range(len(ctx.unlabeled_indices)) if i not in seen]
            sorted_remaining = sorted(remaining, key=lambda i: -uncertainty[i].item())
            unique_local.extend(sorted_remaining[: budget - len(unique_local)])

        return [ctx.unlabeled_indices[i] for i in unique_local[:budget]]
