from typing import Dict, List

import torch
from sklearn.cluster import KMeans

from src.logger import logger
from src.strategies.base import QueryContext
from src.strategies.cec import CECStrategy


class RRCECStrategy(CECStrategy):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.last_query_stats = {}

    def _labeled_class_counts(
        self,
        ctx: QueryContext,
        num_classes: int,
        device: torch.device,
    ) -> torch.Tensor:
        counts = torch.zeros(num_classes, dtype=torch.float32, device=device)
        if len(ctx.labeled_indices) == 0:
            return counts

        labels = ctx.labeled_labels.to(device=device, dtype=torch.long)
        valid = (labels >= 0) & (labels < num_classes)
        if valid.any():
            counts.scatter_add_(
                0,
                labels[valid],
                torch.ones(int(valid.sum().item()), dtype=counts.dtype, device=device),
            )
        return counts

    def _weighted_kmeans_assignments(
        self,
        features: torch.Tensor,
        weights: torch.Tensor,
        n_clusters: int,
    ):
        X = features.detach().float().cpu().numpy()
        w = weights.detach().float().cpu()
        weight_sum = float(w.sum().item())
        if weight_sum <= 0.0:
            w = torch.ones_like(w) / max(1, int(w.numel()))
        else:
            w = w / weight_sum

        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=0)
        km.fit(X, sample_weight=w.numpy())
        centers = torch.from_numpy(km.cluster_centers_).float()
        labels = torch.from_numpy(km.labels_).long()
        feats = torch.from_numpy(X).float()
        dists = torch.cdist(feats, centers)
        return labels, centers, dists

    def _rank_ascending(self, values: torch.Tensor) -> torch.Tensor:
        values_cpu = values.detach().float().cpu()
        order = sorted(range(int(values_cpu.numel())), key=lambda i: (float(values_cpu[i].item()), i))
        ranks = torch.empty(len(order), dtype=torch.long)
        for rank, idx in enumerate(order, start=1):
            ranks[idx] = rank
        return ranks

    def _select_ranked_representatives(
        self,
        labels: torch.Tensor,
        center_dists: torch.Tensor,
        utilities: torch.Tensor,
        residual_priority: torch.Tensor,
        budget: int,
    ) -> List[int]:
        selected: List[int] = []
        selected_set = set()

        for cluster_id in range(budget):
            cluster_local = (labels == cluster_id).nonzero(as_tuple=True)[0]
            if cluster_local.numel() == 0:
                continue

            dist_values = center_dists[cluster_local, cluster_id]
            utility_values = utilities.detach().cpu()[cluster_local]
            residual_values = residual_priority.detach().cpu()[cluster_local]

            dist_ranks = self._rank_ascending(dist_values)
            utility_ranks = self._rank_ascending(-utility_values)
            residual_ranks = self._rank_ascending(-residual_values)
            rank_sum = dist_ranks + utility_ranks + residual_ranks

            cluster_ids = cluster_local.cpu().tolist()
            best_pos = min(
                range(len(cluster_ids)),
                key=lambda i: (
                    int(rank_sum[i].item()),
                    int(dist_ranks[i].item()),
                    int(utility_ranks[i].item()),
                    int(residual_ranks[i].item()),
                    int(cluster_ids[i]),
                ),
            )
            best_local = int(cluster_ids[best_pos])
            if best_local not in selected_set:
                selected_set.add(best_local)
                selected.append(best_local)

        if len(selected) < budget:
            remaining = [i for i in range(int(labels.numel())) if i not in selected_set]
            remaining = sorted(remaining, key=lambda i: (-float(utilities[i].item()), i))
            selected.extend(remaining[: budget - len(selected)])

        return selected[:budget]

    def _build_query_stats(
        self,
        utilities: torch.Tensor,
        pseudo_classes: torch.Tensor,
        labeled_counts: torch.Tensor,
        labels: torch.Tensor,
        selected: List[int],
    ) -> Dict:
        if not selected:
            return {}

        num_classes = int(labeled_counts.numel())
        selected_tensor = torch.tensor(selected, dtype=torch.long)
        selected_pseudo = pseudo_classes.detach().cpu().long()[selected_tensor]
        selected_hist = torch.bincount(selected_pseudo, minlength=num_classes)
        cluster_sizes = torch.bincount(labels.detach().cpu().long(), minlength=len(selected))

        return {
            "utility_pool_avg": float(utilities.mean().item()),
            "utility_pool_max": float(utilities.max().item()),
            "selected_utility_avg": float(utilities[selected_tensor.to(utilities.device)].mean().item()),
            "selected_utility_min": float(utilities[selected_tensor.to(utilities.device)].min().item()),
            "selected_utility_max": float(utilities[selected_tensor.to(utilities.device)].max().item()),
            "labeled_counts_per_class": labeled_counts.detach().cpu().tolist(),
            "selected_pseudo_class_hist": selected_hist.tolist(),
            "unique_pseudo_classes_per_round": int((selected_hist > 0).sum().item()),
            "cluster_size_min": int(cluster_sizes.min().item()) if cluster_sizes.numel() else 0,
            "cluster_size_max": int(cluster_sizes.max().item()) if cluster_sizes.numel() else 0,
        }

    def _query(self, ctx: QueryContext) -> List[int]:
        self.last_query_stats = {}
        al_cfg = self.cfg.get("active_learning", {})
        N = int(al_cfg.get("cec_N", 10))
        k = int(al_cfg.get("cec_k", 10))
        alpha = float(al_cfg.get("cec_alpha", 1.0))

        probs = ctx.unlabeled_probs.float()
        features = ctx.unlabeled_features.float()
        budget = min(ctx.budget, len(ctx.unlabeled_indices))
        if budget <= 0:
            return []

        cal_entropy = self._calibrate_entropy(probs, N)
        if len(ctx.unlabeled_indices) <= 1:
            h_nn = torch.zeros_like(cal_entropy)
        else:
            h_nn = self._neighbor_uncertainty(features, cal_entropy, k, alpha)
        utilities = cal_entropy + h_nn

        labels, _, center_dists = self._weighted_kmeans_assignments(features, utilities, budget)

        num_classes = int(probs.shape[1])
        device = utilities.device
        pseudo_classes = probs.argmax(dim=1).to(device=device)
        labeled_counts = self._labeled_class_counts(ctx, num_classes, device)
        residual_priority = 1.0 / (
            labeled_counts[pseudo_classes].to(device=device, dtype=utilities.dtype) + 1.0
        )

        selected_local = self._select_ranked_representatives(
            labels=labels,
            center_dists=center_dists,
            utilities=utilities.detach().cpu(),
            residual_priority=residual_priority.detach().cpu(),
            budget=budget,
        )

        self.last_query_stats = self._build_query_stats(
            utilities=utilities,
            pseudo_classes=pseudo_classes,
            labeled_counts=labeled_counts,
            labels=labels,
            selected=selected_local,
        )

        selected = [ctx.unlabeled_indices[i] for i in selected_local]
        logger.info(
            f"RRCEC acquisition | unlabeled={len(ctx.unlabeled_indices)} "
            f"budget={budget} clusters_used={len(set(labels.tolist()))} selected={len(selected)}"
        )

        return selected
