from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from src.strategies.base import BaseStrategy, QueryContext
from src.strategies.cb import _build_cb_features


class CBSQStrategy(BaseStrategy):
    def _query(self, ctx: QueryContext) -> List[int]:
        n_labeled = len(ctx.labeled_indices)
        budget = min(ctx.budget, len(ctx.unlabeled_indices))

        cluster_multiplier = int(
            ctx.cfg.get("active_learning", {}).get("cbsq_cluster_multiplier", 4)
        )

        txt_feats = ctx.text_features
        ul_probs = ctx.unlabeled_probs
        ul_img = ctx.unlabeled_features
        l_img = ctx.labeled_features
        l_logits = ctx.trainer.extract_logits(ctx.train_dataset, ctx.labeled_indices)
        l_probs = F.softmax(l_logits, dim=-1)

        n_class = ul_probs.shape[1]

        ul_feats = _build_cb_features(ul_img, ul_probs, txt_feats)
        l_feats = _build_cb_features(l_img, l_probs, txt_feats)

        l_labels = ctx.labeled_labels.numpy()
        ul_scores = ul_probs.max(dim=-1).values.cpu().numpy()
        l_scores = l_probs.max(dim=-1).values.cpu().numpy()

        thresholds = {}
        for c in range(n_class):
            idxs = np.where(l_labels == c)[0]
            thresholds[c] = np.mean(l_scores[idxs]) if len(idxs) > 0 else 99.0

        label_len = n_labeled
        concat = np.concatenate([l_feats, ul_feats], axis=0)
        n_clusters = n_class * cluster_multiplier + label_len

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans.fit(concat)
        clusters = kmeans.labels_
        centroids = kmeans.cluster_centers_
        uniques = np.unique(clusters)

        ratio_per_clusters = {}
        size_per_clusters = {}
        num_per_clusters = {c: 0 for c in uniques}

        for c in uniques:
            c_indices = np.where(clusters == c)[0]
            size_per_clusters[c] = len(c_indices)
            for idx in c_indices:
                if idx < label_len:
                    num_per_clusters[c] += 1
            ratio_per_clusters[c] = num_per_clusters[c] / size_per_clusters[c]

        budget_per_clusters = {c: 0 for c in uniques}
        for _ in range(budget):
            min_value = min(ratio_per_clusters.values())
            min_keys = [k for k, v in ratio_per_clusters.items() if v == min_value]
            max_key = max(min_keys, key=size_per_clusters.get)
            budget_per_clusters[max_key] += 1
            num_per_clusters[max_key] += 1
            ratio_per_clusters[max_key] = num_per_clusters[max_key] / size_per_clusters[max_key]

        ul_pseudo = ul_probs.argmax(dim=-1).cpu().numpy()

        selects = []
        final_local = []

        for c in uniques:
            if budget_per_clusters[c] == 0:
                continue
            c_indices = np.where(clusters == c)[0]
            c_points = concat[c_indices]
            centroid = centroids[c].reshape(1, -1)
            dists = cdist(c_points, centroid, "cosine")
            sorts = np.argsort(dists.squeeze())
            for idx in c_indices[sorts]:
                if idx < label_len or idx in selects:
                    continue
                local_ul_idx = int(idx - label_len)
                pseudo_cls = int(ul_pseudo[local_ul_idx])
                conf = float(ul_scores[local_ul_idx])
                if conf >= thresholds[pseudo_cls]:
                    final_local.append(local_ul_idx)
                    selects.append(idx)
                    break
                else:
                    final_local.append(local_ul_idx)
                    selects.append(idx)
                    break

        return [ctx.unlabeled_indices[i] for i in final_local]
