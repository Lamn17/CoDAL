"""CoDAL: cross-modal active learning with conditional coverage.

The acquisition rule has three parts:

* keep CEC's class-wise top-N prior correction for the adapted text branch;
* build an independent image-space branch from fixed zero-shot probabilities,
  then retain cross-modal disagreement after discounting shared ambiguity; and
* greedily maximize conditional facility-location gain over the whole pool,
  using labeled images as the coverage baseline.

The method has no beta/rho trade-off and does not use K-means or medoids.
Kappa is fixed to one pseudo-count rather than exposed as a tuning parameter.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from src.logger import logger
from src.strategies.base import BaseStrategy, QueryContext


_EPS = 1e-12
_FIXED_KAPPA = 1.0


def _as_probability_matrix(values: torch.Tensor, name: str = "probs") -> torch.Tensor:
    values = torch.as_tensor(values).detach().float().cpu()
    if values.ndim != 2:
        raise ValueError(f"{name} must have shape [num_samples, num_classes]")
    if values.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one class")
    values = values.clamp_min(0.0)
    return values / values.sum(dim=1, keepdim=True).clamp_min(_EPS)


def entropy(probs: torch.Tensor) -> torch.Tensor:
    """Return Shannon entropy in nats for each categorical distribution."""
    probs = _as_probability_matrix(probs)
    return -(probs * probs.clamp_min(_EPS).log()).sum(dim=-1)


def calibrate_topk_class_prior(
    probs: torch.Tensor,
    topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply CEC's class-wise top-N prior correction.

    The class-wise confidence estimates ``Q`` are intentionally not normalized
    across classes, matching CEC. The corrected posterior is normalized per
    sample after division by ``Q``.
    """
    probs = _as_probability_matrix(probs)
    if probs.shape[0] == 0:
        prior = torch.full((probs.shape[1],), 1.0 / probs.shape[1])
        return prior, probs.clone()

    topk = max(1, min(int(topk), probs.shape[0]))
    prior = probs.topk(topk, dim=0).values.mean(dim=0).clamp_min(_EPS)
    calibrated = probs / prior.unsqueeze(0)
    calibrated = calibrated / calibrated.sum(dim=1, keepdim=True).clamp_min(_EPS)
    return prior, calibrated


def jensen_shannon_divergence(
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Return per-sample Jensen--Shannon divergence in nats."""
    left = _as_probability_matrix(left, "left")
    right = _as_probability_matrix(right, "right")
    if left.shape != right.shape:
        raise ValueError("left and right must have the same shape")
    mixture = 0.5 * (left + right)
    result = entropy(mixture) - 0.5 * entropy(left) - 0.5 * entropy(right)
    return result.clamp(min=0.0, max=math.log(2.0))


def center_normalize_features(
    features: torch.Tensor,
    mean: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize image features, subtract the pool mean, and normalize again."""
    features = torch.as_tensor(features).detach().float().cpu()
    if features.ndim != 2:
        raise ValueError("features must have shape [num_samples, feature_dim]")
    if features.shape[0] == 0:
        empty_mean = torch.zeros(features.shape[1], dtype=features.dtype)
        if mean is not None:
            empty_mean = torch.as_tensor(mean).detach().float().cpu()
        return features.clone(), empty_mean

    normalized = F.normalize(features, dim=-1)
    if mean is None:
        mean = normalized.mean(dim=0)
    else:
        mean = torch.as_tensor(mean).detach().float().cpu()
        if mean.ndim != 1 or mean.shape[0] != features.shape[1]:
            raise ValueError("mean must have shape [feature_dim]")
    return F.normalize(normalized - mean.unsqueeze(0), dim=-1), mean


def build_zero_shot_image_prototypes(
    unlabeled_features: torch.Tensor,
    zero_shot_probs: torch.Tensor,
    labeled_features: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Build image prototypes using a fixed zero-shot soft assignment.

    The fixed zero-shot posterior makes the image branch independent of the
    currently adapted text posterior. Labeled class means are shrunk toward
    the soft image prototype with one fixed pseudo-count.
    """
    pool_features = torch.as_tensor(unlabeled_features).detach().float().cpu()
    pool_probs = _as_probability_matrix(zero_shot_probs, "zero_shot_probs")
    labeled_features = torch.as_tensor(labeled_features).detach().float().cpu()
    labels = torch.as_tensor(labels).detach().long().cpu().flatten()
    num_classes = int(num_classes)

    if pool_features.ndim != 2 or pool_features.shape[0] != pool_probs.shape[0]:
        raise ValueError("unlabeled_features and zero_shot_probs must have matching rows")
    if pool_probs.shape[1] != num_classes:
        raise ValueError("zero_shot_probs has the wrong number of classes")
    if labeled_features.numel() == 0:
        labeled_features = torch.empty((0, pool_features.shape[1]), dtype=pool_features.dtype)
    if labeled_features.ndim != 2 or labeled_features.shape[1] != pool_features.shape[1]:
        raise ValueError("labeled_features must share the pool feature dimension")
    if labels.numel() != labeled_features.shape[0]:
        raise ValueError("labels must contain one entry per labeled feature")

    soft_mass = pool_probs.sum(dim=0).clamp_min(_EPS)
    soft_prototypes = (pool_probs.t() @ pool_features) / soft_mass.unsqueeze(1)

    labeled_sums = torch.zeros((num_classes, pool_features.shape[1]), dtype=pool_features.dtype)
    counts = torch.zeros(num_classes, dtype=pool_features.dtype)
    if labels.numel():
        valid = (labels >= 0) & (labels < num_classes)
        labeled_sums.index_add_(0, labels[valid], labeled_features[valid])
        counts.index_add_(
            0,
            labels[valid],
            torch.ones_like(labels[valid], dtype=pool_features.dtype),
        )
    labeled_means = labeled_sums / counts.clamp_min(1.0).unsqueeze(1)
    prototypes = (
        counts.unsqueeze(1) * labeled_means + _FIXED_KAPPA * soft_prototypes
    ) / (counts + _FIXED_KAPPA).unsqueeze(1)
    return F.normalize(prototypes, dim=-1)


def match_image_temperature(
    logits: torch.Tensor,
    target_entropy: torch.Tensor | float,
    max_iterations: int = 60,
) -> float:
    """Find image temperature whose mean entropy matches the text branch."""
    logits = torch.as_tensor(logits).detach().float().cpu()
    if logits.ndim != 2 or logits.shape[1] == 0:
        raise ValueError("logits must have shape [num_samples, num_classes]")
    if logits.shape[0] == 0:
        return 1.0

    target = float(torch.as_tensor(target_entropy).detach().float().mean().item())
    target = min(max(target, 0.0), math.log(logits.shape[1]))

    def mean_entropy(temperature: float) -> float:
        probs = F.softmax(logits / temperature, dim=-1)
        return float(entropy(probs).mean().item())

    low = 1e-6
    high = 1.0
    if target <= mean_entropy(low) + 1e-7:
        return low
    while mean_entropy(high) < target and high < 1e6:
        high *= 2.0
    if mean_entropy(high) < target:
        return high

    for _ in range(max(1, int(max_iterations))):
        middle = 0.5 * (low + high)
        if mean_entropy(middle) < target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


fit_image_temperature = match_image_temperature


def reducible_uncertainty(
    text_probs: torch.Tensor,
    image_probs: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(U, A, E, learnability)`` for the two-member committee.

    ``E`` is cross-modal disagreement. ``A/log(K)`` estimates the fraction of
    uncertainty shared by both branches; its complement discounts ambiguity
    that an additional label is unlikely to resolve.
    """
    text_probs = _as_probability_matrix(text_probs, "text_probs")
    image_probs = _as_probability_matrix(image_probs, "image_probs")
    if text_probs.shape != image_probs.shape:
        raise ValueError("text_probs and image_probs must have the same shape")

    consensus = 0.5 * (entropy(text_probs) + entropy(image_probs))
    disagreement = jensen_shannon_divergence(text_probs, image_probs)
    if text_probs.shape[1] <= 1:
        learnability = torch.zeros_like(consensus)
    else:
        shared_ambiguity = (consensus / math.log(text_probs.shape[1])).clamp(0.0, 1.0)
        learnability = 1.0 - shared_ambiguity
    utility = disagreement * learnability
    return utility, consensus, disagreement, learnability


def conditional_facility_location(
    features: torch.Tensor,
    weights: torch.Tensor,
    fixed_features: Optional[torch.Tensor],
    budget: int,
) -> Tuple[List[int], List[float]]:
    """Greedily maximize weighted coverage beyond the labeled-set baseline.

    For candidate set ``S`` and labeled set ``L``, this maximizes

    ``sum_u w(u) max(0, max_{s in S} sim(u,s) - max_{l in L} sim(u,l))``.

    Dense uncertain regions yield more gain than isolated points because one
    selected representative improves coverage for many weighted examples.
    """
    features = F.normalize(torch.as_tensor(features).detach().float().cpu(), dim=-1)
    weights = torch.as_tensor(weights).detach().float().cpu().flatten().clamp_min(0.0)
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("features must have shape [num_samples, feature_dim] and be non-empty")
    if weights.numel() != features.shape[0]:
        raise ValueError("weights must contain one value per feature")

    budget = min(max(int(budget), 0), features.shape[0])
    if budget == 0:
        return [], []
    if float(weights.sum().item()) <= _EPS:
        weights = torch.ones_like(weights)

    if fixed_features is None:
        current_coverage = torch.zeros(features.shape[0], dtype=features.dtype)
    else:
        fixed = torch.as_tensor(fixed_features).detach().float().cpu()
        if fixed.numel() == 0:
            current_coverage = torch.zeros(features.shape[0], dtype=features.dtype)
        else:
            if fixed.ndim != 2 or fixed.shape[1] != features.shape[1]:
                raise ValueError("fixed_features must have shape [num_fixed, feature_dim]")
            fixed = F.normalize(fixed, dim=-1)
            current_coverage = (features @ fixed.t()).max(dim=1).values.clamp_min(0.0)

    # The exact objective requires all pairwise similarities. This is practical
    # for the current pool-scale experiments and keeps the selection rule free
    # of a candidate-filter hyperparameter.
    similarities = (features @ features.t()).clamp_min(0.0)
    available = torch.ones(features.shape[0], dtype=torch.bool)
    selected: List[int] = []
    marginal_gains: List[float] = []

    for _ in range(budget):
        improvements = (similarities - current_coverage.unsqueeze(1)).clamp_min(0.0)
        gains = (weights.unsqueeze(1) * improvements).sum(dim=0)
        gains[~available] = -float("inf")
        chosen = int(torch.argmax(gains).item())
        selected.append(chosen)
        marginal_gains.append(float(gains[chosen].item()))
        available[chosen] = False
        current_coverage = torch.maximum(current_coverage, similarities[:, chosen])

    return selected, marginal_gains


class CoDALStrategy(BaseStrategy):
    """Cross-modal debiased acquisition with conditional facility location."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.last_query_stats: Dict = {}
        self._centered_feature_cache_key: Optional[Tuple[int, int]] = None
        self._centered_feature_cache: Optional[torch.Tensor] = None
        self._feature_mean: Optional[torch.Tensor] = None
        self._zero_shot_cache_key: Optional[Tuple[int, int, int]] = None
        self._zero_shot_prob_cache: Optional[torch.Tensor] = None

    def _prior_topk(self, ctx: QueryContext) -> int:
        al = ctx.cfg.get("active_learning", {})
        return max(1, int(al.get("codal_N", al.get("cec_N", 10))))

    @staticmethod
    def _extract_evidence_features(ctx: QueryContext, indices: List[int]) -> torch.Tensor:
        extractor = getattr(ctx.trainer, "extract_evidence_features", None)
        if callable(extractor):
            return extractor(ctx.train_dataset, indices)
        return ctx.trainer.extract_features(ctx.train_dataset, indices)

    def _centered_pool_features(
        self,
        ctx: QueryContext,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total = len(ctx.train_dataset)
        cache_key = (id(ctx.train_dataset), total)
        if self._centered_feature_cache_key != cache_key:
            all_features = torch.as_tensor(
                self._extract_evidence_features(ctx, list(range(total)))
            ).detach().float().cpu()
            if all_features.ndim != 2 or all_features.shape[0] != total:
                raise ValueError("evidence feature extractor must return [dataset_size, feature_dim]")
            centered_all, mean = center_normalize_features(all_features)
            self._centered_feature_cache_key = cache_key
            self._centered_feature_cache = centered_all
            self._feature_mean = mean

        centered_all = self._centered_feature_cache
        mean = self._feature_mean
        if centered_all is None or mean is None:
            raise RuntimeError("CoDAL feature cache was not initialized")
        unlabeled = centered_all[torch.as_tensor(ctx.unlabeled_indices, dtype=torch.long)]
        labeled = centered_all[torch.as_tensor(ctx.labeled_indices, dtype=torch.long)]
        return unlabeled, labeled, mean

    def _fixed_zero_shot_probs(
        self,
        ctx: QueryContext,
        num_classes: int,
    ) -> torch.Tensor:
        total = len(ctx.train_dataset)
        cache_key = (id(ctx.train_dataset), total, num_classes)
        extractor = getattr(ctx.trainer, "extract_zero_shot_logits", None)
        if callable(extractor):
            if self._zero_shot_cache_key != cache_key:
                logits = torch.as_tensor(
                    extractor(ctx.train_dataset, list(range(total)))
                ).detach().float().cpu()
                if logits.shape != (total, num_classes):
                    raise ValueError("zero-shot logits must have shape [dataset_size, num_classes]")
                self._zero_shot_cache_key = cache_key
                self._zero_shot_prob_cache = F.softmax(logits, dim=-1)
            if self._zero_shot_prob_cache is None:
                raise RuntimeError("CoDAL zero-shot cache was not initialized")
            rows = torch.as_tensor(ctx.unlabeled_indices, dtype=torch.long)
            return self._zero_shot_prob_cache[rows]

        # Lightweight custom trainers may not expose a separate frozen model.
        # QueryContext then supplies its explicit fallback for the current pool.
        probs = torch.as_tensor(ctx.zero_shot_probs).detach().float().cpu()
        if probs.shape != (len(ctx.unlabeled_indices), num_classes):
            raise ValueError("zero-shot probabilities have the wrong shape")
        return probs

    def _query(self, ctx: QueryContext) -> List[int]:
        self.last_query_stats = {}
        budget = min(max(int(ctx.budget), 0), len(ctx.unlabeled_indices))
        if budget == 0:
            return []

        logits = torch.as_tensor(ctx.unlabeled_logits).detach().float().cpu()
        if logits.ndim != 2 or logits.shape[0] != len(ctx.unlabeled_indices):
            raise ValueError("trainer.extract_logits must return [num_unlabeled, num_classes]")
        num_classes = logits.shape[1]
        top_n = self._prior_topk(ctx)
        prior, text_probs = calibrate_topk_class_prior(F.softmax(logits, dim=-1), top_n)

        unlabeled_features, labeled_features, feature_mean = self._centered_pool_features(ctx)
        zero_shot_probs = self._fixed_zero_shot_probs(ctx, num_classes)
        labels = (
            torch.as_tensor(ctx.labeled_labels).detach().long().cpu()
            if ctx.labeled_indices
            else torch.empty(0, dtype=torch.long)
        )
        prototypes = build_zero_shot_image_prototypes(
            unlabeled_features,
            zero_shot_probs,
            labeled_features,
            labels,
            num_classes,
        )

        image_logits = unlabeled_features @ prototypes.t()
        target_entropy = entropy(text_probs).mean()
        temperature_v = match_image_temperature(image_logits, target_entropy)
        image_probs = F.softmax(image_logits / temperature_v, dim=-1)
        utility, consensus, disagreement, learnability = reducible_uncertainty(
            text_probs,
            image_probs,
        )

        al_cfg = ctx.cfg.get("active_learning", {})
        score_mode = str(al_cfg.get("codal_score", "utility")).lower()
        coverage_mode = str(al_cfg.get("codal_coverage", "conditional")).lower()
        if score_mode in {"entropy", "prompt_entropy"}:
            selection_weights = entropy(text_probs)
        elif score_mode in {"utility", "u", "reducible_uncertainty"}:
            selection_weights = utility
        else:
            raise ValueError(
                "active_learning.codal_score must be 'utility' or 'entropy'"
            )
        if coverage_mode not in {"conditional", "vanilla"}:
            raise ValueError(
                "active_learning.codal_coverage must be 'conditional' or 'vanilla'"
            )
        fixed_features = (
            labeled_features
            if coverage_mode == "conditional" and labeled_features.numel()
            else None
        )

        selected_rows, marginal_gains = conditional_facility_location(
            unlabeled_features,
            selection_weights,
            fixed_features,
            budget,
        )
        selected = [ctx.unlabeled_indices[row] for row in selected_rows]
        selected_hist = torch.bincount(
            text_probs[selected_rows].argmax(dim=1),
            minlength=num_classes,
        )

        self.last_query_stats = {
            "pool_size": len(ctx.unlabeled_indices),
            "labeled_size": len(ctx.labeled_indices),
            "selected_size": len(selected),
            "prior": prior.tolist(),
            "prior_topk": top_n,
            "prototype_source": "fixed_zero_shot",
            "kappa": _FIXED_KAPPA,
            "feature_mean_norm": float(feature_mean.norm().item()),
            "temperature_v": float(temperature_v),
            "target_entropy": float(target_entropy.item()),
            "image_entropy_mean": float(entropy(image_probs).mean().item()),
            "consensus_mean": float(consensus.mean().item()),
            "disagreement_mean": float(disagreement.mean().item()),
            "learnability_mean": float(learnability.mean().item()),
            "utility_mean": float(utility.mean().item()),
            "utility_max": float(utility.max().item()),
            "facility_gain_total": float(sum(marginal_gains)),
            "facility_marginal_gains": marginal_gains,
            "selected_class_hist": selected_hist.tolist(),
            "selected_indices": list(selected),
            "fixed_center_count": len(ctx.labeled_indices),
            "ablation_score": score_mode,
            "ablation_coverage": coverage_mode,
        }
        logger.info(
            f"CoDAL acquisition | unlabeled={len(ctx.unlabeled_indices)} "
            f"labeled={len(ctx.labeled_indices)} budget={budget} selected={len(selected)} "
            f"A={consensus.mean():.3f} E={disagreement.mean():.3f} "
            f"learn={learnability.mean():.3f} U={utility.mean():.4f} "
            f"facility_gain={sum(marginal_gains):.4f}"
        )
        return selected


CodalStrategy = CoDALStrategy
CoDAL = CoDALStrategy
