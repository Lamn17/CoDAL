import random
import torch
import torch.nn.functional as F
from functools import cached_property
from typing import List

from src.config import ConfigNode


class QueryContext:
    def __init__(self, trainer, train_dataset, labeled_indices: List[int],
                 unlabeled_indices: List[int], budget: int, device, cfg):
        self.trainer = trainer
        self.train_dataset = train_dataset
        self.labeled_indices = labeled_indices
        self.unlabeled_indices = unlabeled_indices
        self.budget = budget
        self.device = device
        self.cfg = cfg

    @cached_property
    def unlabeled_features(self) -> torch.Tensor:
        return self.trainer.extract_features(self.train_dataset, self.unlabeled_indices)

    @cached_property
    def evidence_unlabeled_features(self) -> torch.Tensor:
        """Features used by an acquisition rule as evidence features.

        Most strategies use the learner image features directly.  CoDAL can
        override this through the trainer so that its evidence clustering remains
        independent of the trainable prompt parameters.
        """
        extractor = getattr(self.trainer, "extract_evidence_features", None)
        if callable(extractor):
            return extractor(self.train_dataset, self.unlabeled_indices)
        return self.unlabeled_features

    @cached_property
    def labeled_features(self) -> torch.Tensor:
        return self.trainer.extract_features(self.train_dataset, self.labeled_indices)

    @cached_property
    def evidence_labeled_features(self) -> torch.Tensor:
        extractor = getattr(self.trainer, "extract_evidence_features", None)
        if callable(extractor):
            return extractor(self.train_dataset, self.labeled_indices)
        return self.labeled_features

    @cached_property
    def unlabeled_logits(self) -> torch.Tensor:
        return self.trainer.extract_logits(self.train_dataset, self.unlabeled_indices)

    @cached_property
    def zero_shot_logits(self) -> torch.Tensor:
        """Logits from the frozen CLIP reference model, when available."""
        extractor = getattr(self.trainer, "extract_zero_shot_logits", None)
        if callable(extractor):
            return extractor(self.train_dataset, self.unlabeled_indices)
        # Lightweight/synthetic trainers used by tools and tests may not
        # expose a separate frozen reference.  In that case the caller can
        # explicitly fall back to the learner posterior.
        return self.unlabeled_logits

    @cached_property
    def zero_shot_probs(self) -> torch.Tensor:
        return F.softmax(self.zero_shot_logits, dim=-1)

    @cached_property
    def unlabeled_probs(self) -> torch.Tensor:
        return F.softmax(self.unlabeled_logits, dim=-1)

    @cached_property
    def labeled_logits(self) -> torch.Tensor:
        return self.trainer.extract_logits(self.train_dataset, self.labeled_indices)

    @cached_property
    def labeled_probs(self) -> torch.Tensor:
        return F.softmax(self.labeled_logits, dim=-1)

    @cached_property
    def labeled_labels(self) -> torch.Tensor:
        return self.trainer.extract_labels(self.train_dataset, self.labeled_indices)

    @cached_property
    def unlabeled_gradient_embeddings(self) -> torch.Tensor:
        return self.trainer.extract_gradient_embeddings(self.train_dataset, self.unlabeled_indices)

    @cached_property
    def text_features(self) -> torch.Tensor:
        tf, _ = self.trainer.get_text_features_with_grad()
        return tf.detach()

    def forward_features(self, features: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and features.requires_grad:
            return self.trainer.forward_from_features_with_grad(features, detach_features=False)
        return self.trainer.forward_from_features(features)


class BaseStrategy:
    def __init__(self, cfg):
        self.cfg = cfg if isinstance(cfg, ConfigNode) else ConfigNode(cfg)

    def query(self, ctx: "QueryContext") -> List[int]:
        if len(ctx.labeled_indices) == 0:
            allow_random_init = bool(
                ctx.cfg.get("active_learning", {}).get("allow_random_init", False)
            )
            if allow_random_init:
                budget = min(ctx.budget, len(ctx.unlabeled_indices))
                return random.sample(ctx.unlabeled_indices, budget)
        return self._query(ctx)

    def _query(self, ctx: "QueryContext") -> List[int]:
        raise NotImplementedError
