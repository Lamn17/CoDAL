import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from typing import Dict, List, Tuple

from src.config import ConfigNode, coerce_to_str, coerce_to_int, coerce_to_float
from src.dataset_prompts import get_dataset_prompt
from src.logger import logger
from src.utils import resolve_torch_device, compute_metrics, format_params


_IMAGE_FEATURE_CACHE: Dict[Tuple, Dict[int, torch.Tensor]] = {}


class BaseTrainer:
    DEFAULT_LR = 0.002
    USE_CACHED_FEATURE_LOGITS = False

    def __init__(self, cfg, classnames: List[str], device: str = "cuda"):
        if not isinstance(cfg, ConfigNode):
            cfg = ConfigNode(cfg)
        self.cfg = cfg
        self.training_cfg = cfg.get("training", ConfigNode())
        self.model_cfg = cfg.get("model", ConfigNode())
        self.classnames = classnames
        self.device = resolve_torch_device(
            self.training_cfg.get("device", device), default="cuda:0", key="training.device"
        )

        self.model: nn.Module = None
        self.optimizer = None
        self.scheduler = None
        self.initial_model_state = None

        self._build_model()
        self._setup_optimizer()

        precision_mode = coerce_to_str(self.training_cfg.get("precision", "fp32"), "fp32")
        from torch.cuda.amp import GradScaler
        self.scaler = GradScaler() if precision_mode == "amp" else None

    def _build_model(self):
        raise NotImplementedError("Subclass must implement _build_model()")

    def _setup_optimizer(self):
        lr = coerce_to_float(self.training_cfg.get("learning_rate", self.DEFAULT_LR), self.DEFAULT_LR)
        weight_decay = coerce_to_float(self.training_cfg.get("weight_decay", 0.0005), 0.0005)
        momentum = coerce_to_float(self.training_cfg.get("momentum", 0.9), 0.9)
        optimizer_type = coerce_to_str(self.training_cfg.get("optimizer", "SGD"), "SGD")
        trainable_params = self._get_trainable_params()

        if optimizer_type == "AdamW":
            self.optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        elif optimizer_type == "Adam":
            self.optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
        else:
            self.optimizer = torch.optim.SGD(
                trainable_params, lr=lr, weight_decay=weight_decay, momentum=momentum
            )

        num_epochs = coerce_to_int(self.training_cfg.get("epochs", 200), 200)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=num_epochs)

    def _get_trainable_params(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def reset_model(self):
        self.model.load_state_dict(self.initial_model_state)
        self.model.to(self.device)

    def reset_optimizer_scheduler(self):
        self._setup_optimizer()

    def train_step(self, batch):
        images, labels = batch
        images = images.to(self.device)
        labels = labels.to(self.device)
        self.model.train()

        precision = coerce_to_str(self.training_cfg.get("precision", "fp32"), "fp32")
        if precision == "amp":
            from torch.cuda.amp import autocast
            with autocast():
                logits = self.model(images)
                loss = F.cross_entropy(logits, labels)
            self.optimizer.zero_grad()
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
        else:
            logits = self.model(images)
            loss = F.cross_entropy(logits, labels)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        _, predicted = torch.max(logits.data, 1)
        correct = (predicted == labels).sum().item()
        accuracy = 100 * correct / labels.size(0)
        return {"loss": loss.item(), "accuracy": accuracy}

    def evaluate(self, dataloader):
        self.model.eval()
        correct = 0
        total = 0
        running_loss = 0.0
        steps = 0
        all_preds = []
        all_labels_list = []

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                logits = self.model(images)
                loss = F.cross_entropy(logits, labels)
                running_loss += loss.item()
                steps += 1
                _, predicted = torch.max(logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels_list.extend(labels.cpu().numpy())

        metrics = compute_metrics(all_labels_list, all_preds)
        metrics["loss"] = running_loss / max(1, steps)
        metrics["predictions"] = all_preds
        metrics["true_labels"] = all_labels_list
        return metrics

    def save_model(self, path: str):
        checkpoint = {
            "prompt_learner_state_dict": self.model.prompt_learner.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "cfg": self.cfg,
        }
        torch.save(checkpoint, path)

    def load_model(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        state_dict = checkpoint.get("prompt_learner_state_dict", {})
        state_dict.pop("token_prefix", None)
        state_dict.pop("token_suffix", None)
        self.model.prompt_learner.load_state_dict(state_dict, strict=False)
        if self.optimizer and checkpoint.get("optimizer_state_dict"):
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        logger.info(f"Model loaded from {path}")

    def get_checkpoint_state(self):
        return {
            "kind": "prompt_ctx",
            "ctx": self.model.prompt_learner.ctx.detach().cpu(),
        }

    def load_checkpoint_state(self, state: dict) -> bool:
        if "ctx" in state and hasattr(self.model, "prompt_learner"):
            self.model.prompt_learner.ctx.data = state["ctx"].to(
                device=self.model.prompt_learner.ctx.device,
                dtype=self.model.prompt_learner.ctx.dtype,
            )
            return True
        return False

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            return self.model.encode_image(images.to(self.device))

    def forward_from_features(self, features: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Subclass must implement forward_from_features")

    def forward_from_features_with_grad(
        self,
        features: torch.Tensor,
        detach_features: bool = True,
    ) -> torch.Tensor:
        raise NotImplementedError("Subclass must implement forward_from_features_with_grad")

    def get_text_features_with_grad(self):
        raise NotImplementedError

    def _image_feature_cache_key(self, dataset) -> Tuple:
        data_cfg = self.cfg.get("data", ConfigNode())
        model_cfg = self.cfg.get("model", ConfigNode())
        return (
            id(dataset),
            len(dataset),
            str(data_cfg.get("dataset_name", "")),
            str(data_cfg.get("root", "")),
            str(model_cfg.get("method", "")),
            str(model_cfg.get("backbone", "")),
            str(self.training_cfg.get("precision", "fp32")),
            tuple(str(name) for name in self.classnames),
        )

    def extract_features(self, dataset, indices: List[int]) -> torch.Tensor:
        if not indices:
            return torch.zeros(0, dtype=torch.float32)
        key = self._image_feature_cache_key(dataset)
        cache = _IMAGE_FEATURE_CACHE.setdefault(key, {})
        missing_indices = [int(index) for index in indices if int(index) not in cache]
        if missing_indices:
            subset = Subset(dataset, missing_indices)
            num_workers = self.cfg.get("data", ConfigNode()).get("num_workers", 4)
            loader = DataLoader(subset, batch_size=256, shuffle=False, num_workers=num_workers)
            self.model.eval()
            cursor = 0
            with torch.no_grad():
                for images, _ in loader:
                    images = images.to(self.device)
                    feats = self.model.encode_image(images).detach().cpu()
                    batch_indices = missing_indices[cursor:cursor + feats.shape[0]]
                    for index, feature in zip(batch_indices, feats):
                        cache[int(index)] = feature
                    cursor += feats.shape[0]
        return torch.stack([cache[int(index)] for index in indices], dim=0)

    def extract_evidence_features(
        self,
        dataset,
        indices: List[int],
        feature_space: str = "final_clip",
    ) -> torch.Tensor:
        """Return frozen features for evidence-based acquisition.

        The default trainer feature is the final CLIP image embedding.  A
        strategy may request another feature space when a trainer implements
        the corresponding hook; keeping the hook here makes CoDAL usable with
        lightweight and synthetic trainers as well.
        """
        normalized = str(feature_space).strip().lower().replace("-", "_")
        if normalized in {"final", "final_clip", "clip", "clip_image", "image"}:
            return self.extract_features(dataset, indices)

        if normalized in {"evidence", "evidence_features"}:
            raise ValueError("feature_space='evidence' is not a concrete feature extractor")

        extractor = getattr(self, f"extract_{normalized}_features", None)
        if callable(extractor) and extractor is not self.extract_evidence_features:
            return extractor(dataset, indices)

        raise ValueError(
            f"Trainer {type(self).__name__} does not provide CoDAL feature space "
            f"'{feature_space}'. Use final_clip or implement the matching extractor."
        )

    def forward_zero_shot(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass for the frozen CLIP reference.

        Concrete VLM trainers override this to use the fixed
        ``a photo of a [CLASS].`` template.  The fallback is intentionally
        conservative for small test trainers.
        """
        return self.model(images)

    def extract_zero_shot_logits(self, dataset, indices: List[int]) -> torch.Tensor:
        if not indices:
            return torch.zeros(0, dtype=torch.float32)

        subset = Subset(dataset, indices)
        num_workers = coerce_to_int(self.cfg.get("data", ConfigNode()).get("num_workers", 4), 4)
        loader = DataLoader(subset, batch_size=256, shuffle=False, num_workers=num_workers)
        all_logits = []
        self.model.eval()
        with torch.no_grad():
            for images, _ in loader:
                logits = self.forward_zero_shot(images.to(self.device))
                all_logits.append(logits.detach().cpu())
        return torch.cat(all_logits, dim=0)

    def _dataset_prompt_template(self) -> str:
        data_cfg = self.cfg.get("data", ConfigNode())
        dataset_name = coerce_to_str(
            data_cfg.get("dataset_name", "ImageNet"),
            "ImageNet",
        )
        return get_dataset_prompt(dataset_name)

    def get_codal_text_features(self) -> torch.Tensor:
        """Return frozen zero-shot class anchors for CoDAL prototypes."""
        clip_model = getattr(self.model, "_clip_model", None)
        if clip_model is None:
            clip_model = getattr(self.model, "clip_model", None)
        if clip_model is not None:
            from src.models.clip_utils import encode_zero_shot_text_features

            return encode_zero_shot_text_features(
                clip_model,
                self.classnames,
                prompt_template=self._dataset_prompt_template(),
            ).detach()

        # Lightweight trainers can expose their class anchors through the
        # existing text-feature hook without needing a CLIP implementation.
        getter = getattr(self, "get_text_features_with_grad", None)
        if callable(getter):
            value = getter()
            return (value[0] if isinstance(value, (tuple, list)) else value).detach()
        raise AttributeError("Trainer does not expose CoDAL text anchors")

    def _extract_logits_from_cached_features(self, dataset, indices: List[int]) -> torch.Tensor:
        features = self.extract_features(dataset, indices)
        logits = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, features.shape[0], 256):
                batch = features[start:start + 256]
                logits.append(self.forward_from_features(batch).detach().cpu())
        return torch.cat(logits, dim=0)

    def _extract_logits_from_images(self, dataset, indices: List[int]) -> torch.Tensor:
        subset = Subset(dataset, indices)
        num_workers = self.cfg.get("data", ConfigNode()).get("num_workers", 4)
        loader = DataLoader(subset, batch_size=256, shuffle=False, num_workers=num_workers)
        all_logits = []
        self.model.eval()
        with torch.no_grad():
            for images, _ in loader:
                images = images.to(self.device)
                logits = self.model(images)
                all_logits.append(logits.cpu())
        return torch.cat(all_logits, dim=0)

    def extract_logits(self, dataset, indices: List[int]) -> torch.Tensor:
        if not indices:
            return torch.zeros(0, dtype=torch.float32)
        if self.USE_CACHED_FEATURE_LOGITS:
            return self._extract_logits_from_cached_features(dataset, indices)
        return self._extract_logits_from_images(dataset, indices)

    def extract_labels(self, dataset, indices: List[int]) -> torch.Tensor:
        labels = [dataset[i][1] for i in indices]
        return torch.tensor(labels, dtype=torch.long)

    def extract_gradient_embeddings(self, dataset, indices: List[int]) -> torch.Tensor:
        if not indices:
            return torch.zeros(0, dtype=torch.float32)
        subset = Subset(dataset, indices)
        num_workers = self.cfg.get("data", ConfigNode()).get("num_workers", 4)
        loader = DataLoader(subset, batch_size=64, shuffle=False, num_workers=num_workers)
        embeddings = []
        self.model.eval()
        for images, _ in loader:
            images = images.to(self.device)
            feats = self.model.encode_image(images)
            logits = self.forward_from_features_with_grad(feats)
            probs = F.softmax(logits, dim=-1)
            pred_labels = probs.argmax(dim=-1)
            loss = F.cross_entropy(logits, pred_labels)
            self.optimizer.zero_grad()
            loss.backward()
            with torch.no_grad():
                grad_emb = torch.einsum("bi,bj->bij", feats.detach(), (probs - F.one_hot(pred_labels, probs.size(1)).float()).detach())
                embeddings.append(grad_emb.view(grad_emb.size(0), -1).cpu())
        return torch.cat(embeddings, dim=0)

    def get_prompt_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.model.prompt_learner.parameters() if p.requires_grad]

    def compute_logits_with_grad(self, dataset, indices: List[int], batch_size: int = 128):
        if not indices:
            return torch.zeros(0, dtype=torch.float32)
        subset = Subset(dataset, indices)
        num_workers = coerce_to_int(self.cfg.get("data", ConfigNode()).get("num_workers", 4), 4)
        use_persistent = num_workers > 0
        loader = DataLoader(
            subset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=use_persistent if num_workers > 0 else False,
            prefetch_factor=2 if num_workers > 0 else None,
        )
        all_logits = []
        self.model.eval()
        for images, _ in loader:
            images = images.to(self.device, non_blocking=True)
            with torch.no_grad():
                images = images.detach()
            logits = self.model(images)
            all_logits.append(logits)
        return torch.cat(all_logits, dim=0)
