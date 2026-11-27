import inspect
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.dataset_prompts import get_dataset_prompt
from src.logger import logger
from src.strategies.base import BaseStrategy, QueryContext


@dataclass
class _VLMOutput:
    name: str
    probs: torch.Tensor
    image_features: Optional[torch.Tensor] = None
    text_features: Optional[torch.Tensor] = None


class _IndexedImageDataset(Dataset):
    def __init__(self, dataset, indices: Sequence[int], transform):
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> torch.Tensor:
        index = self.indices[item]
        if hasattr(self.dataset, "samples"):
            path = self.dataset.samples[index][0]
            with Image.open(path) as image:
                return self.transform(image.convert("RGB"))

        image, _ = self.dataset[index]
        if torch.is_tensor(image):
            return image.float()
        return self.transform(image.convert("RGB"))


class _OpenCLIPExtractor:
    def __init__(
        self,
        model_name: str,
        pretrained: str,
        cache_dir: str,
        device: torch.device,
    ):
        self.model_name = model_name
        self.pretrained = pretrained
        self.cache_dir = os.path.abspath(cache_dir)
        self.device = device
        self.model, self.preprocess, self.tokenizer = self._load_model()
        self._image_feature_cache: Dict[tuple, Dict[int, torch.Tensor]] = {}
        self._text_feature_cache: Dict[tuple, torch.Tensor] = {}

    def _prepare_cache_env(self) -> None:
        os.makedirs(self.cache_dir, exist_ok=True)
        hf_home = os.path.join(self.cache_dir, "huggingface")
        os.makedirs(hf_home, exist_ok=True)
        os.environ["TORCH_HOME"] = self.cache_dir
        os.environ["HF_HOME"] = hf_home
        os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(hf_home, "hub")
        os.environ["XDG_CACHE_HOME"] = os.path.join(self.cache_dir, "xdg")

    def _load_model(self):
        try:
            import open_clip
        except ImportError as exc:
            raise RuntimeError(
                "NovaMix OpenCLIP backend requires the open_clip_torch package."
            ) from exc

        self._prepare_cache_env()
        kwargs = {
            "model_name": self.model_name,
            "pretrained": self.pretrained,
            "device": self.device,
        }
        signature = inspect.signature(open_clip.create_model_and_transforms)
        has_kwargs = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in signature.parameters.values()
        )
        if "cache_dir" in signature.parameters or has_kwargs:
            kwargs["cache_dir"] = self.cache_dir

        model, _, preprocess = open_clip.create_model_and_transforms(**kwargs)
        model.eval().to(self.device)
        tokenizer = open_clip.get_tokenizer(self.model_name)
        return model, preprocess, tokenizer

    def encode_text(self, classnames: Sequence[str], dataset_name: str) -> torch.Tensor:
        key = (str(dataset_name), tuple(str(name) for name in classnames))
        if key in self._text_feature_cache:
            return self._text_feature_cache[key]

        template = get_dataset_prompt(dataset_name)
        prompts = [
            _format_prompt(template, str(name).replace("_", " "))
            for name in classnames
        ]
        tokens = self.tokenizer(prompts).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(tokens)
        text_features = F.normalize(text_features.float(), dim=-1).cpu()
        self._text_feature_cache[key] = text_features
        return text_features

    def _image_cache_key(self, dataset) -> tuple:
        samples = getattr(dataset, "samples", None)
        if samples:
            sample_sig = tuple(str(path) for path, _ in samples[:3])
            sample_sig += tuple(str(path) for path, _ in samples[-3:])
        else:
            sample_sig = ()
        return (id(dataset), len(dataset), sample_sig)

    def encode_images(
        self,
        dataset,
        indices: Sequence[int],
        batch_size: int,
    ) -> torch.Tensor:
        if not indices:
            return torch.zeros(0, dtype=torch.float32)

        cache_key = self._image_cache_key(dataset)
        cache = self._image_feature_cache.setdefault(cache_key, {})
        missing_indices = [int(index) for index in indices if int(index) not in cache]
        if not missing_indices:
            return torch.stack([cache[int(index)] for index in indices], dim=0)

        loader = DataLoader(
            _IndexedImageDataset(dataset, missing_indices, self.preprocess),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        cursor = 0
        with torch.no_grad():
            for images in loader:
                image_features = self.model.encode_image(images.to(self.device))
                image_features = F.normalize(image_features.float(), dim=-1).cpu()
                batch_indices = missing_indices[cursor:cursor + image_features.shape[0]]
                for index, feature in zip(batch_indices, image_features):
                    cache[int(index)] = feature
                cursor += image_features.shape[0]
        return torch.stack([cache[int(index)] for index in indices], dim=0)

    def output(
        self,
        dataset,
        indices: Sequence[int],
        classnames: Sequence[str],
        dataset_name: str,
        batch_size: int,
        temperature: float,
    ) -> _VLMOutput:
        image_features = self.encode_images(dataset, indices, batch_size)
        text_features = self.encode_text(classnames, dataset_name)
        logits = image_features @ text_features.t()
        probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
        return _VLMOutput(
            name=f"openclip:{self.model_name}/{self.pretrained}",
            probs=probs.float().cpu(),
            image_features=image_features.float().cpu(),
            text_features=text_features.float().cpu(),
        )


def _format_prompt(template: str, classname: str) -> str:
    if "{}" in template:
        return template.format(classname)
    return f"{template} {classname}"


def _as_float_list(value, default: Sequence[float]) -> List[float]:
    if value is None:
        return [float(x) for x in default]
    if not isinstance(value, (list, tuple)):
        raise ValueError("novamix_alpha_grid must be a list of floats.")
    alphas = [float(x) for x in value]
    if not alphas:
        raise ValueError("novamix_alpha_grid must not be empty.")
    return [min(1.0, max(0.0, x)) for x in alphas]


def _openclip_model_configs(value) -> List[Dict[str, str]]:
    if value is None:
        value = [{"model": "ViT-B-16", "pretrained": "laion2b_s34b_b88k"}]
    if not isinstance(value, (list, tuple)):
        raise ValueError("novamix_openclip_models must be a list.")

    configs: List[Dict[str, str]] = []
    for item in value:
        if isinstance(item, str):
            configs.append({"model": item, "pretrained": "laion2b_s34b_b88k"})
            continue
        if not isinstance(item, dict):
            raise ValueError("Each novamix_openclip_models entry must be a mapping.")
        configs.append({
            "model": str(item.get("model", "ViT-B-16")),
            "pretrained": str(item.get("pretrained", "laion2b_s34b_b88k")),
        })
    return configs


def _entropy(probs: torch.Tensor) -> torch.Tensor:
    p = probs.float().clamp_min(1e-12)
    return -(p * p.log()).sum(dim=1)


def _cross_disagreement(predictions: List[torch.Tensor]) -> torch.Tensor:
    if not predictions:
        return torch.zeros(0, dtype=torch.float32)
    if len(predictions) < 2:
        return torch.zeros_like(predictions[0], dtype=torch.float32)

    total = torch.zeros_like(predictions[0], dtype=torch.float32)
    pairs = 0
    for i, pred_i in enumerate(predictions):
        for j, pred_j in enumerate(predictions):
            if i == j:
                continue
            total += (pred_i != pred_j).float()
            pairs += 1
    return total / max(1, pairs)


def _text_mix_inconsistency(
    output: _VLMOutput,
    alpha_grid: Sequence[float],
    temperature: float,
) -> Optional[torch.Tensor]:
    if output.image_features is None or output.text_features is None:
        return None
    if output.image_features.numel() == 0:
        return torch.zeros(0, dtype=torch.float32)
    if output.image_features.dim() != 2 or output.text_features.dim() != 2:
        return None
    if output.image_features.shape[1] != output.text_features.shape[1]:
        return None
    if output.probs.shape[1] < 2:
        return torch.zeros(output.probs.shape[0], dtype=torch.float32)

    image_features = F.normalize(output.image_features.float(), dim=-1)
    text_features = F.normalize(output.text_features.float(), dim=-1)
    top2 = torch.topk(output.probs.float(), k=2, dim=1).indices
    predicted = top2[:, 0]
    runner_up = top2[:, 1]
    runner_anchors = text_features[runner_up]

    flips = torch.zeros(image_features.shape[0], dtype=torch.float32)
    for alpha in alpha_grid:
        mixed = alpha * image_features + (1.0 - alpha) * runner_anchors
        mixed = F.normalize(mixed, dim=-1)
        mixed_logits = mixed @ text_features.t()
        mixed_pred = (mixed_logits / max(temperature, 1e-6)).argmax(dim=1)
        flips += (mixed_pred != predicted).float()
    return flips / max(1, len(alpha_grid))


class NovaMixStrategy(BaseStrategy):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._openclip_extractors: Dict[str, _OpenCLIPExtractor] = {}
        self.last_query_stats = {}

    def _get_config(self, ctx: QueryContext) -> dict:
        al_cfg = ctx.cfg.get("active_learning", {})
        return {
            "openclip_models": _openclip_model_configs(
                al_cfg.get("novamix_openclip_models")
            ),
            "model_cache_dir": str(al_cfg.get("novamix_model_cache_dir", "./models")),
            "temperature": float(al_cfg.get("novamix_temperature", 0.01)),
            "alpha_grid": _as_float_list(
                al_cfg.get("novamix_alpha_grid"),
                [0.1, 0.2, 0.3, 0.4, 0.5],
            ),
            "disagreement_weight": float(
                al_cfg.get("novamix_disagreement_weight", 1.0)
            ),
            "mix_weight": float(al_cfg.get("novamix_mix_weight", 1.0)),
            "batch_size": int(al_cfg.get("novamix_batch_size", 256)),
        }

    def _openclip_extractor(
        self,
        model_name: str,
        pretrained: str,
        cache_dir: str,
        device: torch.device,
    ) -> _OpenCLIPExtractor:
        key = f"{os.path.abspath(cache_dir)}::{model_name}::{pretrained}::{device}"
        if key not in self._openclip_extractors:
            self._openclip_extractors[key] = _OpenCLIPExtractor(
                model_name=model_name,
                pretrained=pretrained,
                cache_dir=cache_dir,
                device=device,
            )
        return self._openclip_extractors[key]

    def _classnames(self, ctx: QueryContext, num_classes: int) -> List[str]:
        names: List[str]
        if hasattr(ctx.trainer, "classnames"):
            names = [str(name) for name in ctx.trainer.classnames]
        elif hasattr(ctx.train_dataset, "classnames"):
            names = ctx.train_dataset.classnames
            names = [str(name) for name in (names() if callable(names) else names)]
        elif hasattr(ctx.train_dataset, "classes"):
            names = [str(name) for name in ctx.train_dataset.classes]
        else:
            names = []

        if len(names) != num_classes:
            logger.warning(
                "NovaMix | class name count does not match trainer logits "
                f"({len(names)} names vs {num_classes} classes); using index labels."
            )
            return [f"class {idx}" for idx in range(num_classes)]
        return names

    def _dataset_name(self, ctx: QueryContext) -> str:
        return str(ctx.cfg.get("data", {}).get("dataset_name", "ImageNet"))

    def _trainer_text_features(self, ctx: QueryContext) -> Optional[torch.Tensor]:
        try:
            return F.normalize(ctx.text_features.float().cpu(), dim=-1)
        except Exception:
            model = getattr(ctx.trainer, "model", None)
            text_features = getattr(model, "text_features", None)
            if text_features is None:
                return None
            return F.normalize(text_features.detach().float().cpu(), dim=-1)

    def _trainer_output(self, ctx: QueryContext) -> _VLMOutput:
        probs = ctx.unlabeled_probs.float().cpu()
        image_features = ctx.unlabeled_features.float().cpu()
        if image_features.dim() == 2:
            image_features = F.normalize(image_features, dim=-1)
        else:
            image_features = None
        text_features = self._trainer_text_features(ctx)
        return _VLMOutput(
            name="trainer",
            probs=probs,
            image_features=image_features,
            text_features=text_features,
        )

    def _build_outputs(self, ctx: QueryContext, cfg: dict) -> List[_VLMOutput]:
        trainer_output = self._trainer_output(ctx)
        outputs = [trainer_output]
        classnames = self._classnames(ctx, trainer_output.probs.shape[1])
        dataset_name = self._dataset_name(ctx)

        for model_cfg in cfg["openclip_models"]:
            extractor = self._openclip_extractor(
                model_name=model_cfg["model"],
                pretrained=model_cfg["pretrained"],
                cache_dir=cfg["model_cache_dir"],
                device=ctx.device,
            )
            outputs.append(
                extractor.output(
                    dataset=ctx.train_dataset,
                    indices=ctx.unlabeled_indices,
                    classnames=classnames,
                    dataset_name=dataset_name,
                    batch_size=cfg["batch_size"],
                    temperature=cfg["temperature"],
                )
            )
        return outputs

    def _query(self, ctx: QueryContext) -> List[int]:
        if ctx.budget <= 0 or not ctx.unlabeled_indices:
            return []

        cfg = self._get_config(ctx)
        outputs = self._build_outputs(ctx, cfg)
        if not outputs:
            return []

        entropies = torch.stack([_entropy(output.probs) for output in outputs], dim=0)
        uncertainty = entropies.mean(dim=0)
        predictions = [output.probs.argmax(dim=1) for output in outputs]
        disagreement = _cross_disagreement(predictions)

        mix_terms = [
            term
            for term in (
                _text_mix_inconsistency(
                    output,
                    alpha_grid=cfg["alpha_grid"],
                    temperature=cfg["temperature"],
                )
                for output in outputs
            )
            if term is not None
        ]
        if mix_terms:
            mix_inconsistency = torch.stack(mix_terms, dim=0).mean(dim=0)
        else:
            mix_inconsistency = torch.zeros_like(uncertainty)

        score = (
            uncertainty
            + cfg["disagreement_weight"] * disagreement
            + cfg["mix_weight"] * mix_inconsistency
        )
        budget = min(int(ctx.budget), len(ctx.unlabeled_indices))
        top_local = torch.argsort(score, descending=True, stable=True)[:budget]
        selected = [ctx.unlabeled_indices[int(i)] for i in top_local.tolist()]

        self.last_query_stats = {
            "model_names": [output.name for output in outputs],
            "entropy_avg": float(uncertainty.mean().item()) if uncertainty.numel() else 0.0,
            "entropy_max": float(uncertainty.max().item()) if uncertainty.numel() else 0.0,
            "disagreement_avg": (
                float(disagreement.mean().item()) if disagreement.numel() else 0.0
            ),
            "mix_inconsistency_avg": (
                float(mix_inconsistency.mean().item())
                if mix_inconsistency.numel()
                else 0.0
            ),
            "score_avg": float(score.mean().item()) if score.numel() else 0.0,
            "score_max": float(score.max().item()) if score.numel() else 0.0,
        }
        return selected
