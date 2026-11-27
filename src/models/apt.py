import torch
import torch.nn as nn
import torch.nn.functional as F
from clip import clip
from typing import List

from src.config import ConfigNode, coerce_to_int, coerce_to_str, coerce_to_float
from src.dataset_prompts import get_dataset_prompt
from src.logger import logger
from src.utils import format_params
from src.models.clip_utils import encode_zero_shot_text_features, load_clip_to_cpu
from src.engine.trainer import BaseTrainer


class CrossAttention(nn.Module):
    def __init__(self, feature_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads)
        self.norm1 = nn.LayerNorm(feature_dim)
        self.norm2 = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(dropout)
        self.feed_forward = nn.Linear(feature_dim, feature_dim)

    def forward(self, unpooled, text_features):
        out, attn_weights = self.cross_attn(text_features, unpooled, unpooled)
        text_features = self.norm1(self.dropout(text_features + out))
        ff = self.feed_forward(text_features)
        text_features = self.norm2(self.dropout(text_features + ff))
        return text_features, attn_weights


class ImageEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        visual = clip_model.visual
        self.conv1 = visual.conv1
        self.class_embedding = visual.class_embedding
        self.positional_embedding = visual.positional_embedding
        self.ln_pre = visual.ln_pre
        self.transformer = visual.transformer
        self.ln_post = visual.ln_post
        self.proj = visual.proj
        self._pos_embed_cache = {}

    def _interpolate_pos_embed(self, pos_embed, num_patches):
        expected_patches = pos_embed.shape[0] - 1
        if num_patches == expected_patches:
            return pos_embed
        cache_key = (num_patches, pos_embed.device)
        if cache_key in self._pos_embed_cache:
            return self._pos_embed_cache[cache_key]
        cls_embed = pos_embed[:1]
        patch_embed = pos_embed[1:]
        src_size = int(expected_patches ** 0.5)
        tgt_size = int(num_patches ** 0.5)
        embed_dim = patch_embed.shape[-1]
        patch_embed = patch_embed.reshape(1, src_size, src_size, embed_dim).permute(0, 3, 1, 2)
        patch_embed = F.interpolate(patch_embed, size=(tgt_size, tgt_size), mode="bicubic", align_corners=False)
        patch_embed = patch_embed.permute(0, 2, 3, 1).reshape(num_patches, embed_dim)
        result = torch.cat([cls_embed, patch_embed], dim=0)
        self._pos_embed_cache[cache_key] = result
        return result

    def forward(self, x):
        x = x.type(self.conv1.weight.dtype)
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        cls_tokens = self.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls_tokens, x], dim=1)
        num_patches = x.shape[1] - 1
        pos_embed = self._interpolate_pos_embed(self.positional_embedding, num_patches)
        x = x + pos_embed.to(x.dtype)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)
        for block in self.transformer.resblocks:
            x = block(x)
        final_unpooled = x.permute(1, 0, 2)
        final_unpooled = self.ln_post(final_unpooled)
        if self.proj is not None:
            final_unpooled = final_unpooled @ self.proj
        global_feature = final_unpooled[:, 0, :]
        return final_unpooled, global_feature


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip_model = clip_model
        self.dtype = clip_model.dtype
        self.text_projection = clip_model.text_projection

    def encode_text_tokens(self, text):
        x = self.clip_model.token_embedding(text).type(self.dtype)
        x = x + self.clip_model.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.clip_model.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.clip_model.ln_final(x).type(self.dtype)
        return x

    def cls_from_tokens(self, tokens, text):
        eos = text.argmax(dim=-1)
        cls = tokens[torch.arange(tokens.shape[0]), eos]
        return cls @ self.text_projection

    def encode_text(self, text):
        tokens = self.encode_text_tokens(text)
        return self.cls_from_tokens(tokens, text)


class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames: List[str], clip_model, device):
        super().__init__()
        self.clip_model = clip_model.to(device)
        if not isinstance(cfg, ConfigNode):
            cfg = ConfigNode(cfg)
        self.cfg = cfg
        self.model_cfg = cfg.get("model", ConfigNode())
        self.training_cfg = cfg.get("training", ConfigNode())
        self.device = device

        prompt_dim = self.clip_model.text_projection.shape[1]
        num_heads = coerce_to_int(self.model_cfg.get("num_heads", 8), 8)
        dropout = coerce_to_float(self.model_cfg.get("dropout", 0.1), 0.1)
        num_layers = coerce_to_int(self.model_cfg.get("num_layers", 1), 1)

        self.prompt_learner = nn.ModuleList([
            CrossAttention(feature_dim=prompt_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.vis_encoder = ImageEncoder(self.clip_model)
        self.logit_scale = clip_model.logit_scale

        self.text_features = self._init_text_features(classnames)

    def _init_text_features(self, classnames: List[str]) -> torch.Tensor:
        data_cfg = self.cfg.get("data", ConfigNode())
        dataset_name = coerce_to_str(data_cfg.get("dataset_name", "ImageNet"), "ImageNet")
        template = get_dataset_prompt(dataset_name)
        text_encoder = TextEncoder(self.clip_model).to(self.device)
        prompts = [template.format(c.replace("_", " ")) for c in classnames]
        tokenized = torch.cat([clip.tokenize(p) for p in prompts]).to(self.device)
        tokens = text_encoder.encode_text_tokens(tokenized)
        text_features = text_encoder.cls_from_tokens(tokens, tokenized)
        return text_features

    def forward(self, image):
        unpooled_features, image_features = self.vis_encoder(image)

        base_text_features = self.text_features.clone()
        unpooled_images = unpooled_features.permute(1, 0, 2)
        text_features = base_text_features.unsqueeze(1).expand(-1, unpooled_images.shape[1], -1)

        for layer in self.prompt_learner:
            text_features, _ = layer(unpooled_images, text_features)

        text_features = text_features.permute(1, 0, 2)
        text_features = F.normalize(text_features, dim=-1)

        logit_scale = self.logit_scale.exp()
        image_features = F.normalize(image_features, dim=-1)
        image_features = image_features.unsqueeze(1)

        logits = logit_scale * F.cosine_similarity(image_features, text_features, dim=-1)
        return logits

    def encode_image(self, image):
        _, global_feature = self.vis_encoder(image)
        return F.normalize(global_feature, dim=-1)

    def trainable_parameters(self):
        return self.prompt_learner.parameters()


class APTTrainer(BaseTrainer):
    DEFAULT_LR = 0.001

    def _build_model(self):
        backbone_name = coerce_to_str(self.model_cfg.get("backbone", "ViT-B/16"), "ViT-B/16")
        num_layers = coerce_to_int(self.model_cfg.get("num_layers", 1), 1)
        num_heads = coerce_to_int(self.model_cfg.get("num_heads", 8), 8)
        dropout = coerce_to_float(self.model_cfg.get("dropout", 0.1), 0.1)

        logger.info(f"Loading CLIP (backbone: {backbone_name})")

        clip_model = load_clip_to_cpu(backbone_name)

        precision = coerce_to_str(self.training_cfg.get("precision", "fp32"), "fp32")
        if precision in ("fp32", "amp"):
            clip_model.float()

        self.model = CustomCLIP(self.cfg, self.classnames, clip_model, self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.trainable_parameters())

        logger.info(f"APT: num_layers={num_layers}, num_heads={num_heads}, dropout={dropout}")
        logger.info(f"Params: {format_params(trainable_params)} trainable / {format_params(total_params)} total")

        self.model.to(self.device)
        self.initial_model_state = {k: v.clone() for k, v in self.model.state_dict().items()}

    def _get_trainable_params(self):
        return list(self.model.trainable_parameters())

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
        if "prompt_learner_state_dict" in checkpoint:
            self.model.prompt_learner.load_state_dict(checkpoint["prompt_learner_state_dict"])
        if self.optimizer and checkpoint.get("optimizer_state_dict"):
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        logger.info(f"Model loaded from {path}")

    def get_checkpoint_state(self):
        return {
            "kind": "apt_prompt",
            "prompt_learner_state": self.model.prompt_learner.state_dict(),
        }

    def load_checkpoint_state(self, state: dict) -> bool:
        if "prompt_learner_state" in state and hasattr(self.model, "prompt_learner"):
            self.model.prompt_learner.load_state_dict(state["prompt_learner_state"], strict=False)
            return True
        return False

    def forward_from_features(self, features: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            features = features.to(self.device)
            base_text_features = self.model.text_features.clone()
            dummy_unpooled = features.unsqueeze(0)
            text_features = base_text_features.unsqueeze(1).expand(-1, features.shape[0], -1)
            for layer in self.model.prompt_learner:
                text_features, _ = layer(dummy_unpooled, text_features)
            text_features = text_features.permute(1, 0, 2)
            text_features = F.normalize(text_features, dim=-1)
            image_features = F.normalize(features, dim=-1).unsqueeze(1)
            logit_scale = self.model.logit_scale.exp()
            logits = logit_scale * F.cosine_similarity(image_features, text_features, dim=-1)
        return logits

    def forward_zero_shot(self, images: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        clip_model = self.model.clip_model
        images = images.to(self.device).to(clip_model.dtype)
        image_features = clip_model.encode_image(images)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        text_features = encode_zero_shot_text_features(
            clip_model,
            self.classnames,
            prompt_template=self._dataset_prompt_template(),
        )
        return clip_model.logit_scale.exp() * image_features @ text_features.t()

    def forward_from_features_with_grad(
        self,
        features: torch.Tensor,
        detach_features: bool = True,
    ) -> torch.Tensor:
        self.model.eval()
        features = features.to(self.device)
        if detach_features:
            features = features.detach()
        base_text_features = self.model.text_features.clone()
        dummy_unpooled = features.unsqueeze(0)
        text_features = base_text_features.unsqueeze(1).expand(-1, features.shape[0], -1)
        for layer in self.model.prompt_learner:
            text_features, _ = layer(dummy_unpooled, text_features)
        text_features = text_features.permute(1, 0, 2)
        text_features = F.normalize(text_features, dim=-1)
        image_features = F.normalize(features, dim=-1).unsqueeze(1)
        logit_scale = self.model.logit_scale.exp()
        logits = logit_scale * F.cosine_similarity(image_features, text_features, dim=-1)
        return logits

    def get_text_features_with_grad(self):
        """Return class text anchors for acquisition strategies such as CB/CBSQ.

        APT conditions its text representation on each image's patch features,
        so there is no single adapted text matrix without choosing a reference
        image. Use the model's class prompt features as stable semantic anchors;
        they share the image embedding space and have one row per class.
        """
        self.model.eval()
        text_features = F.normalize(self.model.text_features, dim=-1)
        return text_features, self.model.logit_scale.exp()
