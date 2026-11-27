import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from typing import List

from src.config import ConfigNode, coerce_to_int, coerce_to_str
from src.logger import logger
from src.utils import format_params
from src.models.clip_utils import encode_zero_shot_text_features, load_clip_to_cpu
from src.engine.trainer import BaseTrainer, _IMAGE_FEATURE_CACHE

_tokenizer = _Tokenizer()


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class MaPLeTextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, compound_prompts_deeper_text):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        n_ctx = compound_prompts_deeper_text[0].shape[0] if len(compound_prompts_deeper_text) > 0 else 0

        for i, resblock in enumerate(self.transformer.resblocks):
            if i > 0 and i <= len(compound_prompts_deeper_text):
                prefix = x[:1, :, :]
                suffix = x[1 + n_ctx:, :, :]
                textual_ctx = compound_prompts_deeper_text[i - 1]
                textual_ctx = textual_ctx.expand(x.shape[1], -1, -1).permute(1, 0, 2).to(x.dtype)
                x = torch.cat([prefix, textual_ctx, suffix], dim=0)
            x = resblock(x)

        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class MultiModalPromptLearner(nn.Module):
    def __init__(self, cfg, classnames: List[str], clip_model):
        super().__init__()
        if not isinstance(cfg, ConfigNode):
            cfg = ConfigNode(cfg)
        model_cfg = cfg.get("model", ConfigNode())

        n_cls = len(classnames)
        n_ctx = coerce_to_int(model_cfg.get("n_ctx", 2), 2)
        ctx_init = coerce_to_str(model_cfg.get("ctx_init", ""), "")
        prompt_depth = coerce_to_int(model_cfg.get("prompt_depth", 9), 9)

        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]

        assert prompt_depth >= 1, "For MaPLe, prompt_depth should be >= 1"
        self.compound_prompts_depth = prompt_depth

        if ctx_init and n_ctx <= 4:
            ctx_init = ctx_init.replace("_", " ")
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        logger.info("MaPLe design: Multi-modal Prompt Learning")
        logger.info(f'Initial context: "{prompt_prefix}"')
        logger.info(f"Number of MaPLe context words (tokens): {n_ctx}")

        self.proj = nn.Linear(ctx_dim, 768)
        self.ctx = nn.Parameter(ctx_vectors)

        self.compound_prompts_text = nn.ParameterList([
            nn.Parameter(torch.empty(n_ctx, 512))
            for _ in range(self.compound_prompts_depth - 1)
        ])
        for single_para in self.compound_prompts_text:
            nn.init.normal_(single_para, std=0.02)

        single_layer = nn.Linear(ctx_dim, 768)
        self.compound_prompt_projections = _get_clones(single_layer, self.compound_prompts_depth - 1)

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix
        prompts = torch.cat([prefix, ctx, suffix], dim=1)

        visual_deep_prompts = []
        for index, layer in enumerate(self.compound_prompt_projections):
            visual_deep_prompts.append(layer(self.compound_prompts_text[index]))

        return prompts, self.proj(self.ctx), self.compound_prompts_text, visual_deep_prompts


class VisionEncoder(nn.Module):
    def __init__(self, clip_visual):
        super().__init__()
        self.conv1 = clip_visual.conv1
        self.class_embedding = clip_visual.class_embedding
        self.positional_embedding = clip_visual.positional_embedding
        self.ln_pre = clip_visual.ln_pre
        self.transformer = clip_visual.transformer
        self.ln_post = clip_visual.ln_post
        self.proj = clip_visual.proj

    def forward(self, x, shared_ctx, compound_deeper_prompts):
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        x = torch.cat([
            self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
            x
        ], dim=1)
        x = x + self.positional_embedding.to(x.dtype)

        visual_ctx = shared_ctx.expand(x.shape[0], -1, -1).to(x.dtype)
        x = torch.cat([x, visual_ctx], dim=1)
        n_ctx = shared_ctx.shape[0]

        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)

        for i, resblock in enumerate(self.transformer.resblocks):
            if i > 0 and i <= len(compound_deeper_prompts):
                prefix = x[:x.shape[0] - n_ctx, :, :]
                visual_ctx_i = compound_deeper_prompts[i - 1]
                visual_ctx_i = visual_ctx_i.expand(x.shape[1], -1, -1).permute(1, 0, 2).to(x.dtype)
                x = torch.cat([prefix, visual_ctx_i], dim=0)
            x = resblock(x)

        x = x.permute(1, 0, 2)
        x = self.ln_post(x[:, 0, :])

        if self.proj is not None:
            x = x @ self.proj

        return x


class MaPLeCLIP(nn.Module):
    def __init__(self, cfg, classnames: List[str], clip_model):
        super().__init__()
        object.__setattr__(self, "_clip_model", clip_model)
        self.prompt_learner = MultiModalPromptLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        # Keep the raw token embedding registered for the zero-shot reference
        # used by the frozen zero-shot reference; otherwise it would remain on CPU after model.to().
        self.token_embedding = clip_model.token_embedding
        self.image_encoder = VisionEncoder(clip_model.visual)
        self.text_encoder = MaPLeTextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def forward(self, image):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        prompts, shared_ctx, deep_compound_prompts_text, deep_compound_prompts_vision = self.prompt_learner()
        text_features = self.text_encoder(prompts, tokenized_prompts, deep_compound_prompts_text)
        image_features = self.image_encoder(image.type(self.dtype), shared_ctx, deep_compound_prompts_vision)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logits = logit_scale * image_features @ text_features.t()
        return logits

    def encode_image(self, image):
        _, shared_ctx, _, deep_compound_prompts_vision = self.prompt_learner()
        features = self.image_encoder(image.type(self.dtype), shared_ctx, deep_compound_prompts_vision)
        return features / features.norm(dim=-1, keepdim=True)


class MaPLeTrainer(BaseTrainer):
    DEFAULT_LR = 0.0025
    USE_CACHED_FEATURE_LOGITS = True

    def _build_model(self):
        backbone_name = coerce_to_str(self.model_cfg.get("backbone", "ViT-B/16"), "ViT-B/16")
        n_ctx = coerce_to_int(self.model_cfg.get("n_ctx", 2), 2)
        prompt_depth = coerce_to_int(self.model_cfg.get("prompt_depth", 9), 9)

        logger.info(f"Loading CLIP (backbone: {backbone_name})")

        clip_model = load_clip_to_cpu(backbone_name)

        precision = coerce_to_str(self.training_cfg.get("precision", "fp32"), "fp32")
        if precision in ("fp32", "amp"):
            clip_model.float()

        self.model = MaPLeCLIP(self.cfg, self.classnames, clip_model)

        for name, param in self.model.named_parameters():
            if "prompt_learner" not in name:
                param.requires_grad_(False)

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        logger.info(f"MaPLe: n_ctx={n_ctx}, prompt_depth={prompt_depth}")
        logger.info(f"Params: {format_params(trainable_params)} trainable / {format_params(total_params)} total")

        self.model.to(self.device)
        self.initial_model_state = {k: v.clone() for k, v in self.model.state_dict().items()}

    def get_checkpoint_state(self):
        return {
            "kind": "maple_prompt",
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
            features = features.to(self.device).to(self.model.dtype)
            _, _, deep_compound_prompts_text, _ = self.model.prompt_learner()
            tokenized_prompts = self.model.tokenized_prompts
            prompts, _, deep_compound_prompts_text, _ = self.model.prompt_learner()
            text_features = self.model.text_encoder(prompts, tokenized_prompts, deep_compound_prompts_text)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            features = features / features.norm(dim=-1, keepdim=True)
            logit_scale = self.model.logit_scale.exp()
            logits = logit_scale * features @ text_features.t()
        return logits

    def forward_zero_shot(self, images: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        clip_model = self.model._clip_model
        images = images.to(self.device).to(clip_model.dtype)
        image_features = clip_model.encode_image(images)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        text_features = encode_zero_shot_text_features(
            clip_model,
            self.classnames,
            prompt_template=self._dataset_prompt_template(),
        )
        return clip_model.logit_scale.exp() * image_features @ text_features.t()

    def extract_evidence_features(
        self,
        dataset,
        indices: List[int],
        feature_space: str = "final_clip",
    ) -> torch.Tensor:
        # MaPLe's normal encode_image includes trainable visual prompts.  The
        # CoDAL evidence clustering must use the frozen CLIP image representation.
        normalized = str(feature_space).strip().lower().replace("-", "_")
        if normalized not in {"final", "final_clip", "clip", "image"}:
            return super().extract_evidence_features(dataset, indices, feature_space)
        if not indices:
            return torch.zeros(0, dtype=torch.float32)

        from torch.utils.data import DataLoader, Subset

        cache_key = self._image_feature_cache_key(dataset) + ("frozen_clip",)
        cache = _IMAGE_FEATURE_CACHE.setdefault(cache_key, {})
        missing_indices = [int(index) for index in indices if int(index) not in cache]
        if not missing_indices:
            return torch.stack([cache[int(index)] for index in indices], dim=0)

        subset = Subset(dataset, missing_indices)
        num_workers = int(self.cfg.get("data", ConfigNode()).get("num_workers", 4))
        loader = DataLoader(subset, batch_size=256, shuffle=False, num_workers=num_workers)
        cursor = 0
        self.model.eval()
        with torch.no_grad():
            for images, _ in loader:
                image_features = self.model._clip_model.encode_image(images.to(self.device).to(self.model.dtype))
                image_features = F.normalize(image_features.float(), dim=-1).detach().cpu()
                batch_indices = missing_indices[cursor:cursor + image_features.shape[0]]
                for index, feature in zip(batch_indices, image_features):
                    cache[int(index)] = feature
                cursor += image_features.shape[0]
        return torch.stack([cache[int(index)] for index in indices], dim=0)

    def forward_from_features_with_grad(
        self,
        features: torch.Tensor,
        detach_features: bool = True,
    ) -> torch.Tensor:
        self.model.eval()
        features = features.to(self.device).to(self.model.dtype)
        if detach_features:
            features = features.detach()
        prompts, _, deep_compound_prompts_text, _ = self.model.prompt_learner()
        tokenized_prompts = self.model.tokenized_prompts
        text_features = self.model.text_encoder(prompts, tokenized_prompts, deep_compound_prompts_text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        features = features / features.norm(dim=-1, keepdim=True)
        logit_scale = self.model.logit_scale.exp()
        logits = logit_scale * features @ text_features.t()
        return logits

    def get_text_features_with_grad(self):
        self.model.eval()
        prompts, _, deep_compound_prompts_text, _ = self.model.prompt_learner()
        tokenized_prompts = self.model.tokenized_prompts
        text_features = self.model.text_encoder(prompts, tokenized_prompts, deep_compound_prompts_text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logit_scale = self.model.logit_scale.exp()
        return text_features, logit_scale

    def compute_text_jvp(self, h_c: torch.Tensor):
        from torch.func import jvp, functional_call as fc
        self.model.eval()
        pl = self.model.prompt_learner
        names, primals, tangents = [], [], []
        offset = 0
        for name, p in pl.named_parameters():
            if not p.requires_grad:
                continue
            n = p.numel()
            names.append(name)
            primals.append(p.detach())
            tangents.append(h_c[offset:offset + n].reshape(p.shape).to(p.dtype))
            offset += n

        te = self.model.text_encoder
        tp = self.model.tokenized_prompts

        def fn(*params):
            d = dict(zip(names, params))
            out = fc(pl, d, ())
            prompts, _, deep_text, _ = out
            tf = te(prompts, tp, deep_text)
            return tf / tf.norm(dim=-1, keepdim=True)

        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.MATH):
            _, V_c = jvp(fn, tuple(primals), tuple(tangents))
        return V_c.detach()
