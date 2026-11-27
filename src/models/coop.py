import torch
import torch.nn as nn
import torch.nn.functional as F
from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from typing import List

from src.config import ConfigNode, coerce_to_int, coerce_to_str
from src.logger import logger
from src.utils import format_params
from src.models.clip_utils import (
    encode_zero_shot_text_features,
    load_clip_to_cpu,
    PromptTextEncoder,
)
from src.engine.trainer import BaseTrainer

_tokenizer = _Tokenizer()


class PromptLearner(nn.Module):
    def __init__(self, cfg, classnames: List[str], clip_model):
        super().__init__()
        if not isinstance(cfg, ConfigNode):
            cfg = ConfigNode(cfg)
        model_cfg = cfg.get("model", ConfigNode())

        n_cls = len(classnames)
        n_ctx = coerce_to_int(model_cfg.get("n_ctx", 16), 16)
        ctx_init = coerce_to_str(model_cfg.get("ctx_init", ""), "")
        csc = bool(model_cfg.get("csc", False))
        class_token_position = coerce_to_str(model_cfg.get("class_token_position", "end"), "end")

        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]

        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            if csc:
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        self.ctx = nn.Parameter(ctx_vectors)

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
        self.class_token_position = class_token_position

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            prompts = torch.cat([prefix, ctx, suffix], dim=1)

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i: i + 1, :, :]
                class_i = suffix[i: i + 1, :name_len, :]
                suffix_i = suffix[i: i + 1, name_len:, :]
                ctx_i_half1 = ctx[i: i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i: i + 1, half_n_ctx:, :]
                prompt = torch.cat([prefix_i, ctx_i_half1, class_i, ctx_i_half2, suffix_i], dim=1)
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i: i + 1, :, :]
                class_i = suffix[i: i + 1, :name_len, :]
                suffix_i = suffix[i: i + 1, name_len:, :]
                ctx_i = ctx[i: i + 1, :, :]
                prompt = torch.cat([prefix_i, class_i, ctx_i, suffix_i], dim=1)
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError(f"Unknown class_token_position: {self.class_token_position}")

        return prompts


class CoOpCLIP(nn.Module):
    def __init__(self, cfg, classnames: List[str], clip_model):
        super().__init__()
        # Keep the raw frozen CLIP available to the acquisition reference
        # without registering a second copy of its parameters in state_dict.
        object.__setattr__(self, "_clip_model", clip_model)
        self.prompt_learner = PromptLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        # The token embedding is needed for the fixed zero-shot text reference
        # and must be registered so model.to(device) moves it.
        self.token_embedding = clip_model.token_embedding
        self.image_encoder = clip_model.visual
        self.text_encoder = PromptTextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()
        return logits

    def encode_image(self, image):
        features = self.image_encoder(image.type(self.dtype))
        return features / features.norm(dim=-1, keepdim=True)


class CoOpTrainer(BaseTrainer):
    DEFAULT_LR = 0.002
    USE_CACHED_FEATURE_LOGITS = True

    def _build_model(self):
        backbone_name = coerce_to_str(self.model_cfg.get("backbone", "ViT-B/16"), "ViT-B/16")
        logger.info(f"Loading CLIP (backbone: {backbone_name})")

        clip_model = load_clip_to_cpu(backbone_name)

        precision = coerce_to_str(self.training_cfg.get("precision", "fp32"), "fp32")
        if precision in ("fp32", "amp"):
            clip_model.float()

        self.model = CoOpCLIP(self.cfg, self.classnames, clip_model)

        for name, param in self.model.named_parameters():
            if "prompt_learner" not in name:
                param.requires_grad_(False)

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        n_ctx = coerce_to_int(self.model_cfg.get("n_ctx", 16), 16)
        csc = bool(self.model_cfg.get("csc", False))
        logger.info(f"CoOp: n_ctx={n_ctx}, csc={csc}")
        logger.info(f"Params: {format_params(trainable_params)} trainable / {format_params(total_params)} total")

        self.model.to(self.device)
        self.initial_model_state = {k: v.clone() for k, v in self.model.state_dict().items()}

    def forward_from_features(self, features: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            features = features.to(self.device).to(self.model.dtype)
            prompts = self.model.prompt_learner()
            tokenized_prompts = self.model.tokenized_prompts
            text_features = self.model.text_encoder(prompts, tokenized_prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            features = features / features.norm(dim=-1, keepdim=True)
            logit_scale = self.model.logit_scale.exp()
            logits = logit_scale * features @ text_features.t()
        return logits

    def forward_zero_shot(self, images: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        clip_model = self.model._clip_model
        images = images.to(self.device).to(self.model.dtype)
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
        features = features.to(self.device).to(self.model.dtype)
        if detach_features:
            features = features.detach()
        prompts = self.model.prompt_learner()
        tokenized_prompts = self.model.tokenized_prompts
        text_features = self.model.text_encoder(prompts, tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        features = features / features.norm(dim=-1, keepdim=True)
        logit_scale = self.model.logit_scale.exp()
        logits = logit_scale * features @ text_features.t()
        return logits

    def get_text_features_with_grad(self):
        self.model.eval()
        prompts = self.model.prompt_learner()
        tokenized_prompts = self.model.tokenized_prompts
        text_features = self.model.text_encoder(prompts, tokenized_prompts)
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
            prompts = fc(pl, d, ())
            tf = te(prompts, tp)
            return tf / tf.norm(dim=-1, keepdim=True)

        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.MATH):
            _, V_c = jvp(fn, tuple(primals), tuple(tangents))
        return V_c.detach()
