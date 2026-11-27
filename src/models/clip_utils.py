import torch
import torch.nn as nn
from clip import clip
from typing import Sequence


def load_clip_to_cpu(backbone_name: str):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url, root="./models")
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model = clip.build_model(state_dict or model.state_dict())
    return model


class PromptTextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


@torch.no_grad()
def encode_zero_shot_text_features(
    clip_model,
    classnames: Sequence[str],
    prompt_template: str = "a photo of a {}.",
) -> torch.Tensor:
    """Encode fixed zero-shot class anchors with a selected prompt.

    The default keeps the generic CLIP prompt for callers without a
    dataset-specific template. CoDAL supplies the template associated with
    the configured dataset.
    """
    device = next(clip_model.parameters()).device
    dtype = clip_model.dtype
    prompts = [
        prompt_template.format(str(name).replace("_", " "))
        for name in classnames
    ]
    tokenized = torch.cat([clip.tokenize(prompt) for prompt in prompts]).to(device)
    x = clip_model.token_embedding(tokenized).type(dtype)
    x = x + clip_model.positional_embedding.type(dtype)
    x = x.permute(1, 0, 2)
    x = clip_model.transformer(x)
    x = x.permute(1, 0, 2)
    x = clip_model.ln_final(x).type(dtype)
    x = x[torch.arange(x.shape[0], device=device), tokenized.argmax(dim=-1)] @ clip_model.text_projection
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
