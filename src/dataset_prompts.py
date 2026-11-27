import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

DEFAULT_DATASET_PROMPT = "a photo of a {}."
DATASET_PROMPTS_PATH = Path(__file__).resolve().parents[1] / "configs" / "_datasets.json"


@lru_cache(maxsize=1)
def load_dataset_prompts(path: Optional[str] = None) -> Dict[str, str]:
    prompts_path = Path(path) if path else DATASET_PROMPTS_PATH
    with prompts_path.open("r") as f:
        prompts = json.load(f)

    if not isinstance(prompts, dict):
        raise ValueError(f"Dataset prompts config must be a mapping: {prompts_path}")

    invalid = [
        name
        for name, prompt in prompts.items()
        if not isinstance(name, str) or not isinstance(prompt, str)
    ]
    if invalid:
        raise ValueError(f"Dataset prompts must map string names to string prompts: {prompts_path}")

    return prompts


def get_dataset_prompt(dataset_name: str, default: str = DEFAULT_DATASET_PROMPT) -> str:
    return load_dataset_prompts().get(dataset_name, default)
