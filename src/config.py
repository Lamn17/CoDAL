import copy
import hashlib
import json
import os
import yaml
import argparse
from typing import Any, Dict, Optional, Sequence, Tuple


class ConfigNode(dict):
    def __init__(self, initial: Optional[Dict[str, Any]] = None):
        super().__init__()
        if initial:
            self.update(initial)

    def _convert(self, value: Any) -> Any:
        if isinstance(value, dict) and not isinstance(value, ConfigNode):
            return ConfigNode(value)
        if isinstance(value, list):
            return [self._convert(item) for item in value]
        return value

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(f"Config key '{item}' not found") from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = self._convert(value)

    def update(self, *args, **kwargs) -> None:
        for key, value in dict(*args, **kwargs).items():
            super().__setitem__(key, self._convert(value))

    def copy(self) -> "ConfigNode":
        return ConfigNode(self.to_dict())

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in self.items():
            if isinstance(value, ConfigNode):
                result[key] = value.to_dict()
            elif isinstance(value, list):
                result[key] = [item.to_dict() if isinstance(item, ConfigNode) else item for item in value]
            else:
                result[key] = value
        return result


def load_config_file(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Configuration root must be a mapping.")
    return data


def derive_config_name(path: str) -> str:
    abs_path = os.path.abspath(path)
    stem = os.path.splitext(os.path.basename(abs_path))[0]
    parent = os.path.basename(os.path.dirname(abs_path))
    grandparent = os.path.basename(os.path.dirname(os.path.dirname(abs_path)))
    if grandparent == "configs":
        return f"{stem}_{parent}"
    if grandparent == "configs_reranker":
        return f"{stem}_{parent}_reranker"
    return stem


CONFIG_CORE_FINGERPRINT_IGNORED_PATHS: Tuple[Tuple[str, ...], ...] = (
    ("_config_name",),
    ("logging",),
    ("checkpoint",),
    ("data", "root"),
    ("data", "dataset_name"),
    ("data", "seed"),
    ("data", "num_workers"),
    ("training", "device"),
)


_SKIP_CONFIG_VALUE = object()


def _normalize_config_for_fingerprint(
    value: Any,
    path: Tuple[str, ...] = (),
    ignored_paths: Sequence[Tuple[str, ...]] = CONFIG_CORE_FINGERPRINT_IGNORED_PATHS,
):
    if path in ignored_paths:
        return _SKIP_CONFIG_VALUE
    if isinstance(value, ConfigNode):
        value = value.to_dict()
    if isinstance(value, dict):
        normalized = {}
        for key in sorted(value):
            child = _normalize_config_for_fingerprint(
                value[key],
                path + (str(key),),
                ignored_paths,
            )
            if child is not _SKIP_CONFIG_VALUE:
                normalized[str(key)] = child
        return normalized
    if isinstance(value, (list, tuple)):
        return [
            _normalize_config_for_fingerprint(item, path, ignored_paths)
            for item in value
        ]
    return value


def config_core_dict(config: Dict[str, Any]) -> Dict[str, Any]:
    core = _normalize_config_for_fingerprint(config)
    return core if isinstance(core, dict) else {}


def config_core_fingerprint(config: Dict[str, Any], length: int = 12) -> str:
    encoded = json.dumps(
        config_core_dict(config),
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:length]


def derive_effective_config_name(config: Dict[str, Any]) -> str:
    if isinstance(config, ConfigNode):
        plain_config = config.to_dict()
    else:
        plain_config = config

    raw_config_name = os.path.splitext(os.path.basename(
        coerce_to_str(plain_config.get("_config_name", "experiment"), "experiment")
    ))[0]
    config_name = raw_config_name

    reranker_cfg = plain_config.get("reranker", {})
    reranker_value = reranker_cfg.get("name") if isinstance(reranker_cfg, dict) else None
    if reranker_value is not None:
        reranker_name = coerce_to_str(reranker_value, "", "reranker.name").strip().lower()
        if reranker_name and reranker_name not in ("none", "null") and reranker_name not in config_name:
            config_name = f"{config_name}_{reranker_name}"

    return f"{config_name}_cfg_{config_core_fingerprint(plain_config)}"


def get_config_value(config, path: str, default=None):
    current = config
    for key in path.split("."):
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def deep_merge_dicts(target: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_merge_dicts(target[key], value)
        else:
            target[key] = copy.deepcopy(value)
    return target


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge_configs(base[key], value)
        else:
            base[key] = value
    return base


def set_nested_value(config: Dict[str, Any], keys, value) -> None:
    current = config
    for key in keys[:-1]:
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        current = current[key]
    current[keys[-1]] = value


def coerce_to_str(value, default, key=None) -> str:
    if value is None:
        return str(default)
    if isinstance(value, (list, dict)):
        raise ValueError(f"Config value for {key or 'unknown'} must be a string.")
    return str(value)


def coerce_to_int(value, default, key=None) -> int:
    if value is None:
        return int(default)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                return int(float(value))
            except ValueError as exc:
                raise ValueError(f"Config value for {key or 'unknown'} must be numeric.") from exc
    raise ValueError(f"Config value for {key or 'unknown'} must be numeric.")


def coerce_to_float(value, default, key=None) -> float:
    if value is None:
        return float(default)
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f"Config value for {key or 'unknown'} must be a float.") from exc
    raise ValueError(f"Config value for {key or 'unknown'} must be a float.")


def infer_override_value(raw: str):
    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("none", "null"):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def parse_override_arguments(tokens) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if not token.startswith("--"):
            i += 1
            continue
        key_token = token[2:]
        if "=" in key_token:
            key_part, raw_value = key_token.split("=", 1)
            value = infer_override_value(raw_value)
        else:
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                value = infer_override_value(tokens[i + 1])
                i += 1
            else:
                value = True
            key_part = key_token
        if not key_part:
            i += 1
            continue
        keys = key_part.split(".")
        set_nested_value(overrides, keys, value)
        i += 1
    return overrides


DEFAULT_ARG_SCHEMA = {
    "config": {"type": str, "required": True, "help": "Path to YAML config file"},
    "debug": {"type": bool, "help": "Enable debug logging", "default": False},
    "disable_coloring": {"type": bool, "help": "Disable colored output", "default": True},
    "interval": {
        "type": int,
        "help": "Log metrics every N epochs",
        "default": None,
        "config_path": "logging.interval",
    },
}


def create_argument_parser(description: str, arg_schema: Dict) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    for arg_name, spec in arg_schema.items():
        kwargs = {"help": spec["help"]}
        if "action" in spec:
            kwargs["action"] = spec["action"]
        else:
            kwargs["type"] = spec["type"]
        if spec.get("required"):
            kwargs["required"] = True
        else:
            kwargs["default"] = spec.get("default")
        parser.add_argument(f"--{arg_name}", **kwargs)
    return parser


def process_parsed_args(parsed_args, arg_schema: Dict, overrides: Dict) -> Dict:
    for arg_name, spec in arg_schema.items():
        value = getattr(parsed_args, arg_name)
        if value is not None and "config_path" in spec:
            keys = spec["config_path"].split(".")
            set_nested_value(overrides, keys, value)
    return overrides
