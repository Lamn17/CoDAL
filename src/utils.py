import random
import numpy as np
import torch
from typing import Dict, List, Sequence

from src.config import coerce_to_str, get_config_value
from src.logger import logger


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_torch_device(value, default: str = "cuda:0", key: str = None) -> torch.device:
    raw = coerce_to_str(value, default, key=key).strip() if value is not None else str(default)
    lowered = raw.lower()
    if lowered in {"cuda", "gpu"}:
        normalized = "cuda:0"
    elif lowered.isdigit():
        normalized = f"cuda:{int(lowered)}"
    elif lowered.startswith("gpu:"):
        idx = lowered.split(":", 1)[1].strip()
        normalized = f"cuda:{int(idx)}" if idx.isdigit() else lowered
    elif lowered.startswith("cuda:"):
        idx = lowered.split(":", 1)[1].strip()
        normalized = f"cuda:{int(idx)}" if idx.isdigit() else lowered
    else:
        normalized = lowered

    if normalized.startswith("cuda") and not torch.cuda.is_available():
        if value is not None:
            logger.warning(f"CUDA device '{normalized}' requested but CUDA unavailable; falling back to CPU.")
        normalized = "cpu"
    try:
        return torch.device(normalized)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Invalid device value for {key or 'device'}: {value!r}") from exc


def format_params(num: int) -> str:
    if num >= 1e9:
        return f"{num/1e9:.2f}B"
    elif num >= 1e6:
        return f"{num/1e6:.2f}M"
    elif num >= 1e3:
        return f"{num/1e3:.2f}K"
    return str(num)


def compute_metrics(true_labels: Sequence[int], predictions: Sequence[int]) -> Dict[str, float]:
    if not true_labels or not predictions:
        return {}
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        f1_score,
        matthews_corrcoef,
        precision_score,
        recall_score,
    )
    y_true = np.array(true_labels)
    y_pred = np.array(predictions)
    accuracy = accuracy_score(y_true, y_pred)
    mca = balanced_accuracy_score(y_true, y_pred)
    return {
        "accuracy": float(accuracy * 100),
        "mca": float(mca * 100),
        "error_rate": float((1.0 - accuracy) * 100),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_micro": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_micro": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "num_samples": float(len(y_true)),
        "num_classes_observed": float(len(np.unique(y_true))),
    }


def log_experiment_start(method: str, strategy: str, dataset: str, seed: int) -> None:
    logger.info(f"{'='*60}")
    logger.info(f"Method:   {method}")
    logger.info(f"Strategy: {strategy}")
    logger.info(f"Dataset:  {dataset}")
    logger.info(f"Seed:     {seed}")
    logger.info(f"{'='*60}")


def log_experiment_metrics(metrics: Dict[str, float]) -> None:
    percent_metrics = {"accuracy", "mca", "error_rate"}
    metric_labels = [
        ("accuracy", "Accuracy"),
        ("mca", "MCA"),
        ("error_rate", "Error"),
        ("f1_macro", "F1 Mac"),
        ("f1_micro", "F1 Mic"),
        ("f1_weighted", "F1 Wei"),
        ("precision_macro", "P Mac"),
        ("precision_micro", "P Mic"),
        ("precision_weighted", "P Wei"),
        ("recall_macro", "R Mac"),
        ("recall_micro", "R Mic"),
        ("recall_weighted", "R Wei"),
        ("mcc", "MCC"),
        ("kappa", "Kappa"),
        ("num_samples", "N"),
        ("num_classes_observed", "ClsObs"),
    ]

    logger.info(f"{'='*60}")
    for key, label in metric_labels:
        if key not in metrics:
            continue
        value = metrics[key]
        if key in percent_metrics:
            logger.info(f"  {label:7}: {float(value):.2f}%")
        elif key in {"num_samples", "num_classes_observed"}:
            logger.info(f"  {label:7}: {int(value)}")
        else:
            logger.info(f"  {label:7}: {float(value):.4f}")
    logger.info(f"{'='*60}")
