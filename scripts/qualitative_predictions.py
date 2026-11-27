"""Export test-set predictions of zero-shot CLIP and archived prompt learners.

For each (dataset, method) pair, the archived run config is used to rebuild
the trainer, the saved prompt state of the requested round is loaded, and
top-1 predictions/confidences on the test split are written to JSON.  No
training is performed.

Example:
    python scripts/qualitative_predictions.py \
        --dataset-root /data/DTD --run CoDAL outputs/.../DTD/seed_1 checkpoints/.../DTD/seed_1 \
        --run CEC ... --round 4 --out qual_dtd.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ConfigNode  # noqa: E402
from src.datasets.imagefolder import DatasetManager  # noqa: E402
from src.engine.active_learning import _build_trainer  # noqa: E402


def load_cfg(run_dir: str, dataset_root: str) -> ConfigNode:
    cfg = ConfigNode(json.loads(Path(run_dir, "config.json").read_text()))
    cfg.data.root = dataset_root
    cfg.data.num_workers = 8
    return cfg


def top1(logits: torch.Tensor) -> tuple[list[int], list[float]]:
    probs = F.softmax(logits.float(), dim=-1)
    conf, pred = probs.max(dim=-1)
    return pred.tolist(), conf.tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--run", nargs=3, action="append", metavar=("NAME", "RUN_DIR", "CKPT_DIR"), required=True)
    parser.add_argument("--round", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    result: dict = {"round": args.round, "methods": {}}
    for index, (name, run_dir, ckpt_dir) in enumerate(args.run):
        cfg = load_cfg(run_dir, args.dataset_root)
        manager = DatasetManager(cfg)
        test = manager.test_dataset
        classnames = manager.classnames
        indices = list(range(len(test)))
        trainer = _build_trainer(cfg, classnames, device)

        if index == 0:
            result["classnames"] = classnames
            result["labels"] = [label for _, label in test.samples]
            result["paths"] = [os.path.relpath(path, args.dataset_root) for path, _ in test.samples]
            pred, conf = top1(trainer.extract_zero_shot_logits(test, indices))
            result["methods"]["Zero-shot"] = {"pred": pred, "conf": conf}

        ckpt = torch.load(Path(ckpt_dir, f"round_{args.round:03d}.pt"), map_location="cpu", weights_only=False)
        if not trainer.load_checkpoint_state(ckpt["model_state"]):
            raise SystemExit(f"Could not load prompt state for {name}")
        pred, conf = top1(trainer.extract_logits(test, indices))
        result["methods"][name] = {"pred": pred, "conf": conf, "num_labeled": len(ckpt["labeled_indices"])}
        accuracy = 100.0 * sum(p == y for p, y in zip(pred, result["labels"])) / len(pred)
        archived = ckpt["round_results"][args.round].get("best_test_accuracy")
        print(f"{name}: test accuracy {accuracy:.2f}% (archived {archived})", flush=True)

    Path(args.out).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
