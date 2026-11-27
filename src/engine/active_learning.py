import os
import json
import time
import numbers
import copy
import torch
from typing import Any, Dict, List, Optional
from torch.utils.data import DataLoader, Subset

from src.config import (
    ConfigNode,
    coerce_to_int,
    coerce_to_float,
    coerce_to_str,
    config_core_fingerprint,
    derive_effective_config_name,
)
from src.logger import logger
from src.utils import set_global_seed, resolve_torch_device, log_experiment_start
from src.datasets.imagefolder import DatasetManager
from src.strategies import build_strategy, QueryContext
from src.models.coop import CoOpTrainer
from src.models.maple import MaPLeTrainer
from src.models.apt import APTTrainer


_TRAINER_REGISTRY = {
    "coop": CoOpTrainer,
    "maple": MaPLeTrainer,
    "apt": APTTrainer,
}


def _build_trainer(cfg, classnames, device):
    method = coerce_to_str(cfg.get("model", ConfigNode()).get("method", "coop"), "coop").lower()
    cls = _TRAINER_REGISTRY.get(method)
    if cls is None:
        raise ValueError(f"Unknown model method '{method}'. Available: {list(_TRAINER_REGISTRY)}")
    return cls(cfg, classnames, device=str(device))


class ActiveLearningEngine:
    def __init__(self, cfg):
        if not isinstance(cfg, ConfigNode):
            cfg = ConfigNode(cfg)
        self.cfg = cfg

        data_cfg = cfg.get("data", ConfigNode())
        training_cfg = cfg.get("training", ConfigNode())
        al_cfg = cfg.get("active_learning", ConfigNode())
        logging_cfg = cfg.get("logging", ConfigNode())
        checkpoint_cfg = cfg.get("checkpoint", ConfigNode())

        self.seed = coerce_to_int(data_cfg.get("seed", 1), 1)
        self.device = resolve_torch_device(training_cfg.get("device", "cuda:0"), key="training.device")
        self.batch_size = coerce_to_int(training_cfg.get("batch_size", 32), 32)
        self.epochs = coerce_to_int(training_cfg.get("epochs", 2), 2)
        self.num_workers = coerce_to_int(data_cfg.get("num_workers", 4), 4)

        self.num_rounds = coerce_to_int(al_cfg.get("num_rounds", 6), 6)
        self.budget_ratio = coerce_to_float(al_cfg.get("budget_per_round", 0.01), 0.01)
        self.budget_mode = coerce_to_str(
            al_cfg.get("budget_per_round_mode", "ratio"),
            "ratio",
        ).lower()
        if self.budget_mode not in ("ratio", "num_classes"):
            raise ValueError(
                "active_learning.budget_per_round_mode must be 'ratio' or "
                "'num_classes'."
            )
        self.reinit_each_round = bool(al_cfg.get("reinit_each_round", True))
        self.strategy_name = coerce_to_str(al_cfg.get("strategy", "random"), "random")
        self.log_interval = max(1, coerce_to_int(logging_cfg.get("interval", 1), 1))

        self.dataset_name = coerce_to_str(data_cfg.get("dataset_name", ""), "")
        self.core_config_fingerprint = config_core_fingerprint(cfg)
        self.config_name = derive_effective_config_name(cfg)

        base_output = coerce_to_str(logging_cfg.get("output_dir", "outputs"), "outputs")
        self.run_dir = os.path.join(
            base_output, self.config_name, self.dataset_name, f"seed_{self.seed}"
        )

        checkpoint_enabled = bool(checkpoint_cfg.get("enabled", True))
        cache_base = coerce_to_str(checkpoint_cfg.get("cache_dir", "checkpoints"), "checkpoints")
        self.cache_dir = os.path.join(
            cache_base, self.config_name, self.dataset_name, f"seed_{self.seed}"
        ) if checkpoint_enabled else None

        self.strategy = build_strategy(self.strategy_name, cfg)
        self.dataset_manager = DatasetManager(cfg)

        self.labeled_indices: List[int] = []
        self.unlabeled_indices: List[int] = []
        self.round_results: List[Dict[str, Any]] = []
        self._trainer = None

    def _prepare_dirs(self):
        os.makedirs(self.run_dir, exist_ok=True)
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

    def _checkpoint_path(self, round_idx: int) -> str:
        return os.path.join(self.cache_dir, f"round_{round_idx:03d}.pt")

    def _checkpoint_metadata(self) -> Dict[str, Any]:
        model_method = coerce_to_str(
            self.cfg.get("model", ConfigNode()).get("method", "coop"),
            "coop",
        ).lower()
        return {
            "config_name": self.config_name,
            "strategy_name": self.strategy_name,
            "model_method": model_method,
            "dataset_name": self.dataset_name,
            "seed": self.seed,
            "num_rounds": self.num_rounds,
            "budget_ratio": self.budget_ratio,
            "core_config_fingerprint": self.core_config_fingerprint,
        }

    def _checkpoint_matches_current(self, ckpt: Dict[str, Any], path: str = "") -> bool:
        metadata = ckpt.get("metadata")
        if metadata is None:
            logger.info(f"Ignoring legacy checkpoint without metadata: {path}")
            return False

        expected = self._checkpoint_metadata()
        for key, expected_value in expected.items():
            actual_value = metadata.get(key)
            if actual_value != expected_value:
                logger.info(
                    "Ignoring incompatible checkpoint"
                    f"{f' {path}' if path else ''}: "
                    f"{key}={actual_value!r}, expected {expected_value!r}"
                )
                return False
        return True

    def _save_checkpoint(self, round_idx: int):
        if not self.cache_dir or self._trainer is None:
            return
        state = {
            "metadata": self._checkpoint_metadata(),
            "round_idx": round_idx,
            "model_state": self._trainer.get_checkpoint_state(),
            "optimizer_state": self._trainer.optimizer.state_dict() if self._trainer.optimizer else None,
            "scheduler_state": self._trainer.scheduler.state_dict() if self._trainer.scheduler else None,
            "labeled_indices": self.labeled_indices,
            "unlabeled_indices": self.unlabeled_indices,
            "round_results": self.round_results,
        }
        torch.save(state, self._checkpoint_path(round_idx))

    def _load_checkpoint(self, round_idx: int) -> Optional[Dict]:
        if not self.cache_dir:
            return None
        path = self._checkpoint_path(round_idx)
        if not os.path.exists(path):
            return None
        ckpt = torch.load(path, map_location="cpu")
        if not self._checkpoint_matches_current(ckpt, path):
            return None
        return ckpt

    def _find_last_completed_round(self) -> int:
        if not self.cache_dir:
            return -1
        for r in range(self.num_rounds - 1, -1, -1):
            if self._load_checkpoint(r) is not None:
                return r
        return -1

    def _resume_from_checkpoint(self, round_idx: int) -> bool:
        ckpt = self._load_checkpoint(round_idx)
        if ckpt is None:
            return False
        if self._trainer is not None:
            self._trainer.load_checkpoint_state(ckpt["model_state"])
            if self._trainer.optimizer and ckpt.get("optimizer_state"):
                self._trainer.optimizer.load_state_dict(ckpt["optimizer_state"])
            if self._trainer.scheduler and ckpt.get("scheduler_state"):
                self._trainer.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.labeled_indices = ckpt["labeled_indices"]
        self.unlabeled_indices = ckpt["unlabeled_indices"]
        self.round_results = ckpt["round_results"]
        logger.info(f"Resumed from checkpoint: round {round_idx}")
        return True

    def _init_trainer(self, classnames):
        self._trainer = _build_trainer(self.cfg, classnames, self.device)

    def _reinit_trainer(self, classnames):
        self._trainer = _build_trainer(self.cfg, classnames, self.device)

    def _train_round(self, round_idx: int, classnames):
        train_dataset = self.dataset_manager.train_dataset
        test_loader = self.dataset_manager.build_test_loader(batch_size=self.batch_size)

        if self.reinit_each_round:
            self._reinit_trainer(classnames)

        round_dir = os.path.join(self.run_dir, f"round_{round_idx:03d}")
        os.makedirs(round_dir, exist_ok=True)

        train_subset = Subset(train_dataset, list(self.labeled_indices))
        train_loader = DataLoader(
            train_subset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

        # Evaluate after every epoch, retain the best epoch, and restore that
        # model before saving the round checkpoint/result.
        pre_train_metrics = {}
        best_acc = float("-inf")
        best_metrics = {}
        best_model_state = None
        best_optimizer_state = None
        best_scheduler_state = None

        for epoch_idx in range(1, self.epochs + 1):
            epoch_start = time.time()
            self._trainer.model.train()
            running_loss = 0.0
            running_acc = 0.0
            steps = 0

            for batch in train_loader:
                result = self._trainer.train_step(batch)
                running_loss += result["loss"]
                running_acc += result["accuracy"]
                steps += 1

            avg_loss = running_loss / max(1, steps)
            avg_acc = running_acc / max(1, steps)

            epoch_metrics = self._trainer.evaluate(test_loader)
            final_metrics = dict(epoch_metrics)
            eval_acc = epoch_metrics.get("accuracy", 0.0)
            eval_mca = epoch_metrics.get("mca", 0.0)
            eval_f1_macro = epoch_metrics.get("f1_macro", 0.0)
            epoch_elapsed = time.time() - epoch_start

            if eval_acc > best_acc:
                best_acc = eval_acc
                best_metrics = dict(epoch_metrics)
                best_model_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self._trainer.model.state_dict().items()
                }
                best_optimizer_state = (
                    copy.deepcopy(self._trainer.optimizer.state_dict())
                    if self._trainer.optimizer is not None else None
                )
                best_scheduler_state = (
                    copy.deepcopy(self._trainer.scheduler.state_dict())
                    if self._trainer.scheduler is not None else None
                )

            should_log = (epoch_idx % self.log_interval == 0) or (epoch_idx == self.epochs)
            if should_log:
                logger.info(
                    f"Round {round_idx} | Ep {epoch_idx}/{self.epochs} "
                    f"loss={avg_loss:.4f} train={avg_acc:.2f}% "
                    f"test={eval_acc:.2f}% mca={eval_mca:.2f}% "
                    f"f1m={eval_f1_macro:.4f} "
                    f"epoch_time={epoch_elapsed:.2f}s"
                )

            if self._trainer.scheduler is not None:
                self._trainer.scheduler.step()

        if best_model_state is None:
            best_metrics = self._trainer.evaluate(test_loader)
            best_acc = best_metrics.get("accuracy", 0.0)
        else:
            self._trainer.model.load_state_dict(best_model_state)
            if self._trainer.optimizer is not None and best_optimizer_state is not None:
                self._trainer.optimizer.load_state_dict(best_optimizer_state)
            if self._trainer.scheduler is not None and best_scheduler_state is not None:
                self._trainer.scheduler.load_state_dict(best_scheduler_state)
        final_metrics = best_metrics
        final_acc = best_acc
        logger.info(
            f"Round {round_idx} | best test={final_acc:.2f}% "
            f"mca={final_metrics.get('mca', 0.0):.2f}% "
            f"f1m={final_metrics.get('f1_macro', 0.0):.4f}"
        )
        return final_acc, final_metrics, pre_train_metrics

    def _select_for_labeling(self, ctx: QueryContext):
        return list(self.strategy.query(ctx))

    def run(self):
        set_global_seed(self.seed)
        self._prepare_dirs()

        train_dataset = self.dataset_manager.train_dataset
        classnames = self.dataset_manager.classnames
        all_train_indices = self.dataset_manager.get_all_train_indices()
        total_train = len(all_train_indices)
        if self.budget_mode == "num_classes":
            budget = min(total_train, len(classnames))
        else:
            budget = max(1, int(total_train * self.budget_ratio))
        budget_per_round_pct = 100.0 * budget / max(1, total_train)

        log_experiment_start(
            method=coerce_to_str(self.cfg.get("model", ConfigNode()).get("method", "coop"), "coop"),
            strategy=self.strategy_name,
            dataset=self.dataset_name,
            seed=self.seed,
        )
        logger.info(f"Total train: {total_train} | Budget/round: {budget} | Rounds: {self.num_rounds}")

        last_done = self._find_last_completed_round()

        if last_done >= 0:
            self._init_trainer(classnames)
            self._resume_from_checkpoint(last_done)
            start_round = last_done + 1
            logger.info(f"Resuming from round {start_round}")
        else:
            self.unlabeled_indices = list(all_train_indices)
            self.labeled_indices = []
            self._init_trainer(classnames)
            start_round = 0

        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(self.cfg.to_dict(), f, indent=2)

        last_round_metrics: Dict[str, float] = {}

        for round_idx in range(start_round, self.num_rounds):
            logger.section(f"AL Round {round_idx + 1}/{self.num_rounds}", "round")
            t_start = time.time()

            ctx = QueryContext(
                trainer=self._trainer,
                train_dataset=train_dataset,
                labeled_indices=list(self.labeled_indices),
                unlabeled_indices=list(self.unlabeled_indices),
                budget=budget,
                device=self.device,
                cfg=self.cfg,
            )
            ctx.round_idx = round_idx

            query_start = time.time()
            selected = self._select_for_labeling(ctx)
            query_elapsed = time.time() - query_start
            selected_set = set(selected)

            self.labeled_indices = self.labeled_indices + selected
            self.unlabeled_indices = [i for i in self.unlabeled_indices if i not in selected_set]

            logger.info(
                f"Selected {len(selected)} samples | "
                f"Labeled: {len(self.labeled_indices)} | "
                f"Unlabeled: {len(self.unlabeled_indices)}"
            )

            labeled_targets = torch.tensor(
                [train_dataset[index][1] for index in self.labeled_indices],
                dtype=torch.long,
            )
            labeled_counts = torch.bincount(
                labeled_targets,
                minlength=len(classnames),
            ).float()
            class_count_variance = float(labeled_counts.var(unbiased=False).item())

            best_acc, final_metrics, _ = self._train_round(round_idx, classnames)
            scalar_metrics = {
                k: float(v)
                for k, v in final_metrics.items()
                if isinstance(v, numbers.Real) and not isinstance(v, bool)
            }
            last_round_metrics = dict(scalar_metrics)

            elapsed = time.time() - t_start
            round_result = {
                "round": round_idx,
                "num_labeled": len(self.labeled_indices),
                "budget_pct": 100.0 * len(self.labeled_indices) / max(1, total_train),
                "best_test_accuracy": best_acc,
                "selected_indices": selected,
                "query_elapsed_seconds": query_elapsed,
                "labeled_class_count_variance": class_count_variance,
                "elapsed_seconds": elapsed,
            }
            acquisition_stats = getattr(self.strategy, "last_query_stats", None)
            if isinstance(acquisition_stats, dict) and acquisition_stats:
                round_result["acquisition_stats"] = acquisition_stats
            round_result.update(scalar_metrics)
            self.round_results.append(round_result)

            round_dir = os.path.join(self.run_dir, f"round_{round_idx:03d}")
            with open(os.path.join(round_dir, "metrics.json"), "w") as f:
                json.dump({**round_result, **{k: v for k, v in final_metrics.items() if not isinstance(v, list)}}, f, indent=2)

            logger.info(f"Round {round_idx} done | best_acc={best_acc:.2f}% | {elapsed:.1f}s")

            self._save_checkpoint(round_idx)

        summary = {
            "config_name": self.config_name,
            "core_config_fingerprint": self.core_config_fingerprint,
            "dataset": self.dataset_name,
            "strategy": self.strategy_name,
            "seed": self.seed,
            "num_rounds": self.num_rounds,
            "budget_per_round_pct": budget_per_round_pct,
            "final_metrics": last_round_metrics,
            "rounds": [
                {
                    "round": r["round"],
                    "budget_pct": r["budget_pct"],
                    "best_test_accuracy": r["best_test_accuracy"],
                    "num_labeled": r["num_labeled"],
                }
                for r in self.round_results
            ],
        }
        with open(os.path.join(self.run_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        if self.round_results:
            baseline_name = coerce_to_str(
                self.cfg.get("model", ConfigNode()).get("method", "coop"),
                "coop",
            )
            al_strategy_name = self.strategy_name

            metric_order = [
                "accuracy",
                "mca",
                "error_rate",
                "f1_macro",
                "f1_micro",
                "f1_weighted",
                "precision_macro",
                "precision_micro",
                "precision_weighted",
                "recall_macro",
                "recall_micro",
                "recall_weighted",
                "mcc",
                "kappa",
            ]
            metric_labels = {
                "accuracy": "Acc",
                "mca": "MCA",
                "error_rate": "Err",
                "f1_macro": "F1-Mac",
                "f1_micro": "F1-Mic",
                "f1_weighted": "F1-Wei",
                "precision_macro": "P-Mac",
                "precision_micro": "P-Mic",
                "precision_weighted": "P-Wei",
                "recall_macro": "R-Mac",
                "recall_micro": "R-Mic",
                "recall_weighted": "R-Wei",
                "mcc": "MCC",
                "kappa": "Kappa",
            }
            percent_metrics = {"accuracy", "mca", "error_rate"}
            int_metrics = set()
            metric_keys = [k for k in metric_order if any(k in rr for rr in self.round_results)]

            table_rows = []
            for round_result in self.round_results:
                row = {
                    "Round": str(int(round_result["round"]) + 1),
                    "Budget": f"{float(round_result['budget_pct']):.2f}%",
                    "Labeled": str(int(round_result["num_labeled"])),
                }
                for key in metric_keys:
                    value = round_result.get(key)
                    if value is None:
                        row[metric_labels[key]] = "--"
                    elif key in percent_metrics:
                        row[metric_labels[key]] = f"{float(value):.2f}%"
                    elif key in int_metrics:
                        row[metric_labels[key]] = str(int(value))
                    else:
                        row[metric_labels[key]] = f"{float(value):.4f}"
                table_rows.append(row)

            table_columns = ["Round", "Budget", "Labeled"] + [metric_labels[k] for k in metric_keys]
            logger.comparison_table(
                rows=table_rows,
                columns=table_columns,
                title=(
                    f"Round x Metrics | Dataset name: {self.dataset_name} | "
                    f"Baseline: {baseline_name} | AL strategy: {al_strategy_name}"
                ),
            )

        logger.success(f"Experiment complete. Results at {self.run_dir}")
