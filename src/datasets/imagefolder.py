import os
from typing import List, Optional

import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from src.config import ConfigNode, coerce_to_int, get_config_value


class DatasetManager:
    def __init__(self, cfg):
        if not isinstance(cfg, ConfigNode):
            cfg = ConfigNode(cfg)
        self.cfg = cfg
        data_cfg = cfg.get("data", ConfigNode())

        self.dataset_root = str(data_cfg.get("root", ""))
        self.dataset_name = str(data_cfg.get("dataset_name", ""))
        self.num_workers = coerce_to_int(data_cfg.get("num_workers", 4), 4)

        clip_mean = get_config_value(data_cfg, "clip_mean", [0.48145466, 0.4578275, 0.40821073])
        clip_std = get_config_value(data_cfg, "clip_std", [0.26862954, 0.26130258, 0.27577711])

        self._transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=clip_mean, std=clip_std),
        ])

        self._train_dataset: Optional[ImageFolder] = None
        self._test_dataset: Optional[ImageFolder] = None

    def _load_split(self, split: str) -> ImageFolder:
        split_path = os.path.join(self.dataset_root, split)
        if not os.path.isdir(split_path):
            raise RuntimeError(f"Split directory not found: {split_path}")
        return ImageFolder(split_path, transform=self._transform)

    @property
    def train_dataset(self) -> ImageFolder:
        if self._train_dataset is None:
            self._train_dataset = self._load_split("train")
        return self._train_dataset

    @property
    def test_dataset(self) -> ImageFolder:
        if self._test_dataset is None:
            self._test_dataset = self._load_split("test")
        return self._test_dataset

    @property
    def classnames(self) -> List[str]:
        return list(self.train_dataset.classes)

    def get_all_train_indices(self) -> List[int]:
        return list(range(len(self.train_dataset)))

    def build_test_loader(self, batch_size: Optional[int] = None) -> DataLoader:
        bs = batch_size or coerce_to_int(
            self.cfg.get("training", ConfigNode()).get("batch_size", 32), 32
        )
        return DataLoader(
            self.test_dataset,
            batch_size=bs,
            shuffle=False,
            num_workers=self.num_workers,
        )
