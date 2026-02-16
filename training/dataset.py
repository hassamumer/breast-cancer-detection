from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset, WeightedRandomSampler


class IDCPatchDataset(Dataset):
    def __init__(self, split_csv: str | Path, split: str, transform=None):
        self.df = pd.read_csv(split_csv)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_path = Path(row["image_path"])
        label = int(row["label"])

        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            return None

        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32), str(image_path)

    @property
    def labels(self):
        return self.df["label"].astype(int).tolist()


def safe_collate(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    images, labels, paths = zip(*batch)
    return torch.stack(images, dim=0), torch.stack(labels, dim=0), list(paths)


def compute_class_weights(labels: list[int]) -> torch.Tensor:
    counts = pd.Series(labels).value_counts().to_dict()
    total = len(labels)
    w0 = total / (2.0 * counts.get(0, 1))
    w1 = total / (2.0 * counts.get(1, 1))
    return torch.tensor([w0, w1], dtype=torch.float32)


def create_weighted_sampler(labels: list[int]) -> WeightedRandomSampler:
    counts = pd.Series(labels).value_counts().to_dict()
    sample_weights = [1.0 / counts[int(lbl)] for lbl in labels]
    sample_weights_tensor = torch.tensor(sample_weights, dtype=torch.double)
    return WeightedRandomSampler(
        weights=sample_weights_tensor,
        num_samples=len(sample_weights_tensor),
        replacement=True,
    )
