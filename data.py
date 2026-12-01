"""Загрузка фотографий по сохранённым спискам из splits/."""

import csv
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "stanford_dogs"
SPLITS_DIR = PROJECT_DIR / "splits"
IMAGE_SIZE = 160
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def make_transform(training):
    if training:
        # Обрезка умереннее исходной ImageNet-аугментации (0.08, 1.0).
        operations = [
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
        ]
    else:
        # Один и тот же снимок всегда обрабатывается одинаково.
        operations = [
            transforms.Resize(184),
            transforms.CenterCrop(IMAGE_SIZE),
        ]
    return transforms.Compose(operations + [
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


class DogsDataset(Dataset):
    def __init__(self, split):
        if split not in {"train", "validation", "test"}:
            raise ValueError("Выбери train, validation или test")
        self.split = split
        with (SPLITS_DIR / f"{split}.csv").open(encoding="utf-8", newline="") as file:
            self.rows = list(csv.DictReader(file))
        self.class_to_idx = json.loads((SPLITS_DIR / "class_to_idx.json").read_text(encoding="utf-8"))
        self.idx_to_class = {index: name for name, index in self.class_to_idx.items()}
        self.transform = make_transform(training=split == "train")
        if not self.rows:
            raise ValueError("Список фотографий пуст")
        for row in self.rows:
            if self.class_to_idx[row["class_name"]] != int(row["class_id"]):
                raise ValueError("Номер породы не совпадает с class_to_idx.json")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(DATA_DIR / row["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row["class_id"])


def make_loader(split, batch_size=4, seed=42):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        DogsDataset(split),
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=0,  # Первый вариант для простого запуска на Mac.
        drop_last=False,
        generator=generator,
    )
