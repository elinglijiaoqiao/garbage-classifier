"""数据 pipeline — dummy loader 用于 pipeline 验证，real loader 用于真实数据。"""
import numpy as np
from collections import defaultdict

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

from config import (IMAGENET_MEAN, IMAGENET_STD,
                       NUM_CLASSES as DEFAULT_NUM_CLASSES, INPUT_SIZE as DEFAULT_INPUT_SIZE,
                       BASE_AUG_STRENGTH, AUG_LEVEL_CFG)


def get_loaders(batch_size: int, num_classes: int = DEFAULT_NUM_CLASSES,
                input_size: int = DEFAULT_INPUT_SIZE, num_samples: int = 500,
                data_path: str | None = None, aug_level: int = 0):
    """返回 train_loader, val_loader。data_path 为空时走随机数据。"""
    if data_path is None:
        return get_dummy_loaders(batch_size, num_classes, input_size, num_samples)
    else:
        return get_real_loaders(data_path, batch_size, input_size, aug_level)


def build_val_transform(input_size: int):
    """验证集 transform — 仅 Resize + ToTensor + Normalize，无随机增强。"""
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_train_transform(input_size: int, aug_level: int):
    """训练集 transform — 按 aug_level 叠加增强。
    算子顺序：Resize → Flip → Rot → Blur → ColorJitter → ToTensor + Normalize
    """
    assert aug_level in (0, 1, 2, 3), f"aug_level must be 0/1/2/3, got {aug_level}"

    cfg = AUG_LEVEL_CFG[aug_level]
    s = BASE_AUG_STRENGTH

    ops = [transforms.Resize((input_size, input_size))]
    ops.append(transforms.RandomHorizontalFlip(p=0.5))

    if cfg["rot"]:
        ops.append(transforms.RandomAffine(
            degrees=s["rotation_range"],
            translate=(0, 0),
            scale=(1.0, 1.0),
            shear=0,
        ))

    if cfg["blur"]:
        ops.append(transforms.GaussianBlur(
            kernel_size=s["blur"]["kernel"],
            sigma=s["blur"]["sigma"],
        ))

    if cfg["color"]:
        cj = s["color_jitter"]
        ops.append(transforms.ColorJitter(
            brightness=cj["brightness"],
            contrast=cj["contrast"],
            saturation=cj["saturation"],
            hue=cj["hue"],
        ))

    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(ops)


def get_dummy_loaders(batch_size: int, num_classes: int = DEFAULT_NUM_CLASSES,
                      input_size: int = DEFAULT_INPUT_SIZE, num_samples: int = 500):
    """随机 tensor 占位，用于 pipeline 验证。"""
    x_train = torch.randn(num_samples, 3, input_size, input_size)
    y_train = torch.randint(0, num_classes, (num_samples,))
    x_val = torch.randn(num_samples // 4, 3, input_size, input_size)
    y_val = torch.randint(0, num_classes, (num_samples // 4,))

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=batch_size, shuffle=False
    )
    return train_loader, val_loader


def _stratified_split(dataset, val_ratio=0.2, seed=42):
    """按类别分层抽样拆分 train/val 索引。"""
    targets = dataset.targets
    class_indices = defaultdict(list)
    for idx, label in enumerate(targets):
        class_indices[label].append(idx)

    rng = np.random.RandomState(seed)
    train_indices, val_indices = [], []
    for label, idxs in class_indices.items():
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        n_val = max(1, int(len(idxs) * val_ratio))
        train_indices.extend(idxs[n_val:].tolist())
        val_indices.extend(idxs[:n_val].tolist())

    return train_indices, val_indices


def get_real_loaders(data_path: str, batch_size: int,
                     input_size: int = DEFAULT_INPUT_SIZE, aug_level: int = 0):
    """真实数据 ImageFolder 加载，80/20 分层拆分。aug_level 控制增强强度。"""
    assert aug_level in (0, 1, 2, 3), f"aug_level must be 0/1/2/3, got {aug_level}"

    train_transform = build_train_transform(input_size, aug_level)
    val_transform = build_val_transform(input_size)

    full_dataset = datasets.ImageFolder(data_path, transform=None)
    train_idx, val_idx = _stratified_split(full_dataset)

    train_dataset = datasets.ImageFolder(data_path, transform=train_transform)
    val_dataset = datasets.ImageFolder(data_path, transform=val_transform)

    train_dataset = Subset(train_dataset, train_idx)
    val_dataset = Subset(val_dataset, val_idx)

    print(f"数据加载: {len(train_dataset)} 训练 / {len(val_dataset)} 验证 "
          f"(共 {len(full_dataset.classes)} 类: {full_dataset.classes}) "
          f"aug_level={aug_level}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader
