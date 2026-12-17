import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def train_transform(size):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.25, 0.25, 0.25, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform(size):
    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def stratified_split(targets, val_ratio, test_ratio, seed):
    by_class = defaultdict(list)
    for idx, t in enumerate(targets):
        by_class[t].append(idx)
    rng = random.Random(seed)
    train, val, test = [], [], []
    for idxs in by_class.values():
        rng.shuffle(idxs)
        n = len(idxs)
        n_test = max(1, int(n * test_ratio)) if n >= 3 else 0
        n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
        test += idxs[:n_test]
        val += idxs[n_test:n_test + n_val]
        train += idxs[n_test + n_val:]
    return train, val, test


def class_weights(targets, num_classes):
    counts = torch.bincount(torch.tensor(targets), minlength=num_classes).float()
    counts[counts == 0] = 1
    w = counts.sum() / (num_classes * counts)
    return w


def build_datasets(data_dir, img_size, val_ratio=0.15, test_ratio=0.15, seed=42):
    root = Path(data_dir)
    if (root / "train").is_dir():
        train_ds = datasets.ImageFolder(root / "train", train_transform(img_size))
        val_dir = root / "val" if (root / "val").is_dir() else root / "valid"
        test_dir = root / "test"
        if val_dir.is_dir() and test_dir.is_dir():
            val_ds = datasets.ImageFolder(val_dir, eval_transform(img_size))
            test_ds = datasets.ImageFolder(test_dir, eval_transform(img_size))
            return train_ds, val_ds, test_ds, train_ds.classes, train_ds.targets
        root = root / "train"
    aug = datasets.ImageFolder(root, train_transform(img_size))
    plain = datasets.ImageFolder(root, eval_transform(img_size))
    tr, va, te = stratified_split(aug.targets, val_ratio, test_ratio, seed)
    train_targets = [aug.targets[i] for i in tr]
    return Subset(aug, tr), Subset(plain, va), Subset(plain, te), aug.classes, train_targets


def build_loaders(data_dir, img_size, batch_size, workers=2, seed=42):
    train_ds, val_ds, test_ds, classes, train_targets = build_datasets(data_dir, img_size, seed=seed)
    pin = torch.cuda.is_available()
    train_dl = DataLoader(train_ds, batch_size, shuffle=True, num_workers=workers, pin_memory=pin, drop_last=len(train_ds) > batch_size)
    val_dl = DataLoader(val_ds, batch_size, shuffle=False, num_workers=workers, pin_memory=pin)
    test_dl = DataLoader(test_ds, batch_size, shuffle=False, num_workers=workers, pin_memory=pin)
    return train_dl, val_dl, test_dl, classes, train_targets
