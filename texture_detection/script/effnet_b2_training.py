#!/usr/bin/env python3
"""
Texture classification training script with CLI interface.

Features:
- Custom TextureDataset loader
- Class-aware batch sampler for balanced batches
- Train/validation/test split
- Argparse-driven parameters for directories, hyperparameters, and transforms
- Logging for progress
- Classification report and confusion matrix outputs
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import BatchSampler, DataLoader, Dataset, random_split
from torchvision import transforms
from torchvision.models import efficientnet_b2
from PIL import Image


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )


class TextureDataset(Dataset):
    def __init__(self, data_dir: Path, classes: list[str], transform=None):
        self.samples: list[tuple[Path, int]] = []
        self.transform = transform
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        for cls in classes:
            cls_dir = data_dir / cls
            if not cls_dir.is_dir():
                continue
            for img_path in cls_dir.iterdir():
                if img_path.suffix.lower() in {'.png', '.jpg', '.jpeg'}:
                    self.samples.append((img_path, self.class_to_idx[cls]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


class ClassAwareBatchSampler(BatchSampler):
    def __init__(self, class_to_indices: dict[int, list[int]], batch_size: int):
        self.class_to_indices = class_to_indices
        self.batch_size = batch_size
        self.classes = list(class_to_indices.keys())
        if batch_size < len(self.classes):
            raise ValueError("Batch size must be >= num classes for one-per-class sampling.")
        self.all_indices = [idx for inds in class_to_indices.values() for idx in inds]

    def __iter__(self):
        num_batches = len(self)
        for _ in range(num_batches):
            batch = [random.choice(self.class_to_indices[c]) for c in self.classes]
            rem = self.batch_size - len(self.classes)
            if rem > 0:
                batch += random.choices(self.all_indices, k=rem)
            random.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return len(self.all_indices) // self.batch_size


def get_transforms(img_size: int, train: bool = True) -> transforms.Compose:
    t = [transforms.Resize((img_size, img_size))]
    if train:
        t += [transforms.RandomHorizontalFlip(), transforms.ToTensor()]
    else:
        t += [transforms.ToTensor()]
    t += [transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])]
    return transforms.Compose(t)


def build_model(num_classes: int) -> nn.Module:
    base = efficientnet_b2(weights=efficientnet_b2.DEFAULT)
    # extract features
    in_f = base.classifier[-1].in_features
    base.classifier = nn.Identity()
    return nn.Sequential(base, nn.Linear(in_f, num_classes))


def train_epoch(model: nn.Module, loader: DataLoader, criterion, optimizer, device: torch.device) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
    return total_loss/total, correct/total


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, classes: list[str], out_dir: Path, version: str, split: str) -> None:
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            all_preds.extend(logits.argmax(1).cpu().tolist())
            all_labels.extend(labels.tolist())
    # report
    report = classification_report(all_labels, all_preds, target_names=classes, zero_division=0)
    (out_dir / f"report_{version}_{split}.txt").write_text(report)
    # confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion {version} {split}")
    plt.savefig(out_dir / f"cm_{version}_{split}.png", dpi=300, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Texture classification training CLI")
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--metrics-dir', type=Path, required=True)
    parser.add_argument('--version', type=str, default='v1')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--img-size', type=int, default=224)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--train-ratio', type=float, default=0.5)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--test-ratio', type=float, default=0.3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--log-level', type=str, default='INFO')
    args = parser.parse_args()

    setup_logging(args.log_level)
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    # classes from subfolders
    classes = [d.name for d in args.data_dir.iterdir() if d.is_dir()]
    # dataset
    full = TextureDataset(args.data_dir, classes, transform=get_transforms(args.img_size, train=True))
    n = len(full)
    train_n = int(args.train_ratio * n)
    val_n = int(args.val_ratio * n)
    test_n = n - train_n - val_n
    train_ds, val_ds, test_ds = random_split(full, [train_n, val_n, test_n])
    # sampler
    class_inds: dict[int, list[int]] = {i: [] for i in range(len(classes))}
    for local_idx, global_idx in enumerate(train_ds.indices):
        _, lbl = full.samples[global_idx]
        class_inds[lbl].append(local_idx)
    sampler = ClassAwareBatchSampler(class_inds, args.batch_size)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    best_val = 0.0
    no_imp = 0
    history = {'train_loss':[], 'train_acc':[], 'val_loss':[], 'val_acc':[]}
    for epoch in range(1, args.epochs+1):
        tl, ta = train_epoch(model, train_loader, criterion, optimizer, device)
        vl, va = train_epoch(model, val_loader, criterion, optimizer, device)
        history['train_loss'].append(tl); history['train_acc'].append(ta)
        history['val_loss'].append(vl); history['val_acc'].append(va)
        logging.info(f"Epoch {epoch}: train_acc={ta:.3f}, val_acc={va:.3f}")
        if va > best_val:
            best_val = va; no_imp = 0
        else:
            no_imp += 1
            if no_imp >= args.patience:
                logging.info("Early stopping at epoch %d", epoch)
                break
    # save history
    hist_path = args.metrics_dir / f"history_{args.version}.json"
    hist_path.write_text(json.dumps(history, indent=2))

    # evaluation
    evaluate(model, test_loader, device, classes, args.metrics_dir, args.version, 'test')


if __name__ == '__main__':
    main()
