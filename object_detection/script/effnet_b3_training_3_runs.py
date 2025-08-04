#!/usr/bin/env python3
"""
Batch multi-run training script for image classification using EfficientNet-B3.

Features:
- Argparse-driven CLI configuration for dataset paths, metrics output, seeds, and hyperparameters.
- Logging setup with INFO level.
- Reproducible runs with seed setting.
- Weighted sampling for class imbalance.
- Data augmentation via torchvision transforms.
- Mixed-precision training on CUDA.
- Learning rate scheduler and early-stopping patience configurable.
- Metrics summary saved to CSV.
"""

from __future__ import annotations
import argparse
import csv
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights


def setup_logging(level: str = 'INFO') -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    arr_true = np.array(y_true)
    arr_pred = np.array(y_pred)
    return float((arr_true == arr_pred).mean())


def get_transforms(image_size: int):
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_t = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.4, 0.4, 0.3, 0.1),
        transforms.RandomGrayscale(0.1),
        transforms.GaussianBlur(5, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.2)
    ])
    eval_t = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    return train_t, eval_t


def prepare_loaders(
    base_dir: Path, sensor: str,
    train_t, eval_t,
    val_ratio: float, test_ratio: float,
    batch_size: int, num_workers: int,
    device: torch.device
) -> tuple[dict[str, DataLoader], list[str]]:
    folder = base_dir / sensor
    dataset = datasets.ImageFolder(str(folder))
    n = len(dataset)
    idx = np.random.permutation(n)
    n_val = int(val_ratio * n)
    n_test = int(test_ratio * n)
    train_idx = idx[:n - n_val - n_test]
    val_idx = idx[n - n_val - n_test:n - n_test]
    test_idx = idx[n - n_test:]

    subsets = {}
    for split, ids in zip(['train','val','test'], [train_idx,val_idx,test_idx]):
        subset = Subset(dataset, ids)
        subset.dataset.transform = train_t if split=='train' else eval_t
        subsets[split] = subset

    counts = np.bincount([lbl for _,lbl in dataset.samples])
    class_weights = 1.0 / counts
    train_labels = [dataset.samples[i][1] for i in train_idx]
    sample_weights = [class_weights[l] for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(train_idx), replacement=True)

    pin = device.type=='cuda'
    loader_args = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin)
    loaders = {
        'train': DataLoader(subsets['train'], sampler=sampler, **loader_args),
        'val':   DataLoader(subsets['val'], shuffle=False, **loader_args),
        'test':  DataLoader(subsets['test'], shuffle=False, **loader_args)
    }
    return loaders, dataset.classes


def train_one_run(
    sensor: str,
    device: torch.device,
    loaders: dict[str, DataLoader],
    classes: list[str],
    epochs: int,
    lr: float,
    patience: int
) -> float:
    logging.info(f"[{sensor}] Training on {device}")
    model = efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
    in_f = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_f, len(classes))
    model.to(device)
    if torch.cuda.device_count()>1:
        model = nn.DataParallel(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, 'max', factor=0.5, patience=patience)
    scaler = torch.amp.GradScaler() if device.type=='cuda' else None

    best_val = 0.0
    for epoch in range(1, epochs+1):
        t0 = time.time()
        model.train()
        for x,y in loaders['train']:
            x,y = x.to(device), y.to(device)
            optimizer.zero_grad()
            if scaler:
                with torch.amp.autocast():
                    out = model(x)
                    loss = criterion(out,y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(x)
                loss = criterion(out,y)
                loss.backward(); optimizer.step()

        model.eval()
        trues,preds=[],[]
        with torch.no_grad():
            for x,y in loaders['val']:
                x,y = x.to(device), y.to(device)
                out = model(x)
                pr = out.argmax(1).cpu().tolist()
                preds+=pr; trues+=y.cpu().tolist()
        val_acc = compute_accuracy(trues, preds)
        scheduler.step(val_acc)
        logging.info(f"[{sensor}] Epoch {epoch}/{epochs} | val_acc={val_acc:.4f} | time={time.time()-t0:.1f}s")
        best_val = max(best_val, val_acc)

    # test
    trues,preds=[],[]
    model.eval()
    with torch.no_grad():
        for x,y in loaders['test']:
            x,y = x.to(device), y.to(device)
            out = model(x)
            pr = out.argmax(1).cpu().tolist()
            preds+=pr; trues+=y.cpu().tolist()
    test_acc = compute_accuracy(trues, preds)
    logging.info(f"[{sensor}] Test acc: {test_acc:.4f}")
    return test_acc


def main():
    parser = argparse.ArgumentParser(description="EfficientNet-B3 multi-run classifier training")
    parser.add_argument('--base-dir', type=Path, required=True, help='Root dataset folder')
    parser.add_argument('--metrics-dir', type=Path, required=True, help='Output metrics folder')
    parser.add_argument('--runs', type=int, default=5, help='Number of independent runs')
    parser.add_argument('--epochs', type=int, default=10, help='Training epochs per run')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--test-ratio', type=float, default=0.2)
    parser.add_argument('--img-size', type=int, default=300)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log-level', type=str, default='INFO')
    args = parser.parse_args()

    setup_logging(args.log_level)
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.metrics_dir / 'summary.csv'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Device: {device}, batch_size: {args.batch_size}, workers: {args.workers}")

    sensors = [d.name for d in args.base_dir.iterdir() if d.is_dir()]
    summary = []

    for sensor in sensors:
        accs = []
        for run in range(1, args.runs+1):
            set_seed(args.seed + run)
            train_t, eval_t = get_transforms(args.img_size)
            loaders, classes = prepare_loaders(
                args.base_dir, sensor, train_t, eval_t,
                args.val_ratio, args.test_ratio,
                args.batch_size, args.workers, device
            )
            acc = train_one_run(sensor, device, loaders, classes,
                                 args.epochs, args.lr, args.patience)
            accs.append(acc)
        best = max(accs)
        avg = float(np.mean(accs))
        summary.append((sensor, best, avg))

    with open(summary_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sensor','best_acc','avg_acc'])
        for s,b,a in summary:
            w.writerow([s,f"{b:.4f}",f"{a:.4f}"])
    logging.info(f"Summary saved to {summary_path}")

if __name__ == '__main__':
    main()
