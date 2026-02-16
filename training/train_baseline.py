from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.cnn_baseline import BaselineCNN
from training.dataset import (
    IDCPatchDataset,
    compute_class_weights,
    create_weighted_sampler,
    safe_collate,
)
from training.transforms import build_eval_transforms, build_train_transforms
from utils.logging import get_logger
from utils.paths import ensure_dir, load_config, resolve_path
from utils.seed import set_seed


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    all_probs = []
    all_labels = []
    running_loss = 0.0
    total = 0

    with torch.set_grad_enabled(train):
        for batch in tqdm(loader, desc="train" if train else "val", leave=False):
            if batch is None:
                continue
            images, labels, _ = batch
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            probs = torch.sigmoid(logits)
            all_probs.extend(probs.detach().cpu().numpy().tolist())
            all_labels.extend(labels.detach().cpu().numpy().tolist())
            bs = labels.size(0)
            running_loss += loss.item() * bs
            total += bs

    avg_loss = running_loss / max(total, 1)
    if total == 0:
        return {"loss": avg_loss, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "roc_auc": 0.0}

    y_true = np.array(all_labels).astype(int)
    y_prob = np.array(all_probs)
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "loss": avg_loss,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
    }
    return metrics


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    artifacts_ckpt = ensure_dir(resolve_path(cfg["paths"]["checkpoints_dir"]))
    logs_dir = ensure_dir(resolve_path(cfg["paths"]["logs_dir"]))
    logger = get_logger("train_baseline", logs_dir / "train_baseline.log")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    split_csv = resolve_path(cfg["paths"]["splits_csv"])
    image_size = int(cfg["data"]["image_size"])
    mean = cfg["data"]["normalize_mean"]
    std = cfg["data"]["normalize_std"]
    train_tfms = build_train_transforms(image_size, mean, std)
    eval_tfms = build_eval_transforms(image_size, mean, std)

    train_ds = IDCPatchDataset(split_csv, split="train", transform=train_tfms)
    val_ds = IDCPatchDataset(split_csv, split="val", transform=eval_tfms)

    imbalance_strategy = cfg["imbalance"]["strategy"]
    sampler = None
    pos_weight = None
    shuffle = True
    if imbalance_strategy == "weighted_sampler":
        sampler = create_weighted_sampler(train_ds.labels)
        shuffle = False
    elif imbalance_strategy == "weighted_loss":
        class_weights = compute_class_weights(train_ds.labels)
        pos_weight = class_weights[1] / class_weights[0]

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["baseline"]["batch_size"]),
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=bool(cfg["data"]["pin_memory"]),
        collate_fn=safe_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["baseline"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=bool(cfg["data"]["pin_memory"]),
        collate_fn=safe_collate,
    )

    model = BaselineCNN().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device) if pos_weight is not None else None)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["baseline"]["learning_rate"]),
        weight_decay=float(cfg["baseline"]["weight_decay"]),
    )

    best_f1 = -1.0
    patience = int(cfg["baseline"]["early_stopping_patience"])
    wait = 0
    checkpoint_path = artifacts_ckpt / "baseline_best.pt"

    for epoch in range(1, int(cfg["baseline"]["epochs"]) + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_metrics = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        logger.info(
            "Epoch %d | train_loss=%.4f val_loss=%.4f val_acc=%.4f val_f1=%.4f val_auc=%.4f",
            epoch,
            train_metrics["loss"],
            val_metrics["loss"],
            val_metrics["accuracy"],
            val_metrics["f1"],
            val_metrics["roc_auc"],
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            wait = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_type": "baseline",
                    "config": cfg,
                    "best_val_f1": best_f1,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
            logger.info("Saved best baseline checkpoint to %s", checkpoint_path)
        else:
            wait += 1
            if wait >= patience:
                logger.info("Early stopping at epoch %d", epoch)
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train baseline CNN model.")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML.")
    args = parser.parse_args()
    main(args.config)
