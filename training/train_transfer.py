from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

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


def build_transfer_model(backbone_name: str, use_pretrained: bool = True) -> nn.Module:
    if backbone_name == "resnet18":
        if use_pretrained:
            try:
                model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            except Exception:
                model = models.resnet18(weights=None)
        else:
            model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, 1)
        return model
    if backbone_name == "mobilenet_v2":
        if use_pretrained:
            try:
                model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
            except Exception:
                model = models.mobilenet_v2(weights=None)
        else:
            model = models.mobilenet_v2(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 1)
        return model
    raise ValueError(f"Unsupported backbone: {backbone_name}")


def freeze_backbone(model: nn.Module, backbone_name: str) -> None:
    if backbone_name == "resnet18":
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False
    elif backbone_name == "mobilenet_v2":
        for name, param in model.named_parameters():
            if not name.startswith("classifier."):
                param.requires_grad = False


def unfreeze_last_block(model: nn.Module, backbone_name: str) -> None:
    if backbone_name == "resnet18":
        for param in model.layer4.parameters():
            param.requires_grad = True
    elif backbone_name == "mobilenet_v2":
        for param in model.features[-1].parameters():
            param.requires_grad = True


def make_optimizer(model: nn.Module, backbone_name: str, head_lr: float, fine_tune_lr: float, weight_decay: float):
    if backbone_name == "resnet18":
        head_params = [p for p in model.fc.parameters() if p.requires_grad]
        back_params = [p for p in model.layer4.parameters() if p.requires_grad]
    else:
        head_params = [p for p in model.classifier.parameters() if p.requires_grad]
        back_params = [p for p in model.features[-1].parameters() if p.requires_grad]

    param_groups = [{"params": head_params, "lr": head_lr}]
    if back_params:
        param_groups.append({"params": back_params, "lr": fine_tune_lr})
    return torch.optim.Adam(param_groups, weight_decay=weight_decay)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    all_probs, all_labels = [], []
    running_loss, total = 0.0, 0

    with torch.set_grad_enabled(train):
        for batch in tqdm(loader, desc="train" if train else "val", leave=False):
            if batch is None:
                continue
            images, labels, _ = batch
            images, labels = images.to(device), labels.to(device)

            logits = model(images).squeeze(1)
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
    return {
        "loss": avg_loss,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
    }


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    logs_dir = ensure_dir(resolve_path(cfg["paths"]["logs_dir"]))
    ckpt_dir = ensure_dir(resolve_path(cfg["paths"]["checkpoints_dir"]))
    logger = get_logger("train_transfer", logs_dir / "train_transfer.log")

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

    batch_size = int(cfg["transfer"]["batch_size"])
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=bool(cfg["data"]["pin_memory"]),
        collate_fn=safe_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=bool(cfg["data"]["pin_memory"]),
        collate_fn=safe_collate,
    )

    backbone = cfg["transfer"]["backbone"]
    use_pretrained = bool(cfg["transfer"].get("pretrained", True))
    model = build_transfer_model(backbone, use_pretrained=use_pretrained).to(device)
    freeze_backbone(model, backbone)

    optimizer = make_optimizer(
        model,
        backbone,
        head_lr=float(cfg["transfer"]["head_learning_rate"]),
        fine_tune_lr=float(cfg["transfer"]["fine_tune_learning_rate"]),
        weight_decay=float(cfg["transfer"]["weight_decay"]),
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device) if pos_weight is not None else None)

    best_f1 = -1.0
    wait = 0
    patience = int(cfg["transfer"]["early_stopping_patience"])
    unfreeze_epoch = int(cfg["transfer"]["unfreeze_epoch"])
    checkpoint_path = ckpt_dir / "transfer_best.pt"

    for epoch in range(1, int(cfg["transfer"]["epochs"]) + 1):
        if epoch == unfreeze_epoch:
            # Transfer learning strategy:
            # train lightweight head first, then fine-tune only the last backbone block
            # to improve adaptation while staying compute-efficient on small hardware.
            unfreeze_last_block(model, backbone)
            optimizer = make_optimizer(
                model,
                backbone,
                head_lr=float(cfg["transfer"]["head_learning_rate"]),
                fine_tune_lr=float(cfg["transfer"]["fine_tune_learning_rate"]),
                weight_decay=float(cfg["transfer"]["weight_decay"]),
            )
            logger.info("Unfroze last backbone block at epoch %d", epoch)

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
                    "model_type": "transfer",
                    "backbone": backbone,
                    "config": cfg,
                    "best_val_f1": best_f1,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
            logger.info("Saved best transfer checkpoint to %s", checkpoint_path)
        else:
            wait += 1
            if wait >= patience:
                logger.info("Early stopping at epoch %d", epoch)
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train transfer learning model.")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML.")
    args = parser.parse_args()
    main(args.config)
