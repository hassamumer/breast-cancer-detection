from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation.metrics import classification_metrics
from inference.predictor import load_model
from training.dataset import IDCPatchDataset, safe_collate
from training.transforms import build_eval_transforms
from utils.logging import get_logger
from utils.paths import ensure_dir, load_config, resolve_path


@torch.no_grad()
def run_inference(model, loader, device: str):
    y_true, y_prob, paths = [], [], []
    for batch in tqdm(loader, desc="Evaluating", leave=False):
        if batch is None:
            continue
        images, labels, image_paths = batch
        images = images.to(device)
        logits = model(images)
        if logits.ndim > 1:
            logits = logits.squeeze(1)
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        y_prob.extend(probs.tolist())
        y_true.extend(labels.numpy().astype(int).tolist())
        paths.extend(image_paths)
    return np.array(y_true), np.array(y_prob), paths


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    logger = get_logger("evaluate")

    model_type = cfg["evaluation"]["model_type"]
    checkpoint_path = resolve_path(cfg["evaluation"]["checkpoint_path"])
    threshold = float(cfg["evaluation"]["threshold"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = load_model(model_type=model_type, checkpoint_path=checkpoint_path, device=device)
    split_csv = resolve_path(cfg["paths"]["splits_csv"])

    eval_tfm = build_eval_transforms(
        image_size=int(cfg["data"]["image_size"]),
        mean=cfg["data"]["normalize_mean"],
        std=cfg["data"]["normalize_std"],
    )
    test_ds = IDCPatchDataset(split_csv=split_csv, split="test", transform=eval_tfm)
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg["evaluation"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=bool(cfg["data"]["pin_memory"]),
        collate_fn=safe_collate,
    )

    y_true, y_prob, _ = run_inference(model, test_loader, device)
    metrics = classification_metrics(y_true, y_prob, threshold=threshold)

    logger.info("Test metrics: %s", metrics)
    reports_dir = ensure_dir(resolve_path(cfg["paths"]["reports_dir"]))
    out_json = reports_dir / f"metrics_{model_type}.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved metrics to %s", out_json)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate IDC model on test split.")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML.")
    args = parser.parse_args()
    main(args.config)
