from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from inference.predictor import load_model
from training.dataset import IDCPatchDataset, safe_collate
from training.transforms import build_eval_transforms
from utils.logging import get_logger
from utils.paths import ensure_dir, load_config, resolve_path


@torch.no_grad()
def collect_predictions(model, loader, device, threshold: float):
    rows = []
    for batch in tqdm(loader, desc="Error analysis", leave=False):
        if batch is None:
            continue
        images, labels, paths = batch
        logits = model(images.to(device))
        if logits.ndim > 1:
            logits = logits.squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy()
        for p, y, img_path in zip(probs, labels.numpy().astype(int), paths):
            pred = int(p >= threshold)
            rows.append(
                {
                    "image_path": img_path,
                    "true_label": int(y),
                    "predicted_label": pred,
                    "probability": float(p),
                    "is_misclassified": int(pred != int(y)),
                }
            )
    return pd.DataFrame(rows)


def save_confusion_matrix(y_true, y_pred, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_error_examples(df: pd.DataFrame, out_dir: Path, max_examples: int = 25) -> None:
    fp = df[(df["true_label"] == 0) & (df["predicted_label"] == 1)].head(max_examples)
    fn = df[(df["true_label"] == 1) & (df["predicted_label"] == 0)].head(max_examples)

    fp.to_csv(out_dir / "false_positives.csv", index=False)
    fn.to_csv(out_dir / "false_negatives.csv", index=False)

    fp_dir = out_dir / "false_positives_examples"
    fn_dir = out_dir / "false_negatives_examples"
    fp_dir.mkdir(parents=True, exist_ok=True)
    fn_dir.mkdir(parents=True, exist_ok=True)

    for _, row in fp.iterrows():
        src = Path(row["image_path"])
        if src.exists():
            shutil.copy2(src, fp_dir / src.name)
    for _, row in fn.iterrows():
        src = Path(row["image_path"])
        if src.exists():
            shutil.copy2(src, fn_dir / src.name)


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    logger = get_logger("error_analysis")

    model_type = cfg["evaluation"]["model_type"]
    checkpoint_path = resolve_path(cfg["evaluation"]["checkpoint_path"])
    threshold = float(cfg["evaluation"]["threshold"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_model(model_type=model_type, checkpoint_path=checkpoint_path, device=device)

    split_csv = resolve_path(cfg["paths"]["splits_csv"])
    tfm = build_eval_transforms(
        image_size=int(cfg["data"]["image_size"]),
        mean=cfg["data"]["normalize_mean"],
        std=cfg["data"]["normalize_std"],
    )
    ds = IDCPatchDataset(split_csv=split_csv, split="test", transform=tfm)
    loader = DataLoader(
        ds,
        batch_size=int(cfg["evaluation"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=bool(cfg["data"]["pin_memory"]),
        collate_fn=safe_collate,
    )

    pred_df = collect_predictions(model, loader, device, threshold=threshold)

    reports_dir = ensure_dir(resolve_path(cfg["paths"]["reports_dir"]))
    figures_dir = ensure_dir(resolve_path(cfg["paths"]["figures_dir"]))

    report_csv = reports_dir / f"predictions_{model_type}.csv"
    pred_df.to_csv(report_csv, index=False)

    misclassified = pred_df[pred_df["is_misclassified"] == 1].copy()
    misclassified_csv = reports_dir / f"misclassified_{model_type}.csv"
    misclassified.to_csv(misclassified_csv, index=False)

    cm_path = figures_dir / f"confusion_matrix_{model_type}.png"
    save_confusion_matrix(pred_df["true_label"], pred_df["predicted_label"], cm_path)

    error_dir = ensure_dir(reports_dir / f"errors_{model_type}")
    save_error_examples(pred_df, error_dir)

    logger.info("Saved prediction report to %s", report_csv)
    logger.info("Saved misclassified image paths to %s", misclassified_csv)
    logger.info("Saved confusion matrix to %s", cm_path)
    logger.info("Saved FP/FN CSVs to %s", error_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run error analysis for IDC classifier.")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML.")
    args = parser.parse_args()
    main(args.config)
