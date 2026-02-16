from __future__ import annotations

import argparse

import pandas as pd
from sklearn.model_selection import train_test_split

from utils.logging import get_logger
from utils.paths import load_config, resolve_path
from utils.seed import set_seed


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg["project"]["seed"]))
    logger = get_logger("split_dataset")

    metadata_csv = resolve_path(cfg["paths"]["metadata_csv"])
    splits_csv = resolve_path(cfg["paths"]["splits_csv"])

    if not metadata_csv.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_csv}. Run data/prepare_dataset.py first."
        )

    df = pd.read_csv(metadata_csv)
    if "label" not in df.columns:
        raise ValueError("Metadata CSV must contain a 'label' column.")

    train_size = float(cfg["split"]["train_size"])
    val_size = float(cfg["split"]["val_size"])
    test_size = float(cfg["split"]["test_size"])
    if abs((train_size + val_size + test_size) - 1.0) > 1e-6:
        raise ValueError("train_size + val_size + test_size must sum to 1.0")

    # Histopathology leakage note:
    # Random patch-level splitting can leak patient/tissue patterns between train and test.
    # If reliable patient IDs exist, a patient-level split is preferable.
    # This script defaults to stratified patch-level split for practicality in this prototype.
    stratify_labels = df["label"] if bool(cfg["split"]["stratify"]) else None

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_size),
        random_state=int(cfg["project"]["seed"]),
        stratify=stratify_labels,
    )

    temp_stratify = temp_df["label"] if bool(cfg["split"]["stratify"]) else None
    val_ratio_within_temp = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_ratio_within_temp),
        random_state=int(cfg["project"]["seed"]),
        stratify=temp_stratify,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    out_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    splits_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(splits_csv, index=False)

    logger.info("Saved split CSV: %s", splits_csv)
    logger.info(
        "Split sizes | train=%d val=%d test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )
    logger.info("Class distribution by split:\n%s", out_df.groupby(["split", "label"]).size())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create stratified train/val/test split.")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML.")
    args = parser.parse_args()
    main(args.config)
