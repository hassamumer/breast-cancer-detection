from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from utils.logging import get_logger
from utils.paths import ensure_dir, load_config, resolve_path


def infer_label(path: Path) -> int | None:
    if path.parent.name in {"0", "1"}:
        return int(path.parent.name)
    match = re.search(r"class([01])", path.name)
    if match:
        return int(match.group(1))
    return None


def extract_patient_id(path: Path) -> str:
    for part in path.parts:
        if part.isdigit():
            return part
    return "unknown"


def gray_world_color_normalization(arr: np.ndarray) -> np.ndarray:
    # Simple stain/color balancing approximation for robust baseline preprocessing.
    mean_channels = arr.mean(axis=(0, 1), keepdims=True) + 1e-6
    gray = mean_channels.mean()
    balanced = arr * (gray / mean_channels)
    return np.clip(balanced, 0, 255).astype(np.uint8)


def collect_images(root: Path, extensions: list[str]) -> list[Path]:
    ext_set = {e.lower() for e in extensions}
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in ext_set]


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    prepared_dir = ensure_dir(resolve_path(cfg["paths"]["prepared_data_dir"]))
    metadata_path = resolve_path(cfg["paths"]["metadata_csv"])

    image_size = int(cfg["data"]["image_size"])
    do_color_norm = bool(cfg["data"]["optional_color_normalization"])
    fail_fast = bool(cfg["data"]["sanity_check_fail_fast"])
    mean = np.array(cfg["data"]["normalize_mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.array(cfg["data"]["normalize_std"], dtype=np.float32).reshape(1, 1, 3)

    logger = get_logger("prepare_dataset")
    logger.info("Preparing dataset from %s", raw_dir)

    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")

    image_paths = collect_images(raw_dir, cfg["data"]["supported_extensions"])
    if not image_paths:
        raise RuntimeError("No image files found in raw data directory.")

    records = []
    unreadable = 0
    unlabeled = 0
    normalized_value_checks = []

    for src_path in tqdm(image_paths, desc="Preparing images"):
        label = infer_label(src_path)
        if label is None:
            unlabeled += 1
            continue

        try:
            with Image.open(src_path) as img:
                img = img.convert("RGB").resize((image_size, image_size))
                arr = np.array(img, dtype=np.uint8)
        except (UnidentifiedImageError, OSError, ValueError):
            unreadable += 1
            if fail_fast:
                raise
            continue

        if do_color_norm:
            arr = gray_world_color_normalization(arr)

        # Normalization is performed here as a sanity check for expected value ranges.
        arr_float = arr.astype(np.float32) / 255.0
        arr_norm = (arr_float - mean) / std
        normalized_value_checks.append((float(arr_norm.min()), float(arr_norm.max())))

        rel_path = src_path.relative_to(raw_dir)
        dst_path = prepared_dir / rel_path
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(dst_path)

        records.append(
            {
                "image_path": str(dst_path),
                "label": int(label),
                "patient_id": extract_patient_id(src_path),
                "source_path": str(src_path),
            }
        )

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(metadata_path, index=False)

    logger.info("Prepared samples: %d", len(records))
    logger.info("Unreadable files skipped: %d", unreadable)
    logger.info("Unlabeled files skipped: %d", unlabeled)
    logger.info("Metadata CSV written to: %s", metadata_path)

    if normalized_value_checks:
        mins = [m for m, _ in normalized_value_checks]
        maxs = [m for _, m in normalized_value_checks]
        logger.info(
            "Normalization sanity range across dataset: min=%.3f, max=%.3f",
            float(np.min(mins)),
            float(np.max(maxs)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare IDC dataset for training.")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML.")
    args = parser.parse_args()
    main(args.config)
