from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError

from utils.paths import ensure_dir, load_config, resolve_path


def infer_label(path: Path) -> int | None:
    parent = path.parent.name
    if parent in {"0", "1"}:
        return int(parent)
    match = re.search(r"class([01])", path.name)
    if match:
        return int(match.group(1))
    return None


def collect_images(root: Path, extensions: list[str]) -> list[Path]:
    ext_set = {e.lower() for e in extensions}
    images: list[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in ext_set:
            images.append(p)
    return images


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    raw_data_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    fig_dir = ensure_dir(resolve_path(cfg["paths"]["figures_dir"]))
    exts = cfg["data"]["supported_extensions"]

    if not raw_data_dir.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_data_dir}")

    image_paths = collect_images(raw_data_dir, exts)
    labels = []
    heights = []
    widths = []
    unreadable = 0

    for img_path in image_paths:
        label = infer_label(img_path)
        if label is None:
            continue
        try:
            with Image.open(img_path) as img:
                w, h = img.size
            widths.append(w)
            heights.append(h)
            labels.append(label)
        except (UnidentifiedImageError, OSError):
            unreadable += 1

    label_counts = Counter(labels)

    print("=== Dataset Inspection ===")
    print(f"Raw dataset directory: {raw_data_dir}")
    print(f"Total image files discovered: {len(image_paths)}")
    print(f"Usable labeled images: {len(labels)}")
    print(f"Unreadable image files: {unreadable}")
    print(f"Number of classes (labeled): {len(label_counts)}")
    print(f"Class distribution: {dict(label_counts)}")

    if widths and heights:
        print("Image resolution statistics:")
        print(f"  Width  - min={np.min(widths)}, max={np.max(widths)}, mean={np.mean(widths):.2f}")
        print(f"  Height - min={np.min(heights)}, max={np.max(heights)}, mean={np.mean(heights):.2f}")
    else:
        print("No readable labeled images found for resolution statistics.")

    if label_counts:
        plt.figure(figsize=(6, 4))
        plt.bar(["IDC Negative (0)", "IDC Positive (1)"], [label_counts.get(0, 0), label_counts.get(1, 0)])
        plt.title("Class Distribution (IDC)")
        plt.ylabel("Count")
        plt.tight_layout()
        out_plot = fig_dir / "class_distribution.png"
        plt.savefig(out_plot, dpi=200)
        print(f"Saved class distribution plot to: {out_plot}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect IDC histopathology dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML.")
    args = parser.parse_args()
    main(args.config)
