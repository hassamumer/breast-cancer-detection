from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision import models, transforms

from models.cnn_baseline import BaselineCNN


def _build_transfer_model(backbone_name: str) -> torch.nn.Module:
    if backbone_name == "resnet18":
        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, 1)
        return model
    if backbone_name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(in_features, 1)
        return model
    raise ValueError(f"Unsupported transfer backbone: {backbone_name}")


def load_model(model_type: str, checkpoint_path: str | Path, device: str = "cpu") -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if model_type == "baseline":
        model = BaselineCNN()
    elif model_type == "transfer":
        backbone = checkpoint.get("backbone", "resnet18")
        model = _build_transfer_model(backbone)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def preprocess_image(
    image: str | Path | Image.Image,
    image_size: int,
    mean: list[float],
    std: list[float],
) -> torch.Tensor:
    if isinstance(image, (str, Path)):
        image = Image.open(image).convert("RGB")
    else:
        image = image.convert("RGB")

    t = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    tensor = t(image).unsqueeze(0)
    return tensor


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    image: str | Path | Image.Image,
    device: str,
    image_size: int,
    mean: list[float],
    std: list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    x = preprocess_image(image, image_size=image_size, mean=mean, std=std).to(device)
    logits = model(x)
    if logits.ndim > 1:
        logits = logits.squeeze(1)
    prob = torch.sigmoid(logits).item()
    label = 1 if prob >= threshold else 0
    return {"predicted_label": label, "probability": float(prob)}
