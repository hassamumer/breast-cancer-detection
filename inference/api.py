from __future__ import annotations

import argparse
import io

import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from inference.predictor import load_model, predict
from utils.paths import load_config, resolve_path

app = FastAPI(title="IDC Breast Cancer Patch Classifier", version="1.0.0")

MODEL = None
CFG = None
DEVICE = "cpu"


@app.on_event("startup")
def startup_event():
    global MODEL, CFG, DEVICE
    if CFG is None:
        CFG = load_config()
    configured_device = CFG["inference"]["device"]
    if configured_device == "cuda" and not torch.cuda.is_available():
        DEVICE = "cpu"
    else:
        DEVICE = configured_device
    model_type = CFG["inference"]["model_type"]
    model_path = resolve_path(CFG["inference"]["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Inference model not found: {model_path}")
    MODEL = load_model(model_type=model_type, checkpoint_path=model_path, device=DEVICE)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    if MODEL is None or CFG is None:
        raise HTTPException(status_code=500, detail="Model is not initialized.")

    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")

    try:
        result = predict(
            model=MODEL,
            image=image,
            device=DEVICE,
            image_size=int(CFG["data"]["image_size"]),
            mean=CFG["data"]["normalize_mean"],
            std=CFG["data"]["normalize_std"],
            threshold=float(CFG["inference"]["threshold"]),
        )
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FastAPI inference server.")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    global CFG
    CFG = load_config(args.config)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
