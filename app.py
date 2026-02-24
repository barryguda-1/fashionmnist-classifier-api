"""
FastAPI server for FashionMNIST inference.

Run with:
    uvicorn app:app --reload --port 8000
"""

import base64
import io
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from model import CLASS_NAMES, NORMALIZE_MEAN, NORMALIZE_STD, load_model

# ── Preprocessing (must match training) ──────────────────────────────────
preprocess = Compose([
    Resize((28, 28)),
    ToTensor(),
    Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
])

# ── Global model reference ───────────────────────────────────────────────
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup."""
    global model
    model = load_model()
    print(f"✅ Model loaded — {sum(p.numel() for p in model.parameters()):,} parameters")
    yield


app = FastAPI(
    title="FashionMNIST Classifier API",
    description="Serves a SimpleCNN trained on FashionMNIST",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Schemas ──────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    image_base64: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "image_base64": "<base64-encoded PNG or JPEG bytes>"
                }
            ]
        }
    }


class PredictResponse(BaseModel):
    predicted_class: str
    class_index: int
    confidence: float
    probabilities: dict[str, float]


# ── Endpoints ────────────────────────────────────────────────────────────
@app.get("/")
async def health_check():
    """Returns server status."""
    return {"status": "ok", "model": "SimpleCNN-FashionMNIST"}


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Classify a clothing image.

    Send a base64-encoded image (PNG/JPEG/BMP).
    The image will be converted to 28×28 grayscale and classified
    into one of the 10 FashionMNIST categories.
    """
    # Decode image --------------------------------------------------------
    try:
        image_bytes = base64.b64decode(request.image_base64)
        image = Image.open(io.BytesIO(image_bytes)).convert("L")  # grayscale
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}")

    # Preprocess ----------------------------------------------------------
    tensor = preprocess(image).unsqueeze(0)  # [1, 1, 28, 28]

    # Inference -----------------------------------------------------------
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze()

    class_index = int(probs.argmax())
    confidence = float(probs[class_index])

    probabilities = {
        name: round(float(probs[i]), 4) for i, name in enumerate(CLASS_NAMES)
    }

    return PredictResponse(
        predicted_class=CLASS_NAMES[class_index],
        class_index=class_index,
        confidence=round(confidence, 4),
        probabilities=probabilities,
    )
