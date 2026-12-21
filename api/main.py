"""FastAPI serving layer for Fintech Customer Complaint Triage.

Loads the fine-tuned DistilBERT TensorFlow/Keras model (from local
`models/distilbert/` or a Hugging Face Hub repo via `MODEL_SOURCE` /
`HF_MODEL_ID`) and `models/label_encoder.pkl`, exposing:
  - GET  /         -> Basic service metadata
  - GET  /health   -> Model readiness & class list
  - POST /predict  -> Department prediction, confidence, and top-3 probabilities
"""

from __future__ import annotations

import os

# Must be set before importing tensorflow or transformers for TF 2.16+ compatibility.
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from transformers import AutoTokenizer, TFAutoModelForSequenceClassification

DEFAULT_LOCAL_MODEL_DIR = Path("models/distilbert")
DEFAULT_LABEL_ENCODER_PATH = Path("models/label_encoder.pkl")
MAX_SEQ_LEN = 256

REDACTION_PATTERN = re.compile(r"\b[xX]{2,}(?:[/-][xX]{2,})*\b")
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize incoming complaint text identically to training preprocessing."""
    cleaned = REDACTION_PATTERN.sub(" ", text)
    cleaned = cleaned.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return WHITESPACE_PATTERN.sub(" ", cleaned).strip()


def resolve_model_source() -> str:
    """Return local DistilBERT directory if present, else Hugging Face Hub repo ID."""
    env_source = os.getenv("MODEL_SOURCE") or os.getenv("HF_MODEL_ID")
    if env_source:
        return env_source
    if (DEFAULT_LOCAL_MODEL_DIR / "config.json").exists():
        return str(DEFAULT_LOCAL_MODEL_DIR)
    raise RuntimeError(
        "No DistilBERT model found at 'models/distilbert/' and neither "
        "MODEL_SOURCE nor HF_MODEL_ID environment variable is set."
    )


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=10,
        max_length=15000,
        description="Customer complaint narrative text to classify.",
        examples=[
            "I noticed an unauthorized credit card charge of $450 and the bank refused my dispute."
        ],
    )

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = clean_text(value)
        if len(cleaned) < 10:
            raise ValueError(
                "Complaint narrative must contain at least 10 non-redacted characters."
            )
        return cleaned


class DepartmentProbability(BaseModel):
    department: str
    probability: float


class PredictResponse(BaseModel):
    predicted_department: str
    confidence: float
    top_3: list[DepartmentProbability]
    latency_ms: float
    model_source: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_source: str
    classes: list[str]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_source = resolve_model_source()
    label_encoder_path = Path(
        os.getenv("LABEL_ENCODER_PATH", str(DEFAULT_LABEL_ENCODER_PATH))
    )

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = TFAutoModelForSequenceClassification.from_pretrained(model_source)

    if label_encoder_path.exists():
        label_encoder = joblib.load(label_encoder_path)
        class_names = label_encoder.classes_.tolist()
    elif getattr(model.config, "id2label", None):
        id2label = model.config.id2label
        class_names = [id2label[i] for i in sorted(id2label.keys(), key=int)]
    else:
        raise RuntimeError(
            f"LabelEncoder not found at '{label_encoder_path}' and model config "
            "has no id2label mapping."
        )

    # Warm up TensorFlow graph once at startup so first request is fast.
    warmup_enc = tokenizer(
        ["Warmup complaint narrative for model initialization."],
        truncation=True,
        padding="max_length",
        max_length=MAX_SEQ_LEN,
        return_tensors="tf",
    )
    _ = model(warmup_enc, training=False)

    app.state.tokenizer = tokenizer
    app.state.model = model
    app.state.class_names = class_names
    app.state.model_source = model_source
    yield


app = FastAPI(
    title="Fintech Customer Complaint Triage API",
    description="Routes incoming banking/fintech customer complaints into 6 resolution departments using fine-tuned DistilBERT.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["System"])
def root() -> dict[str, str]:
    return {
        "service": "Fintech Customer Complaint Triage API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    model_loaded = hasattr(app.state, "model") and app.state.model is not None
    return HealthResponse(
        status="ok" if model_loaded else "unavailable",
        model_loaded=model_loaded,
        model_source=getattr(app.state, "model_source", "unknown"),
        classes=getattr(app.state, "class_names", []),
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(payload: PredictRequest) -> PredictResponse:
    if not hasattr(app.state, "model") or app.state.model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    start = time.perf_counter()
    encodings = app.state.tokenizer(
        [payload.text],
        truncation=True,
        padding="max_length",
        max_length=MAX_SEQ_LEN,
        return_tensors="tf",
    )
    logits = app.state.model(encodings, training=False).logits
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0]
    latency_ms = (time.perf_counter() - start) * 1000.0

    class_names: list[str] = app.state.class_names
    top_indices = np.argsort(probs)[::-1][:3]
    top_3 = [
        DepartmentProbability(
            department=class_names[int(idx)],
            probability=round(float(probs[int(idx)]), 4),
        )
        for idx in top_indices
    ]

    return PredictResponse(
        predicted_department=top_3[0].department,
        confidence=top_3[0].probability,
        top_3=top_3,
        latency_ms=round(latency_ms, 2),
        model_source=app.state.model_source,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
