# FastAPI backend for Fake News Detector
# File: main.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
import tensorflow as tf
import spacy
import os
import numpy as np

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "saved_artifacts")
KERAS_MODEL_PATH = os.path.join(ARTIFACT_DIR, "fake_news_model.keras")
VECT_PATH = os.path.join(ARTIFACT_DIR, "tfidf_vectorizer.joblib")
LE_PATH = os.path.join(ARTIFACT_DIR, "label_encoder.joblib")
METADATA_PATH = os.path.join(ARTIFACT_DIR, "metadata.json")

# In startup loader:
VECT = joblib.load(VECT_PATH)
LE = joblib.load(LE_PATH)

# Load the .keras native model
MODEL = tf.keras.models.load_model(KERAS_MODEL_PATH)

app = FastAPI(title="Fake News Detector API")

# Allow local dev from common frontends; change in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    title: str

class PredictResponse(BaseModel):
    label: str
    score: float
    model_version: str | None = None

# Global placeholders to be filled at startup
MODEL = None
VECT = None
LE = None
NLP = None
METADATA = {}


@app.on_event("startup")
def load_artifacts():
    global MODEL, VECT, LE, NLP, METADATA

    # 1) Load metadata (if present)
    try:
        if os.path.exists(METADATA_PATH):
            import json
            with open(METADATA_PATH, "r") as f:
                METADATA = json.load(f)
    except Exception:
        METADATA = {}

    # 2) Load vectorizer and label encoder using joblib
    if not os.path.exists(VECT_PATH) or not os.path.exists(LE_PATH) or not os.path.exists(KERAS_MODEL_PATH):
        raise RuntimeError("Missing model artifacts in saved_artifacts/. Make sure tfidf_vectorizer.joblib, label_encoder.joblib and fake_news_model/ exist")

    VECT = joblib.load(VECT_PATH)
    LE = joblib.load(LE_PATH)

    # 3) Load Keras model
    MODEL = tf.keras.models.load_model(KERAS_MODEL_PATH)

    # 4) Load spaCy if available and noted in metadata; disable heavy components for speed
    spacy_model_name = METADATA.get("spaCy_model", "en_core_web_md")
    try:
        NLP = spacy.load(spacy_model_name, disable=["parser", "ner"])
    except Exception:
        # fallback: try loading default small model
        try:
            NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        except Exception:
            NLP = None

    # 5) Warm-up the model with a dummy input to reduce first-request latency
    try:
        sample = "This is a warmup sample."
        if VECT is not None:
            vec = VECT.transform([sample])
            if hasattr(vec, "toarray"):
                arr = vec.toarray()
            else:
                arr = np.array(vec)
            MODEL.predict(arr)
    except Exception:
        pass


def preprocess_text(text: str) -> str:
    """Apply the same cleaning pipeline used at training: spaCy lemmatization + stopword/punct removal.
    If spaCy isn't available, the function will return the original text as a fallback.
    """
    global NLP
    if NLP is None:
        # Minimal fallback: simple strip
        return text.strip()

    doc = NLP(text)
    tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
    return " ".join(tokens)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if MODEL is None or VECT is None or LE is None:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded")

    text = (req.title or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty title provided")

    processed = preprocess_text(text)

    # Vectorize
    vec = VECT.transform([processed])

    # Ensure dense input if Keras expects dense arrays
    if hasattr(vec, "toarray"):
        arr = vec.toarray()
    else:
        arr = np.array(vec)

    # Predict
    pred = MODEL.predict(arr, verbose=0)
    prob = float(pred[0][0])
    pred_class = int(prob > 0.5)

    label = LE.inverse_transform([pred_class])[0]
    # Provide human-friendly labels if your encoder used numeric mapping
    if isinstance(label, bytes):
        label = label.decode("utf-8")

    # If your label encoder used unordered numbers, map to obvious strings
    if label == 0 or str(label).lower() in ["0", "fake"]:
        label_str = "Fake"
    elif label == 1 or str(label).lower() in ["1", "real"]:
        label_str = "Real"
    else:
        label_str = str(label)

    confidence = prob if pred_class == 1 else 1 - prob

    return PredictResponse(label=label_str, score=confidence, model_version=METADATA.get("version"))


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.get("/model-info")
def model_info():
    info = {"model_loaded": MODEL is not None, "vectorizer_loaded": VECT is not None, "label_encoder_loaded": LE is not None}
    info.update(METADATA)
    return info


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

