"""
predict.py  (UPGRADED)
----------------------
CHANGES FROM ORIGINAL:
  - Added ensemble_predict() using LR + XGBoost soft voting
  - Original predict() function fully preserved (backward compatible)
  - Added load_ensemble_models() for loading all artifacts
  - RoBERTa stub included — activates when transformers is installed
"""

import os
import pickle
import logging
import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import clean_text, download_nltk_resources

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

LABEL_MAP   = {0: "FAKE", 1: "REAL"}
LABEL_EMOJI = {0: "🚨",   1: "✅"}

# Try importing transformer support (optional — degrades gracefully)
try:
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


# ── Original function preserved exactly ──────────────────────────────────────
def load_model(model_path: str):
    """Load a single sklearn Pipeline from disk. Preserved from original."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. Run train.py first."
        )
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    logger.info(f"Model loaded from: {model_path}")
    return model


def predict(text: str, model, preprocess: bool = True) -> dict:
    """
    Original single-model predict function — PRESERVED EXACTLY.
    Still used as fallback if ensemble models are not available.
    """
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty.")
    if preprocess:
        download_nltk_resources()
        cleaned = clean_text(text)
    else:
        cleaned = text
    if not cleaned.strip():
        raise ValueError("Text became empty after preprocessing.")
    proba = model.predict_proba([cleaned])[0]
    fake_prob, real_prob = float(proba[0]), float(proba[1])
    label_id  = int(np.argmax(proba))
    confidence = max(fake_prob, real_prob)
    return {
        "label": LABEL_MAP[label_id], "label_id": label_id,
        "confidence": confidence, "fake_prob": fake_prob,
        "real_prob": real_prob, "emoji": LABEL_EMOJI[label_id],
    }


def batch_predict(texts: list, model, preprocess: bool = True) -> list:
    """Original batch_predict — preserved exactly."""
    results = []
    for text in texts:
        try:
            results.append(predict(text, model, preprocess=preprocess))
        except ValueError as e:
            results.append({"error": str(e), "label": "UNKNOWN"})
    return results


# ── NEW: Ensemble functions ───────────────────────────────────────────────────
def load_ensemble_models(models_dir: str = "models") -> dict:
    """
    Load all ensemble artifacts.
    Returns dict with keys: tfidf, lr, xgb, roberta (optional)
    """
    artifacts = {}
    for name, fname in [
        ("tfidf", "tfidf_vectorizer.pkl"),
        ("lr",    "lr_model.pkl"),
        ("xgb",   "xgb_model.pkl"),
    ]:
        path = os.path.join(models_dir, fname)
        if os.path.exists(path):
            with open(path, "rb") as f:
                artifacts[name] = pickle.load(f)
            logger.info(f"Loaded {name} from {path}")
        else:
            logger.warning(f"Missing: {path} — run train.py to generate it.")
            artifacts[name] = None

    # Optional: RoBERTa (loads only if transformers is installed)
    if TRANSFORMERS_AVAILABLE:
        try:
            artifacts["roberta"] = hf_pipeline(
                "text-classification",
                model="hamzab/roberta-fake-news-classification",
                truncation=True, max_length=512,
            )
            logger.info("RoBERTa model loaded.")
        except Exception as e:
            logger.warning(f"RoBERTa unavailable: {e}")
            artifacts["roberta"] = None
    else:
        artifacts["roberta"] = None

    return artifacts


def _roberta_predict(text: str, roberta_pipe) -> dict:
    """Convert HuggingFace pipeline output to standard format."""
    try:
        result = roberta_pipe(text[:512])[0]
        label_str = result["label"].upper()
        score     = float(result["score"])
        # Map model labels to our FAKE/REAL convention
        if "FAKE" in label_str or label_str == "LABEL_0":
            fake_prob, real_prob = score, 1 - score
        else:
            fake_prob, real_prob = 1 - score, score
        label_id = 0 if fake_prob > real_prob else 1
        return {
            "label": LABEL_MAP[label_id], "label_id": label_id,
            "fake_prob": fake_prob, "real_prob": real_prob,
            "confidence": max(fake_prob, real_prob),
        }
    except Exception as e:
        logger.warning(f"RoBERTa inference failed: {e}")
        return None


def ensemble_predict(text: str, artifacts: dict, preprocess: bool = True) -> dict:
    """
    Ensemble prediction using soft voting across available models.

    Args:
        text      : Raw article text
        artifacts : Output of load_ensemble_models()
        preprocess: Apply text cleaning before inference

    Returns:
        {
          individual: {lr: {...}, xgb: {...}, roberta: {...}},
          ensemble:   {label, label_id, confidence, fake_prob, real_prob},
          model_count: int
        }
    """
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty.")

    if preprocess:
        download_nltk_resources()
        cleaned = clean_text(text)
    else:
        cleaned = text

    if not cleaned.strip():
        raise ValueError("Text empty after preprocessing.")

    individual = {}
    fake_probs, real_probs, weights = [], [], []

    # ── Logistic Regression ───────────────────────────────────────────────
    if artifacts.get("tfidf") and artifacts.get("lr"):
        try:
            vec   = artifacts["tfidf"].transform([cleaned])
            proba = artifacts["lr"].predict_proba(vec)[0]
            fp, rp = float(proba[0]), float(proba[1])
            lid = 0 if fp > rp else 1
            individual["lr"] = {
                "label": LABEL_MAP[lid], "label_id": lid,
                "fake_prob": fp, "real_prob": rp,
                "confidence": max(fp, rp), "emoji": LABEL_EMOJI[lid],
            }
            fake_probs.append(fp); real_probs.append(rp); weights.append(1.0)
        except Exception as e:
            logger.warning(f"LR prediction failed: {e}")

    # ── XGBoost ───────────────────────────────────────────────────────────
    if artifacts.get("tfidf") and artifacts.get("xgb"):
        try:
            vec   = artifacts["tfidf"].transform([cleaned])
            proba = artifacts["xgb"].predict_proba(vec)[0]
            fp, rp = float(proba[0]), float(proba[1])
            lid = 0 if fp > rp else 1
            individual["xgb"] = {
                "label": LABEL_MAP[lid], "label_id": lid,
                "fake_prob": fp, "real_prob": rp,
                "confidence": max(fp, rp), "emoji": LABEL_EMOJI[lid],
            }
            fake_probs.append(fp); real_probs.append(rp); weights.append(1.0)
        except Exception as e:
            logger.warning(f"XGB prediction failed: {e}")

    # ── RoBERTa (optional, higher weight if available) ────────────────────
    if artifacts.get("roberta"):
        rob = _roberta_predict(text, artifacts["roberta"])
        if rob:
            individual["roberta"] = {**rob, "emoji": LABEL_EMOJI[rob["label_id"]]}
            fake_probs.append(rob["fake_prob"])
            real_probs.append(rob["real_prob"])
            weights.append(1.5)  # Slightly higher weight for transformer

    # ── Soft voting ───────────────────────────────────────────────────────
    if not fake_probs:
        raise RuntimeError("No models available for prediction.")

    w = np.array(weights)
    avg_fake = float(np.average(fake_probs, weights=w))
    avg_real = float(np.average(real_probs, weights=w))
    label_id = 0 if avg_fake > avg_real else 1

    return {
        "individual":   individual,
        "model_count":  len(fake_probs),
        "ensemble": {
            "label":      LABEL_MAP[label_id],
            "label_id":   label_id,
            "fake_prob":  avg_fake,
            "real_prob":  avg_real,
            "confidence": max(avg_fake, avg_real),
            "emoji":      LABEL_EMOJI[label_id],
        },
    }