"""
predict.py
----------
Loads the trained model pipeline and provides inference utilities
for predicting whether a news article is Fake or Real.
"""

import os
import pickle
import logging
import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import clean_text, download_nltk_resources

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Label mapping
LABEL_MAP = {0: "FAKE", 1: "REAL"}
LABEL_EMOJI = {0: "🚨", 1: "✅"}


def load_model(model_path: str):
    """
    Load the trained sklearn Pipeline from disk.

    Args:
        model_path: Path to the .pkl model file

    Returns:
        Loaded sklearn Pipeline

    Raises:
        FileNotFoundError: If model file does not exist
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. "
            "Please run train.py first to generate the model."
        )

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    logger.info(f"Model loaded from: {model_path}")
    return model


def predict(text: str, model, preprocess: bool = True) -> dict:
    """
    Predict whether a news article is Fake or Real.

    Args:
        text: Raw news article text (title + body or just body)
        model: Loaded sklearn Pipeline
        preprocess: Whether to apply text cleaning before inference

    Returns:
        Dictionary with keys:
            - label (str): "FAKE" or "REAL"
            - label_id (int): 0 or 1
            - confidence (float): Probability of the predicted class (0–1)
            - fake_prob (float): Probability the article is Fake
            - real_prob (float): Probability the article is Real
    """
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty.")

    # Clean input text using the same pipeline as training
    if preprocess:
        download_nltk_resources()
        cleaned = clean_text(text)
    else:
        cleaned = text

    if not cleaned.strip():
        raise ValueError("Text became empty after preprocessing. Please provide more content.")

    # Run prediction
    proba = model.predict_proba([cleaned])[0]
    fake_prob, real_prob = float(proba[0]), float(proba[1])
    label_id = int(np.argmax(proba))
    label = LABEL_MAP[label_id]
    confidence = max(fake_prob, real_prob)

    return {
        "label": label,
        "label_id": label_id,
        "confidence": confidence,
        "fake_prob": fake_prob,
        "real_prob": real_prob,
        "emoji": LABEL_EMOJI[label_id],
    }


def batch_predict(texts: list, model, preprocess: bool = True) -> list:
    """
    Run predictions on a list of texts.

    Args:
        texts: List of raw article strings
        model: Loaded sklearn Pipeline
        preprocess: Whether to preprocess each text

    Returns:
        List of prediction dictionaries (same format as predict())
    """
    results = []
    for text in texts:
        try:
            result = predict(text, model, preprocess=preprocess)
        except ValueError as e:
            result = {"error": str(e), "label": "UNKNOWN"}
        results.append(result)
    return results


if __name__ == "__main__":
    # Quick smoke test
    MODEL_PATH = "models/fake_news_model.pkl"
    model = load_model(MODEL_PATH)

    sample_fake = (
        "BREAKING: Scientists confirm that drinking bleach cures all diseases. "
        "The government is hiding this information. Share before they delete it!"
    )
    sample_real = (
        "Federal Reserve raises interest rates by 25 basis points as inflation "
        "shows signs of cooling. The decision was unanimous among board members."
    )

    for label, text in [("FAKE SAMPLE", sample_fake), ("REAL SAMPLE", sample_real)]:
        result = predict(text, model)
        print(f"\n{label}:")
        print(f"  Prediction : {result['emoji']} {result['label']}")
        print(f"  Confidence : {result['confidence']:.2%}")
        print(f"  Fake Prob  : {result['fake_prob']:.2%}")
        print(f"  Real Prob  : {result['real_prob']:.2%}")
