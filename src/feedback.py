"""
feedback.py  (NEW FILE)
-----------------------
Handles user feedback storage after each prediction.
Writes to feedback.csv for future retraining.
"""

import os
import csv
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

FEEDBACK_PATH    = "feedback.csv"
FEEDBACK_COLUMNS = [
    "timestamp", "article_preview", "prediction",
    "confidence", "user_feedback", "model_version"
]


def save_feedback(
    article_text: str,
    prediction: str,
    confidence: float,
    user_feedback: str,   # "correct" or "incorrect"
    model_version: str = "ensemble_v1",
    feedback_path: str = FEEDBACK_PATH,
):
    """
    Append one feedback row to feedback.csv.

    Args:
        article_text  : Full article text (stored as 200-char preview)
        prediction    : "FAKE" or "REAL"
        confidence    : Float 0–1
        user_feedback : "correct" or "incorrect"
        model_version : Model version string for tracking
        feedback_path : Path to feedback CSV
    """
    file_exists = os.path.exists(feedback_path)

    row = {
        "timestamp":       datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "article_preview": article_text[:200].replace("\n", " "),
        "prediction":      prediction,
        "confidence":      f"{confidence:.4f}",
        "user_feedback":   user_feedback,
        "model_version":   model_version,
    }

    with open(feedback_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FEEDBACK_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    logger.info(f"Feedback saved: {prediction} → {user_feedback}")


def load_feedback(feedback_path: str = FEEDBACK_PATH):
    """Load all feedback as a pandas DataFrame."""
    import pandas as pd
    if not os.path.exists(feedback_path):
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)
    return pd.read_csv(feedback_path)


def get_feedback_stats(feedback_path: str = FEEDBACK_PATH) -> dict:
    """Compute summary statistics from feedback.csv."""
    df = load_feedback(feedback_path)
    if df.empty:
        return {
            "total": 0, "correct": 0, "incorrect": 0,
            "accuracy": 0.0, "fake_count": 0, "real_count": 0,
        }
    total     = len(df)
    correct   = (df["user_feedback"] == "correct").sum()
    incorrect = (df["user_feedback"] == "incorrect").sum()
    return {
        "total":      total,
        "correct":    int(correct),
        "incorrect":  int(incorrect),
        "accuracy":   round(correct / total * 100, 1) if total else 0.0,
        "fake_count": int((df["prediction"] == "FAKE").sum()),
        "real_count": int((df["prediction"] == "REAL").sum()),
    }