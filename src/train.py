"""
train.py  (UPGRADED)
--------------------
CHANGES FROM ORIGINAL:
  - Added XGBoost model training alongside existing Logistic Regression
  - Both models share the same TF-IDF vectorizer (fitted once)
  - Saves: lr_model.pkl, xgb_model.pkl, tfidf_vectorizer.pkl
  - Legacy fake_news_model.pkl still saved for backward compatibility
  - All original evaluation/plotting logic preserved
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import run_preprocessing

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ── Original function preserved exactly ──────────────────────────────────────
def build_pipeline() -> Pipeline:
    """Original LR pipeline — preserved for backward compatibility."""
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=100_000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            max_df=0.95,
        )),
        ("clf", LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs", random_state=42,
        )),
    ])
    return pipeline


def evaluate_model(model, X_test, y_test, name="Model") -> dict:
    """Evaluate any sklearn-compatible model. Preserved + name param added."""
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1_score":  f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    logger.info(f"\n{'='*50}\n{name} RESULTS\n{'='*50}")
    logger.info(f"  Accuracy : {metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall   : {metrics['recall']:.4f}")
    logger.info(f"  F1 Score : {metrics['f1_score']:.4f}")
    logger.info("\n" + classification_report(y_test, y_pred, target_names=["Fake", "Real"]))
    return metrics


def plot_confusion_matrix(metrics: dict, output_path: str = None):
    """Original confusion matrix plot — preserved exactly."""
    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Fake", "Real"], yticklabels=["Fake", "Real"], ax=ax)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150)
        logger.info(f"Confusion matrix saved to: {output_path}")
    else:
        plt.show()
    plt.close()


def save_model(model, model_path: str):
    """Original save_model — preserved exactly."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved to: {model_path}")


# ── NEW: Train shared TF-IDF + both models ───────────────────────────────────
def build_tfidf() -> TfidfVectorizer:
    """Shared TF-IDF vectorizer used by both LR and XGBoost."""
    return TfidfVectorizer(
        max_features=100_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
    )


def train(
    fake_path: str = "data/Fake.csv",
    true_path: str = "data/True.csv",
    model_path: str = "models/fake_news_model.pkl",
    test_size: float = 0.2,
) -> dict:
    """
    UPGRADED training pipeline.
    Trains: Logistic Regression + XGBoost on shared TF-IDF features.
    Saves:  fake_news_model.pkl (LR, backward compat)
            lr_model.pkl, xgb_model.pkl, tfidf_vectorizer.pkl (ensemble)
    """
    logger.info("Step 1/5 — Preprocessing data...")
    df = run_preprocessing(fake_path, true_path)
    X, y = df["content"], df["label"]

    logger.info("Step 2/5 — Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # ── Fit shared TF-IDF ────────────────────────────────────────────────────
    logger.info("Step 3/5 — Fitting shared TF-IDF vectorizer...")
    tfidf = build_tfidf()
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf  = tfidf.transform(X_test)

    # ── Train Logistic Regression ─────────────────────────────────────────────
    logger.info("Step 4/5 — Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42)
    lr.fit(X_train_tfidf, y_train)
    lr_metrics = evaluate_model(lr, X_test_tfidf, y_test, "Logistic Regression")

    # ── Train XGBoost ─────────────────────────────────────────────────────────
    logger.info("Step 5/5 — Training XGBoost...")
    xgb = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        use_label_encoder=False, eval_metric="logloss",
        random_state=42, n_jobs=-1,
    )
    xgb.fit(X_train_tfidf, y_train)
    xgb_metrics = evaluate_model(xgb, X_test_tfidf, y_test, "XGBoost")

    # ── Save all artifacts ────────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)

    # Legacy pipeline (backward compat with existing deployment)
    legacy_pipeline = build_pipeline()
    legacy_pipeline.fit(X_train, y_train)
    save_model(legacy_pipeline, model_path)

    # Ensemble artifacts
    save_model(tfidf, "models/tfidf_vectorizer.pkl")
    save_model(lr,    "models/lr_model.pkl")
    save_model(xgb,   "models/xgb_model.pkl")

    plot_confusion_matrix(lr_metrics, output_path="models/confusion_matrix.png")

    logger.info("\n✅ All models saved successfully.")
    return lr_metrics


if __name__ == "__main__":
    metrics = train(
        fake_path="data/Fake.csv",
        true_path="data/True.csv",
        model_path="models/fake_news_model.pkl",
    )
    print(f"\n✅ Training complete! LR F1 Score: {metrics['f1_score']:.4f}")