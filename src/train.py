"""
train.py
--------
Trains a Logistic Regression model on TF-IDF features for fake news detection.
Evaluates performance and saves the trained pipeline as a pickle file.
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
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.pipeline import Pipeline

# Adjust path for running directly vs as a module
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import run_preprocessing

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_pipeline() -> Pipeline:
    """
    Build a scikit-learn Pipeline:
      TF-IDF Vectorizer → Logistic Regression

    Returns:
        Untrained sklearn Pipeline
    """
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=100_000,    # Vocabulary size cap
            ngram_range=(1, 2),      # Unigrams and bigrams
            sublinear_tf=True,       # Apply log normalization to TF
            min_df=2,                # Ignore terms appearing in < 2 docs
            max_df=0.95,             # Ignore very common terms
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    return pipeline


def evaluate_model(model: Pipeline, X_test: pd.Series, y_test: pd.Series) -> dict:
    """
    Evaluate a trained model and print metrics.

    Args:
        model: Trained sklearn Pipeline
        X_test: Test features (raw text)
        y_test: Ground truth labels

    Returns:
        Dictionary of evaluation metrics
    """
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1_score":  f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    logger.info("\n" + "=" * 50)
    logger.info("MODEL EVALUATION RESULTS")
    logger.info("=" * 50)
    logger.info(f"  Accuracy : {metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall   : {metrics['recall']:.4f}")
    logger.info(f"  F1 Score : {metrics['f1_score']:.4f}")
    logger.info("\nClassification Report:")
    logger.info("\n" + classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

    return metrics


def plot_confusion_matrix(metrics: dict, output_path: str = None):
    """
    Plot and optionally save a confusion matrix heatmap.

    Args:
        metrics: Dictionary from evaluate_model containing 'confusion_matrix'
        output_path: Optional file path to save the plot
    """
    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fake", "Real"],
        yticklabels=["Fake", "Real"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)
        logger.info(f"Confusion matrix saved to: {output_path}")
    else:
        plt.show()

    plt.close()


def save_model(model: Pipeline, model_path: str):
    """
    Serialize the trained pipeline to disk using pickle.

    Args:
        model: Trained sklearn Pipeline
        model_path: Destination file path (e.g., 'models/fake_news_model.pkl')
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved to: {model_path}")


def train(
    fake_path: str = "data/Fake.csv",
    true_path: str = "data/True.csv",
    model_path: str = "models/fake_news_model.pkl",
    test_size: float = 0.2,
) -> dict:
    """
    Full training pipeline:
      Preprocess → Split → Train → Evaluate → Save

    Args:
        fake_path: Path to Fake.csv
        true_path: Path to True.csv
        model_path: Where to save the trained model
        test_size: Fraction of data reserved for testing

    Returns:
        Dictionary of evaluation metrics
    """
    # Step 1: Preprocess data
    logger.info("Step 1/4 — Preprocessing data...")
    df = run_preprocessing(fake_path, true_path)

    X = df["content"]
    y = df["label"]

    # Step 2: Train/test split (stratified to preserve class balance)
    logger.info("Step 2/4 — Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Step 3: Build and train the pipeline
    logger.info("Step 3/4 — Training Logistic Regression model...")
    model = build_pipeline()
    model.fit(X_train, y_train)
    logger.info("Training complete.")

    # Step 4: Evaluate
    logger.info("Step 4/4 — Evaluating model...")
    metrics = evaluate_model(model, X_test, y_test)

    # Save confusion matrix plot
    plot_confusion_matrix(metrics, output_path="models/confusion_matrix.png")

    # Save model
    save_model(model, model_path)

    return metrics


if __name__ == "__main__":
    metrics = train(
        fake_path="data/Fake.csv",
        true_path="data/True.csv",
        model_path="models/fake_news_model.pkl",
    )
    print(f"\n✅ Training complete! F1 Score: {metrics['f1_score']:.4f}")
