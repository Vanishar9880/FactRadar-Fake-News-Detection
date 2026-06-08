"""
retrain.py  (NEW FILE)
----------------------
Manual retraining script that merges feedback.csv with original data
and retrains the ensemble models.

Usage:
    python retrain.py

Does NOT run automatically — only when explicitly executed.
"""

import os
import sys
import pickle
import logging
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.preprocess import run_preprocessing, clean_text, download_nltk_resources
from src.feedback   import load_feedback, FEEDBACK_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_feedback_as_training_data(feedback_path: str = FEEDBACK_PATH) -> pd.DataFrame:
    """
    Convert feedback.csv into training rows.
    Only uses rows where user confirmed prediction was CORRECT.
    """
    df = load_feedback(feedback_path)
    if df.empty:
        logger.info("No feedback data found.")
        return pd.DataFrame()

    # Only use confirmed correct predictions
    confirmed = df[df["user_feedback"] == "correct"].copy()
    confirmed["label"]   = (confirmed["prediction"] == "REAL").astype(int)
    confirmed["content"] = confirmed["article_preview"].apply(clean_text)
    confirmed = confirmed[confirmed["content"].str.strip() != ""]

    logger.info(f"Loaded {len(confirmed)} confirmed feedback rows for retraining.")
    return confirmed[["content", "label"]]


def retrain(
    fake_path:     str = "data/Fake.csv",
    true_path:     str = "data/True.csv",
    feedback_path: str = FEEDBACK_PATH,
    models_dir:    str = "models",
):
    """
    Full retrain pipeline:
      1. Load original data
      2. Merge with confirmed feedback
      3. Retrain TF-IDF + LR + XGBoost
      4. Evaluate and save
    """
    download_nltk_resources()

    # ── Step 1: Load original data ────────────────────────────────────────
    logger.info("Step 1/4 — Loading original dataset...")
    original_df = run_preprocessing(fake_path, true_path)
    logger.info(f"Original dataset: {len(original_df)} rows")

    # ── Step 2: Merge feedback ────────────────────────────────────────────
    logger.info("Step 2/4 — Merging feedback data...")
    feedback_df = load_feedback_as_training_data(feedback_path)

    if not feedback_df.empty:
        merged_df = pd.concat([original_df, feedback_df], ignore_index=True)
        merged_df = merged_df.sample(frac=1, random_state=42).reset_index(drop=True)
        logger.info(f"Merged dataset: {len(merged_df)} rows "
                    f"(+{len(feedback_df)} from feedback)")
    else:
        merged_df = original_df
        logger.info("No feedback to merge — retraining on original data only.")

    X, y = merged_df["content"], merged_df["label"]

    # ── Step 3: Split ─────────────────────────────────────────────────────
    logger.info("Step 3/4 — Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Step 4: Train ─────────────────────────────────────────────────────
    logger.info("Step 4/4 — Training models...")

    tfidf = TfidfVectorizer(
        max_features=50_000, ngram_range=(1, 2),
        sublinear_tf=True, min_df=2, max_df=0.95,
    )
    X_train_t = tfidf.fit_transform(X_train)
    X_test_t  = tfidf.transform(X_test)

    lr = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42)
    lr.fit(X_train_t, y_train)

    xgb = XGBClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1,
        eval_metric="logloss", random_state=42, n_jobs=-1,
    )
    xgb.fit(X_train_t, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────
    for name, model in [("LR", lr), ("XGBoost", xgb)]:
        acc = accuracy_score(y_test, model.predict(X_test_t))
        logger.info(f"{name} accuracy after retrain: {acc:.4f}")
        print(classification_report(y_test, model.predict(X_test_t),
                                    target_names=["Fake", "Real"]))

    # ── Save ──────────────────────────────────────────────────────────────
    os.makedirs(models_dir, exist_ok=True)
    for obj, fname in [
        (tfidf, "tfidf_vectorizer.pkl"),
        (lr,    "lr_model.pkl"),
        (xgb,   "xgb_model.pkl"),
    ]:
        path = os.path.join(models_dir, fname)
        with open(path, "wb") as f:
            pickle.dump(obj, f)
        logger.info(f"Saved: {path}")

    logger.info("\n✅ Retraining complete. Restart Streamlit app to use new models.")


if __name__ == "__main__":
    print("=" * 60)
    print("  FactRadar — Manual Retraining Script")
    print("  This will retrain LR + XGBoost on original + feedback data.")
    print("=" * 60)
    confirm = input("\nProceed with retraining? (yes/no): ").strip().lower()
    if confirm == "yes":
        retrain()
    else:
        print("Retraining cancelled.")