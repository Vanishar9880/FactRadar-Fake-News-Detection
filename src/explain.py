"""
explain.py  (NEW FILE)
----------------------
Provides LIME-based explainability for fake news predictions.
Highlights words that most contributed to FAKE or REAL classification.
Designed to work with the shared TF-IDF vectorizer.
"""

import re
import logging
import numpy as np
import pandas as pd

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import clean_text, download_nltk_resources

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Known sensationalist / misinformation trigger words
FAKE_SIGNAL_WORDS = {
    "breaking", "shocking", "secret", "miracle", "exposed", "leaked",
    "banned", "censored", "hidden", "conspiracy", "truth", "proof",
    "share", "delete", "wake", "urgent", "alert", "warning", "exclusive",
    "bombshell", "stunning", "unbelievable", "incredible", "hoax",
    "deep state", "mainstream media", "fake", "rigged", "fraud",
    "corruption", "silenced", "suppressed", "globalist", "elites",
}

REAL_SIGNAL_WORDS = {
    "according", "officials", "reported", "statement", "confirmed",
    "announced", "reuters", "associated press", "spokesperson",
    "government", "president", "minister", "parliament", "court",
    "study", "research", "scientists", "published", "journal",
    "percent", "billion", "million", "policy", "legislation",
}


def get_lime_explanation(text: str, artifacts: dict, num_features: int = 15) -> dict:
    """
    Generate LIME explanation for a prediction.

    Args:
        text         : Raw article text
        artifacts    : Output of load_ensemble_models() containing tfidf + lr
        num_features : Number of top features to return

    Returns:
        {
          top_fake_words  : [(word, weight), ...],   # words pushing toward FAKE
          top_real_words  : [(word, weight), ...],   # words pushing toward REAL
          html_highlight  : str,                     # HTML with colored words
          explanation_df  : pd.DataFrame,
        }
    """
    try:
        from lime.lime_text import LimeTextExplainer
    except ImportError:
        logger.error("LIME not installed. Run: pip install lime")
        return _fallback_explanation(text)

    if not artifacts.get("tfidf") or not artifacts.get("lr"):
        logger.warning("TF-IDF or LR not available — using fallback explanation.")
        return _fallback_explanation(text)

    download_nltk_resources()
    cleaned = clean_text(text)

    # Prediction function for LIME (takes list of texts, returns probabilities)
    def predict_proba_fn(texts):
        vecs  = artifacts["tfidf"].transform([clean_text(t) for t in texts])
        return artifacts["lr"].predict_proba(vecs)

    explainer = LimeTextExplainer(class_names=["FAKE", "REAL"], random_state=42)

    try:
        explanation = explainer.explain_instance(
            text,
            predict_proba_fn,
            num_features=num_features,
            num_samples=300,
        )
    except Exception as e:
        logger.warning(f"LIME explanation failed: {e}")
        return _fallback_explanation(text)

    # Parse explanation into fake/real word lists
    exp_list = explanation.as_list()
    fake_words, real_words = [], []

    for word, weight in exp_list:
        if weight < 0:  # Negative = pushes toward FAKE (class 0)
            fake_words.append((word, abs(weight)))
        else:           # Positive = pushes toward REAL (class 1)
            real_words.append((word, weight))

    fake_words.sort(key=lambda x: x[1], reverse=True)
    real_words.sort(key=lambda x: x[1], reverse=True)

    # Build highlighted HTML
    html = _build_highlight_html(text, fake_words[:8], real_words[:8])

    # DataFrame for chart
    all_words = (
        [(w, -s, "FAKE") for w, s in fake_words[:8]] +
        [(w,  s, "REAL") for w, s in real_words[:8]]
    )
    df = pd.DataFrame(all_words, columns=["word", "weight", "direction"])
    df = df.sort_values("weight")

    return {
        "top_fake_words": fake_words[:8],
        "top_real_words": real_words[:8],
        "html_highlight": html,
        "explanation_df": df,
        "method": "LIME",
    }


def _fallback_explanation(text: str) -> dict:
    """
    Rule-based fallback explanation when LIME is unavailable.
    Scans for known sensationalist and credible signal words.
    """
    words        = re.findall(r'\b\w+\b', text.lower())
    fake_found   = [(w, 0.8) for w in words if w in FAKE_SIGNAL_WORDS][:8]
    real_found   = [(w, 0.8) for w in words if w in REAL_SIGNAL_WORDS][:8]

    # Deduplicate
    fake_found = list({w: s for w, s in fake_found}.items())
    real_found = list({w: s for w, s in real_found}.items())

    html = _build_highlight_html(text, fake_found, real_found)

    all_words = (
        [(w, -s, "FAKE") for w, s in fake_found] +
        [(w,  s, "REAL") for w, s in real_found]
    )
    df = pd.DataFrame(all_words, columns=["word", "weight", "direction"]) if all_words else pd.DataFrame()

    return {
        "top_fake_words": fake_found,
        "top_real_words": real_found,
        "html_highlight": html,
        "explanation_df": df,
        "method": "Rule-based (LIME fallback)",
    }


def _build_highlight_html(text: str, fake_words: list, real_words: list) -> str:
    """
    Build HTML string with suspicious words highlighted red
    and credible words highlighted green.
    """
    fake_set = {w.lower() for w, _ in fake_words}
    real_set = {w.lower() for w, _ in real_words}

    # Tokenize preserving spaces
    tokens = re.findall(r'\S+|\s+', text)
    html_parts = []

    for token in tokens:
        word_lower = token.lower().strip()
        if word_lower in fake_set:
            html_parts.append(
                f'<mark style="background:#ef444433; color:#fca5a5; '
                f'border-radius:4px; padding:1px 4px; font-weight:600;" '
                f'title="Suspicious word">{token}</mark>'
            )
        elif word_lower in real_set:
            html_parts.append(
                f'<mark style="background:#10b98133; color:#6ee7b7; '
                f'border-radius:4px; padding:1px 4px; font-weight:600;" '
                f'title="Credibility signal">{token}</mark>'
            )
        else:
            html_parts.append(token)

    return "".join(html_parts)