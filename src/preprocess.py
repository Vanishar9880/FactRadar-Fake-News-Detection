"""
preprocess.py
-------------
Handles all data loading, cleaning, and preprocessing for the Fake News Detection project.
"""

import re
import string
import logging
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def download_nltk_resources():
    """Download required NLTK resources if not already present."""
    resources = ["stopwords", "punkt", "punkt_tab"]
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            logger.warning(f"Could not download NLTK resource '{resource}': {e}")


def load_data(fake_path: str, true_path: str) -> pd.DataFrame:
    """
    Load Fake and True CSV files, assign labels, and merge into a single DataFrame.

    Args:
        fake_path: Path to Fake.csv
        true_path: Path to True.csv

    Returns:
        Merged DataFrame with a 'label' column (0 = Fake, 1 = True)
    """
    logger.info("Loading datasets...")

    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    # Assign binary labels
    fake_df["label"] = 0  # Fake news
    true_df["label"] = 1  # Real news

    # Merge datasets and shuffle
    df = pd.concat([fake_df, true_df], axis=0).reset_index(drop=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    logger.info(f"Dataset loaded: {len(df)} total articles "
                f"({len(fake_df)} fake, {len(true_df)} real)")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows with missing values in critical text columns.

    Args:
        df: Raw merged DataFrame

    Returns:
        Cleaned DataFrame with no nulls in 'title' or 'text'
    """
    before = len(df)
    df = df.dropna(subset=["title", "text"])
    after = len(df)
    logger.info(f"Removed {before - after} rows with missing values.")
    return df


def clean_text(text: str) -> str:
    """
    Clean a single piece of text:
    - Lowercase
    - Remove URLs
    - Remove punctuation
    - Remove numbers
    - Remove stopwords
    - Strip extra whitespace

    Args:
        text: Raw input string

    Returns:
        Cleaned, processed string
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Tokenize and remove stopwords
    stop_words = set(stopwords.words("english"))
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]

    # Rejoin tokens
    text = " ".join(tokens)

    # Strip extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply full preprocessing pipeline to the merged DataFrame.

    Args:
        df: Merged DataFrame with 'title', 'text', and 'label' columns

    Returns:
        Preprocessed DataFrame with a single 'content' column for modeling
    """
    logger.info("Preprocessing text data...")

    # Combine title and text for richer signal
    df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")

    # Apply text cleaning
    df["content"] = df["content"].apply(clean_text)

    # Remove rows where cleaned content is empty
    df = df[df["content"].str.strip() != ""].reset_index(drop=True)

    # Keep only necessary columns
    df = df[["content", "label"]]

    logger.info(f"Preprocessing complete. Final dataset size: {len(df)} rows.")
    return df


def run_preprocessing(fake_path: str, true_path: str) -> pd.DataFrame:
    """
    Full preprocessing pipeline: load → clean → return.

    Args:
        fake_path: Path to Fake.csv
        true_path: Path to True.csv

    Returns:
        Fully preprocessed DataFrame ready for feature engineering
    """
    download_nltk_resources()
    df = load_data(fake_path, true_path)
    df = handle_missing_values(df)
    df = preprocess_dataframe(df)
    return df


if __name__ == "__main__":
    df = run_preprocessing("../data/Fake.csv", "../data/True.csv")
    print(df.head())
    print(f"\nLabel distribution:\n{df['label'].value_counts()}")
