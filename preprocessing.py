"""
preprocessing.py
================
Text cleaning and TF-IDF vectorisation pipeline.
All transformations are deterministic and invertible to token lists for
explanation purposes.
"""

import re
import string
import pickle
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

# ── Optional NLTK stopwords (graceful fallback) ────────────────────────────
try:
    import nltk
    # Download quietly if not already present
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt", quiet=True)
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words("english"))
except Exception:
    # Minimal English stop-word list as fallback
    STOPWORDS = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
        "your", "yours", "yourself", "yourselves", "he", "him", "his",
        "himself", "she", "her", "hers", "herself", "it", "its", "itself",
        "they", "them", "their", "theirs", "themselves", "what", "which",
        "who", "whom", "this", "that", "these", "those", "am", "is", "are",
        "was", "were", "be", "been", "being", "have", "has", "had", "having",
        "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
        "or", "because", "as", "until", "while", "of", "at", "by", "for",
        "with", "about", "against", "between", "into", "through", "during",
        "before", "after", "above", "below", "to", "from", "up", "down",
        "in", "out", "on", "off", "over", "under", "again", "further",
        "then", "once", "here", "there", "when", "where", "why", "how",
        "all", "both", "each", "few", "more", "most", "other", "some",
        "such", "no", "nor", "not", "only", "own", "same", "so", "than",
        "too", "very", "s", "t", "can", "will", "just", "don", "should",
        "now", "d", "ll", "m", "o", "re", "ve", "y", "ain", "aren",
        "couldn", "didn", "doesn", "hadn", "hasn", "haven", "isn", "ma",
        "mightn", "mustn", "needn", "shan", "shouldn", "wasn", "weren",
        "won", "wouldn",
    }

# ── Paths ──────────────────────────────────────────────────────────────────
ARTIFACTS_DIR = Path("artifacts")
VECTORIZER_PATH = ARTIFACTS_DIR / "tfidf_vectorizer.pkl"


# ──────────────────────────────────────────────────────────────────────────────
# Text cleaning
# ──────────────────────────────────────────────────────────────────────────────

def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """
    Full cleaning pipeline for a single string.

    Steps
    -----
    1. Lowercase
    2. Remove URLs
    3. Remove HTML tags
    4. Remove punctuation & digits
    5. Collapse whitespace
    6. Remove stopwords (optional)

    Parameters
    ----------
    text : str
        Raw input text.
    remove_stopwords : bool
        Whether to strip common English stop-words.

    Returns
    -------
    str
        Cleaned text string.
    """
    if not isinstance(text, str):
        text = str(text)

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # 3. Remove HTML/XML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # 4. Remove punctuation and digits
    text = text.translate(str.maketrans("", "", string.punctuation + string.digits))

    # 5. Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # 6. Remove stopwords
    if remove_stopwords:
        tokens = text.split()
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
        text = " ".join(tokens)

    return text


def clean_series(series: pd.Series, remove_stopwords: bool = True) -> pd.Series:
    """Apply clean_text to an entire pandas Series."""
    return series.apply(lambda t: clean_text(t, remove_stopwords=remove_stopwords))


def tokenize(text: str) -> List[str]:
    """Return a list of cleaned tokens from raw text (no stop-word removal)."""
    cleaned = clean_text(text, remove_stopwords=False)
    return [t for t in cleaned.split() if t]


# ──────────────────────────────────────────────────────────────────────────────
# TF-IDF Vectoriser
# ──────────────────────────────────────────────────────────────────────────────

def build_vectorizer(
    max_features: int = 10_000,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """
    Create a TF-IDF vectoriser with sensible defaults.

    Parameters
    ----------
    max_features : int
        Vocabulary size cap.
    ngram_range : tuple
        Unigrams + bigrams by default.
    min_df : int
        Ignore terms that appear in fewer than `min_df` documents.
    sublinear_tf : bool
        Apply log(1 + tf) scaling.

    Returns
    -------
    TfidfVectorizer
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"\b[a-zA-Z]{2,}\b",  # letters only, ≥2 chars
    )


def fit_vectorizer(texts: pd.Series, **kwargs) -> TfidfVectorizer:
    """
    Fit a new TF-IDF vectoriser on a Series of *already-cleaned* texts.

    Parameters
    ----------
    texts : pd.Series
        Cleaned document strings.
    **kwargs
        Forwarded to build_vectorizer().

    Returns
    -------
    TfidfVectorizer (fitted)
    """
    vectorizer = build_vectorizer(**kwargs)
    vectorizer.fit(texts)
    print(f"[Preprocessing] Vectorizer fitted. Vocabulary size: {len(vectorizer.vocabulary_):,}")
    return vectorizer


def transform_texts(vectorizer: TfidfVectorizer, texts: pd.Series):
    """
    Transform a cleaned text Series into a sparse TF-IDF matrix.

    Returns
    -------
    scipy.sparse.csr_matrix
    """
    return vectorizer.transform(texts)


def save_vectorizer(vectorizer: TfidfVectorizer, path: Path = VECTORIZER_PATH) -> None:
    """Persist the fitted vectoriser to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"[Preprocessing] Vectorizer saved → {path}")


def load_vectorizer(path: Path = VECTORIZER_PATH) -> TfidfVectorizer:
    """Load a previously saved vectoriser from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Vectorizer not found at {path}. Train the model first.")
    with open(path, "rb") as f:
        vectorizer = pickle.load(f)
    print(f"[Preprocessing] Vectorizer loaded from {path}")
    return vectorizer


# ──────────────────────────────────────────────────────────────────────────────
# Full preprocessing pipeline (fit + transform)
# ──────────────────────────────────────────────────────────────────────────────

def preprocess_dataset(
    df: pd.DataFrame,
) -> Tuple[pd.Series, pd.Series]:
    """
    Clean and return texts + labels from a raw DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must have 'text' and 'label' columns.

    Returns
    -------
    (cleaned_texts, labels) as pandas Series
    """
    print("[Preprocessing] Cleaning text …")
    cleaned = clean_series(df["text"])
    labels = df["label"].astype(int)

    # Sanity check: drop empty rows after cleaning
    mask = cleaned.str.strip().str.len() > 0
    dropped = (~mask).sum()
    if dropped:
        print(f"[Preprocessing] Dropped {dropped} empty documents after cleaning.")
    cleaned = cleaned[mask].reset_index(drop=True)
    labels = labels[mask].reset_index(drop=True)

    return cleaned, labels
