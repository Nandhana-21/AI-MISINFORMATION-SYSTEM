"""
model.py
========
Model training, evaluation, persistence, and inference.

Architecture
------------
  Raw text
    → clean_text()             (preprocessing.py)
    → TF-IDF transform         (fitted vectorizer)
    → Logistic Regression      (sklearn)
    → probability + label

Everything that touches the disk lives under artifacts/.
"""

import pickle
from pathlib import Path
from typing import Dict, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for servers / Streamlit
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)

from preprocessing import (
    preprocess_dataset, fit_vectorizer, transform_texts,
    save_vectorizer, load_vectorizer, clean_text,
    VECTORIZER_PATH,
)

# ── Paths ──────────────────────────────────────────────────────────────────
ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "classifier.pkl"
CONFUSION_MATRIX_PATH = ARTIFACTS_DIR / "confusion_matrix.png"

# ── Label mapping ──────────────────────────────────────────────────────────
ID2LABEL = {0: "FAKE", 1: "REAL"}
LABEL2ID = {"FAKE": 0, "REAL": 1}


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────

def train(
    df: pd.DataFrame,
    model_type: str = "logistic_regression",
    test_size: float = 0.20,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Full training pipeline: clean → vectorise → split → train → evaluate.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset with 'text' and 'label' columns.
    model_type : str
        'logistic_regression' or 'naive_bayes'.
    test_size : float
        Fraction held out for evaluation.
    random_state : int
        Reproducibility seed.

    Returns
    -------
    dict with keys: model, vectorizer, metrics, X_test, y_test, y_pred
    """
    # 1. Clean & extract features/labels
    cleaned_texts, labels = preprocess_dataset(df)

    # 2. Train / test split (stratified to maintain class ratio)
    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        cleaned_texts, labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    print(f"[Model] Train: {len(X_train_txt)} | Test: {len(X_test_txt)}")

    # 3. Fit TF-IDF on training data only (prevent data leakage)
    vectorizer = fit_vectorizer(X_train_txt)
    X_train = transform_texts(vectorizer, X_train_txt)
    X_test = transform_texts(vectorizer, X_test_txt)

    # 4. Build classifier
    clf = _build_classifier(model_type, random_state)
    print(f"[Model] Training {clf.__class__.__name__} …")
    clf.fit(X_train, y_train)

    # 5. Evaluate
    y_pred = clf.predict(X_test)
    metrics = _compute_metrics(y_test, y_pred)
    _print_metrics(metrics, model_type)

    # 6. Persist artifacts
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    save_vectorizer(vectorizer)
    _save_model(clf)
    _save_confusion_matrix(y_test, y_pred)

    # 7. Sample predictions (printed to console)
    _print_sample_predictions(X_test_txt, y_test, y_pred, n=5)

    return {
        "model": clf,
        "vectorizer": vectorizer,
        "metrics": metrics,
        "X_test_txt": X_test_txt,
        "y_test": y_test,
        "y_pred": y_pred,
    }


def _build_classifier(model_type: str, random_state: int):
    """Instantiate the chosen classifier."""
    if model_type == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_type == "naive_bayes":
        # MultinomialNB needs non-negative features;
        # TF-IDF values are always ≥ 0 so this is safe.
        return MultinomialNB(alpha=0.1)
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. "
                         "Choose 'logistic_regression' or 'naive_bayes'.")


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ──────────────────────────────────────────────────────────────────────────────

def _compute_metrics(y_true, y_pred) -> Dict[str, float]:
    """Return a dict of standard classification metrics."""
    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
    }


def _print_metrics(metrics: Dict[str, float], model_type: str) -> None:
    print("\n" + "=" * 50)
    print(f"  Model: {model_type.replace('_', ' ').title()}")
    print("=" * 50)
    for k, v in metrics.items():
        print(f"  {k.capitalize():<12}: {v:.4f}  ({v*100:.2f}%)")
    print("=" * 50 + "\n")


def _save_confusion_matrix(y_true, y_pred) -> None:
    """Generate and save a confusion-matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["FAKE", "REAL"],
        yticklabels=["FAKE", "REAL"],
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close(fig)
    print(f"[Model] Confusion matrix saved → {CONFUSION_MATRIX_PATH}")


def _print_sample_predictions(texts, y_true, y_pred, n: int = 5) -> None:
    """Print a handful of test examples with their true/predicted labels."""
    print("\n── Sample Predictions ─────────────────────────────────────")
    indices = np.random.default_rng(0).choice(len(texts), size=min(n, len(texts)), replace=False)
    for idx in indices:
        snippet = str(list(texts)[idx])[:90].replace("\n", " ")
        true_lbl  = ID2LABEL[int(list(y_true)[idx])]
        pred_lbl  = ID2LABEL[int(y_pred[idx])]
        match = "✓" if true_lbl == pred_lbl else "✗"
        print(f"  {match} True={true_lbl:<4}  Pred={pred_lbl:<4}  │ {snippet}…")
    print("─" * 60 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Persistence
# ──────────────────────────────────────────────────────────────────────────────

def _save_model(clf) -> None:
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    print(f"[Model] Classifier saved → {MODEL_PATH}")


def load_model():
    """Load the trained classifier from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run training first."
        )
    with open(MODEL_PATH, "rb") as f:
        clf = pickle.load(f)
    print(f"[Model] Classifier loaded from {MODEL_PATH}")
    return clf


def model_exists() -> bool:
    """Return True if both model and vectorizer artifacts are on disk."""
    return MODEL_PATH.exists() and VECTORIZER_PATH.exists()


# ──────────────────────────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────────────────────────

def predict_single(
    text: str,
    clf=None,
    vectorizer=None,
) -> Tuple[str, float, np.ndarray]:
    """
    Predict the label for a single raw text string.

    Parameters
    ----------
    text : str
        Raw (uncleaned) input text.
    clf : fitted classifier, optional
        If None, loaded from disk.
    vectorizer : fitted TfidfVectorizer, optional
        If None, loaded from disk.

    Returns
    -------
    (label: str, confidence: float, probabilities: np.ndarray)
        label        — 'FAKE' or 'REAL'
        confidence   — probability of the predicted class (0–1)
        probabilities — [P(FAKE), P(REAL)]
    """
    if clf is None:
        clf = load_model()
    if vectorizer is None:
        vectorizer = load_vectorizer()

    # Clean and vectorise
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])

    # Predict
    pred_int = int(clf.predict(X)[0])
    proba = clf.predict_proba(X)[0]   # [P(0), P(1)]
    confidence = float(proba[pred_int])
    label = ID2LABEL[pred_int]

    return label, confidence, proba


def get_top_features(
    text: str,
    clf=None,
    vectorizer=None,
    top_n: int = 10,
) -> Tuple[list, list]:
    """
    Return the top-N most influential words for the given text.

    Works for Logistic Regression (uses coef_) and Naive Bayes
    (uses feature_log_prob_).

    Returns
    -------
    (fake_words, real_words) — lists of (word, score) tuples
    """
    if clf is None:
        clf = load_model()
    if vectorizer is None:
        vectorizer = load_vectorizer()

    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])

    feature_names = np.array(vectorizer.get_feature_names_out())
    present_mask = np.asarray(X.todense()).flatten() > 0
    present_features = feature_names[present_mask]
    present_scores   = np.asarray(X.todense()).flatten()[present_mask]

    # Get per-feature contribution toward each class
    if hasattr(clf, "coef_"):
        # Logistic Regression: coef_[0] is for class 1 (REAL)
        coefs = clf.coef_[0]
        contributions = {}
        for feat, tfidf_val in zip(present_features, present_scores):
            if feat in vectorizer.vocabulary_:
                idx = vectorizer.vocabulary_[feat]
                contributions[feat] = coefs[idx] * tfidf_val
    elif hasattr(clf, "feature_log_prob_"):
        # Naive Bayes: log P(feature | class)
        log_prob_fake = clf.feature_log_prob_[0]
        log_prob_real = clf.feature_log_prob_[1]
        contributions = {}
        for feat, tfidf_val in zip(present_features, present_scores):
            if feat in vectorizer.vocabulary_:
                idx = vectorizer.vocabulary_[feat]
                # Positive → pushes toward REAL, negative → toward FAKE
                contributions[feat] = (log_prob_real[idx] - log_prob_fake[idx]) * tfidf_val
    else:
        return [], []

    sorted_contribs = sorted(contributions.items(), key=lambda x: x[1])
    fake_words = [(w, abs(s)) for w, s in sorted_contribs[:top_n] if s < 0]
    real_words = [(w, abs(s)) for w, s in sorted_contribs[-top_n:] if s > 0]

    return fake_words, real_words
