# AI Misinformation Explanation System

A production-quality ML system that classifies news as **FAKE** or **REAL**, provides a confidence score, highlights suspicious keywords, and generates a plain-English explanation.

---

## Project Structure

```
ai_misinfo_system/
├── app.py              # Streamlit UI (main entry point)
├── data_loader.py      # Dataset loading + synthetic data generator
├── preprocessing.py    # Text cleaning + TF-IDF vectorisation
├── model.py            # Training, evaluation, inference
├── explanation.py      # Pattern detection + explanation generator
├── requirements.txt    # Python dependencies
├── data/               # (optional) Place your news.csv here
└── artifacts/          # Auto-created: saved model, vectorizer, confusion matrix
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Add your own dataset

Place a CSV file at `data/news.csv` with two columns:

| text | label |
|------|-------|
| "Breaking: Scientists discover..." | fake |
| "Federal Reserve raises rates..." | real |

Labels can be: `fake`/`real`, `FAKE`/`REAL`, or `0`/`1`.

If no CSV is provided, the system auto-generates a synthetic dataset for demo purposes.

### 3. Run the app

```bash
streamlit run app.py
```

The browser will open automatically at `http://localhost:8501`.

On first launch, the model trains automatically (takes ~5 seconds).

---

## Features

| Feature | Description |
|---------|-------------|
| **Classification** | Logistic Regression or Naive Bayes classifier |
| **Confidence Score** | Probability of prediction (0–100%) |
| **Pattern Detection** | 35+ misleading language patterns (sensationalism, conspiracy, health claims) |
| **Keyword Highlighting** | Red = fake signals, Green = real signals |
| **Plain-English Explanation** | Multi-sentence explanation of WHY a text is fake/real |
| **Model Metrics** | Accuracy, Precision, Recall, F1 on held-out test set |
| **Confusion Matrix** | Visual breakdown of correct/incorrect predictions |
| **Model Persistence** | Model and vectorizer saved to `artifacts/` via pickle |

---

## Training Details

- **Preprocessing**: lowercase → remove URLs/HTML/punctuation → remove stopwords
- **Vectorization**: TF-IDF with unigrams + bigrams, top 10,000 features
- **Model**: Logistic Regression (C=1.0, balanced class weights, max_iter=1000)
- **Split**: 80% train / 20% test, stratified
- **Metrics**: Accuracy, Precision, Recall, F1

---

## Command-line Training (without UI)

You can also train and evaluate from the command line:

```python
from data_loader import load_dataset
from model import train

df = load_dataset("data/news.csv")   # or leave blank for synthetic
results = train(df, model_type="logistic_regression")
print(results["metrics"])
```

---

## Supported Fake News Patterns

The system flags 35+ patterns including:

- **Absolute claims**: "100%", "guaranteed", "proven", "miracle"
- **Secrecy/suppression**: "secret", "hidden", "cover-up", "banned", "suppressed"
- **Emotional manipulation**: "shocking", "bombshell", "terrifying", "furious"
- **Urgency bait**: "urgent", "breaking", "act now"
- **Conspiracy framing**: "deep state", "shadow government", "elites"
- **Pseudoscience**: "detox", "alkaline", "quantum healing"
- **Unverified health claims**: "naturally cures", "no side effects", "cures cancer"

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Model not found | Click "Retrain Model" in sidebar, or run `python model.py` |
| NLTK stopwords missing | Auto-downloaded on first run; check internet connection |
| Low accuracy on your CSV | Ensure labels are `0`/`1` or `fake`/`real`; check for class imbalance |
