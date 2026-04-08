"""
app.py
======
Streamlit front-end for the AI Misinformation Explanation System.

Run with:
    streamlit run app.py

On first launch the model is trained automatically using a synthetic dataset.
To use your own data: place a CSV file with 'text' and 'label' columns at
data/news.csv and restart the app.
"""

import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st

# ── Page config must be first Streamlit call ──────────────────────────────
st.set_page_config(
    page_title="AI Misinformation Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Local imports ──────────────────────────────────────────────────────────
from data_loader import load_dataset
from model import (
    train, load_model, load_vectorizer, model_exists,
    predict_single, get_top_features,
    CONFUSION_MATRIX_PATH,
)
from explanation import explain

# ──────────────────────────────────────────────────────────────────────────────
# Custom CSS  (dark editorial look)
# ──────────────────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@300;400;500;600&display=swap');

/* ── Root theme ── */
:root {
    --bg-primary:    #0d0f14;
    --bg-card:       #161920;
    --bg-input:      #1e2128;
    --accent-fake:   #ff4d4d;
    --accent-real:   #22c55e;
    --accent-blue:   #3b82f6;
    --text-primary:  #f0f2f5;
    --text-muted:    #6b7280;
    --border:        #2d3039;
    --radius:        10px;
    --font-display:  'Syne', sans-serif;
    --font-body:     'Inter', sans-serif;
    --font-mono:     'IBM Plex Mono', monospace;
}

/* ── Base overrides ── */
.stApp {
    background-color: var(--bg-primary) !important;
    font-family: var(--font-body);
    color: var(--text-primary);
}
.block-container { padding-top: 2rem !important; max-width: 1100px; }

/* ── Header ── */
.app-header {
    text-align: center;
    padding: 2.5rem 1rem 2rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.app-header h1 {
    font-family: var(--font-display);
    font-size: 2.8rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #f0f2f5 0%, #94a3b8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.app-header .subtitle {
    font-size: 0.95rem;
    color: var(--text-muted);
    margin-top: 0.5rem;
    font-weight: 300;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* ── Card ── */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem;
    margin-bottom: 1.2rem;
}
.card-title {
    font-family: var(--font-display);
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.8rem;
}

/* ── Verdict banner ── */
.verdict-fake {
    background: linear-gradient(135deg, #2d1010 0%, #3d1515 100%);
    border: 1.5px solid var(--accent-fake);
    border-radius: var(--radius);
    padding: 1.5rem 2rem;
    text-align: center;
    margin-bottom: 1rem;
}
.verdict-real {
    background: linear-gradient(135deg, #0a2010 0%, #0f3020 100%);
    border: 1.5px solid var(--accent-real);
    border-radius: var(--radius);
    padding: 1.5rem 2rem;
    text-align: center;
    margin-bottom: 1rem;
}
.verdict-label {
    font-family: var(--font-display);
    font-size: 2.4rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    margin: 0;
}
.verdict-fake .verdict-label  { color: var(--accent-fake); }
.verdict-real .verdict-label  { color: var(--accent-real); }
.verdict-confidence {
    font-family: var(--font-mono);
    font-size: 1.1rem;
    margin-top: 0.3rem;
    opacity: 0.85;
}

/* ── Progress bar override ── */
div[data-testid="stProgress"] > div > div {
    height: 10px !important;
    border-radius: 5px !important;
}

/* ── Metric cards ── */
.metric-row { display: flex; gap: 1rem; margin-bottom: 1rem; flex-wrap: wrap; }
.metric-card {
    flex: 1; min-width: 120px;
    background: var(--bg-input);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem;
    text-align: center;
}
.metric-card .m-val {
    font-family: var(--font-mono);
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--accent-blue);
}
.metric-card .m-lbl {
    font-size: 0.7rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.2rem;
}

/* ── Pattern tags ── */
.tag-high {
    display: inline-block;
    background: #2d1010;
    border: 1px solid var(--accent-fake);
    color: #ff8080;
    font-size: 0.72rem;
    font-family: var(--font-mono);
    padding: 2px 8px;
    border-radius: 4px;
    margin: 3px;
}
.tag-medium {
    display: inline-block;
    background: #1a1a0a;
    border: 1px solid #ca8a04;
    color: #fbbf24;
    font-size: 0.72rem;
    font-family: var(--font-mono);
    padding: 2px 8px;
    border-radius: 4px;
    margin: 3px;
}

/* ── Highlighted text box ── */
.highlight-box {
    background: var(--bg-input);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.2rem 1.4rem;
    font-size: 0.92rem;
    line-height: 1.7;
    color: var(--text-primary);
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background-color: var(--bg-card) !important;
    border-right: 1px solid var(--border);
}

/* ── Button ── */
.stButton > button {
    background: var(--accent-blue) !important;
    color: white !important;
    font-family: var(--font-display) !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.04em !important;
    border: none !important;
    border-radius: var(--radius) !important;
    padding: 0.6rem 2rem !important;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

/* ── Text area ── */
textarea {
    background-color: var(--bg-input) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-body) !important;
    font-size: 0.92rem !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
</style>
"""

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

EXAMPLE_INPUTS = {
    "Fake: miracle cure": (
        "SHOCKING: Scientists discover 100% guaranteed cure for all diseases using "
        "a secret ancient herb that Big Pharma desperately wants BANNED. "
        "Doctors are furious and the government is hiding this from you!"
    ),
    "Fake: conspiracy": (
        "BREAKING: Bombshell leaked documents PROVE that the deep state shadow "
        "government has been secretly controlling every major election for decades. "
        "Whistleblower reveals the shocking truth elites don't want you to know."
    ),
    "Real: economic report": (
        "The Federal Reserve raised interest rates by 25 basis points on Wednesday, "
        "citing persistent inflation pressures. Fed Chair stated that further "
        "adjustments will depend on incoming economic data, including employment "
        "figures and consumer price indices."
    ),
    "Real: science news": (
        "A new study published in Nature Medicine found that regular aerobic exercise "
        "reduces the risk of cardiovascular disease by approximately 35 percent. "
        "Researchers tracked 12,000 participants over five years across multiple "
        "clinical sites."
    ),
}


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load (or train) the model and vectorizer, cached for the session."""
    if not model_exists():
        st.info("⚙️ First run — training model on synthetic dataset …", icon="🔧")
        df = load_dataset(filepath="data/news.csv")
        result = train(df, model_type="logistic_regression")
        return result["model"], result["vectorizer"], result["metrics"]
    else:
        clf = load_model()
        vec = load_vectorizer()
        return clf, vec, None


def render_metric_cards(metrics: dict):
    cols = st.columns(4)
    labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
    keys   = ["accuracy", "precision", "recall", "f1"]
    for col, lbl, key in zip(cols, labels, keys):
        val = metrics.get(key, 0)
        col.markdown(
            f'<div class="metric-card">'
            f'<div class="m-val">{val*100:.1f}%</div>'
            f'<div class="m-lbl">{lbl}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Main App
# ──────────────────────────────────────────────────────────────────────────────

def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Header
    st.markdown(
        """
        <div class="app-header">
          <h1>🔍 AI Misinformation Detector</h1>
          <div class="subtitle">Powered by TF-IDF · Logistic Regression · Pattern Analysis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")

        model_type = st.selectbox(
            "Classifier",
            ["logistic_regression", "naive_bayes"],
            format_func=lambda x: x.replace("_", " ").title(),
        )

        retrain_btn = st.button("🔄 Retrain Model")
        st.divider()

        st.markdown("### 📋 Example Inputs")
        for label, text in EXAMPLE_INPUTS.items():
            if st.button(label, key=f"ex_{label}"):
                st.session_state["input_text"] = text

        st.divider()
        st.markdown(
            '<p style="font-size:0.75rem;color:#6b7280;">'
            'Red highlights → pushes toward FAKE<br>'
            'Green highlights → pushes toward REAL<br>'
            'Pattern tags → sensationalist language</p>',
            unsafe_allow_html=True,
        )

    # ── Load / retrain ────────────────────────────────────────────────────────
    if retrain_btn:
        st.cache_resource.clear()
        with st.spinner("Training model …"):
            df = load_dataset(filepath="data/news.csv")
            result = train(df, model_type=model_type)
            clf, vec, metrics = result["model"], result["vectorizer"], result["metrics"]
        st.success("✅ Model retrained successfully!")
        st.session_state["metrics"] = metrics
    else:
        with st.spinner("Loading model …"):
            clf, vec, metrics = load_artifacts()

    if metrics:
        st.session_state["metrics"] = metrics

    # ── Input area ────────────────────────────────────────────────────────────
    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.markdown('<div class="card-title">📝 Input Text</div>', unsafe_allow_html=True)
        default_text = st.session_state.get("input_text", "")
        user_text = st.text_area(
            label="",
            value=default_text,
            height=180,
            placeholder="Paste a news headline, article excerpt, or statement here …",
            key="text_input",
        )

        analyze_btn = st.button("🔎 Analyze Text", use_container_width=True)

    with col_right:
        st.markdown('<div class="card-title">📊 Model Performance</div>', unsafe_allow_html=True)
        if "metrics" in st.session_state:
            render_metric_cards(st.session_state["metrics"])
        else:
            st.caption("Train the model to see metrics.")

        if CONFUSION_MATRIX_PATH.exists():
            with st.expander("🗂️ Confusion Matrix", expanded=False):
                st.image(str(CONFUSION_MATRIX_PATH), use_column_width=True)

    st.divider()

    # ── Analysis ──────────────────────────────────────────────────────────────
    if analyze_btn:
        text = user_text.strip()
        if not text:
            st.warning("⚠️ Please enter some text to analyze.")
            st.stop()

        if len(text.split()) < 3:
            st.warning("⚠️ Please enter at least a few words for a meaningful analysis.")
            st.stop()

        with st.spinner("Analyzing …"):
            # Predict
            label, confidence, proba = predict_single(text, clf=clf, vectorizer=vec)
            fake_words, real_words   = get_top_features(text, clf=clf, vectorizer=vec, top_n=8)

            # Explain
            bundle = explain(text, label, confidence, proba, fake_words, real_words)

        # ── Verdict ──────────────────────────────────────────────────────────
        verdict_class = "verdict-fake" if label == "FAKE" else "verdict-real"
        icon = "🔴" if label == "FAKE" else "🟢"
        st.markdown(
            f'<div class="{verdict_class}">'
            f'<div class="verdict-label">{icon} {label}</div>'
            f'<div class="verdict-confidence">Confidence: {confidence*100:.1f}%</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Confidence bar
        bar_color = "#ff4d4d" if label == "FAKE" else "#22c55e"
        st.progress(float(confidence))

        # ── Three-column detail ───────────────────────────────────────────────
        c1, c2, c3 = st.columns(3, gap="medium")

        with c1:
            st.markdown('<div class="card-title">📈 Probability Breakdown</div>', unsafe_allow_html=True)
            st.metric("🔴 FAKE", f"{proba[0]*100:.1f}%")
            st.progress(float(proba[0]))
            st.metric("🟢 REAL", f"{proba[1]*100:.1f}%")
            st.progress(float(proba[1]))

        with c2:
            st.markdown('<div class="card-title">⚠️ Misleading Patterns</div>', unsafe_allow_html=True)
            patterns = bundle["patterns"]
            if patterns:
                tags_html = ""
                for p in patterns:
                    css = "tag-high" if p["severity"] == "high" else "tag-medium"
                    for m in p["matches"][:2]:
                        tags_html += f'<span class="{css}">{m}</span>'
                st.markdown(tags_html, unsafe_allow_html=True)
                score = bundle["pattern_score"]
                st.caption(f"Suspicion score: {score*100:.0f}/100")
                st.progress(min(float(score), 1.0))
            else:
                st.caption("No obvious sensationalist patterns detected.")

        with c3:
            st.markdown('<div class="card-title">🔑 Top Influential Words</div>', unsafe_allow_html=True)
            if fake_words:
                st.markdown("**→ Fake signals:**")
                for w, s in fake_words[:4]:
                    st.markdown(
                        f'<span style="color:#ff8080;font-family:monospace">{w}</span> '
                        f'<span style="color:#6b7280;font-size:0.75rem">({s:.3f})</span>',
                        unsafe_allow_html=True,
                    )
            if real_words:
                st.markdown("**→ Real signals:**")
                for w, s in real_words[:4]:
                    st.markdown(
                        f'<span style="color:#22c55e;font-family:monospace">{w}</span> '
                        f'<span style="color:#6b7280;font-size:0.75rem">({s:.3f})</span>',
                        unsafe_allow_html=True,
                    )

        # ── Highlighted text ─────────────────────────────────────────────────
        st.markdown('<div class="card-title" style="margin-top:1rem">🖍️ Keyword Highlights</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="highlight-box">{bundle["highlighted_html"]}</div>',
            unsafe_allow_html=True,
        )
        st.caption("🔴 Red = pushes toward FAKE   🟢 Green = pushes toward REAL")

        # ── Explanation ───────────────────────────────────────────────────────
        st.markdown('<div class="card-title" style="margin-top:1rem">📋 Full Explanation</div>', unsafe_allow_html=True)
        with st.container():
            st.markdown(bundle["explanation_text"])

    else:
        # Welcome state
        st.markdown(
            """
            <div style="text-align:center;padding:3rem;color:#6b7280;">
                <div style="font-size:3rem">🔍</div>
                <div style="font-family:'Syne',sans-serif;font-size:1.1rem;margin-top:0.5rem">
                    Paste any news text and click <strong style="color:#f0f2f5">Analyze Text</strong>
                </div>
                <div style="font-size:0.85rem;margin-top:0.5rem">
                    Or pick an example from the sidebar →
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
