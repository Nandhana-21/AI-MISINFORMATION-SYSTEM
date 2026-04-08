"""
explanation.py
==============
Human-readable explanation layer for model predictions.

Responsibilities
----------------
1. Detect sensationalist / misleading language patterns.
2. Map top model features to highlighted words in the original text.
3. Generate a plain-English explanation paragraph.
"""

import re
from typing import Dict, List, Tuple
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Misleading pattern definitions
# ──────────────────────────────────────────────────────────────────────────────

# Each entry: (regex pattern, human-readable label, severity: "high" | "medium")
MISLEADING_PATTERNS: List[Tuple[str, str, str]] = [
    # Absolute claims
    (r"\b100\s*%\b", "Absolute percentage claim ('100%')", "high"),
    (r"\bguaranteed?\b", "Guarantee language", "high"),
    (r"\bcure[sd]?\b", "Unverified cure claim", "high"),
    (r"\b(miracle|magical|magic)\b", "Miracle/magic language", "high"),
    (r"\bproven\b", "Unsubstantiated 'proven' claim", "medium"),
    # Secrecy / suppression
    (r"\bsecret\b", "Secrecy language", "high"),
    (r"\bhid(den|ing|es?)\b", "Suppression framing", "high"),
    (r"\bcover[- ]?up\b", "Cover-up allegation", "high"),
    (r"\bban(ned)?\b", "Suppression framing ('banned')", "medium"),
    (r"\bsuppressed?\b", "Suppression framing", "high"),
    (r"\bdon'?t want you to know\b", "Suppression framing", "high"),
    # Emotional manipulation
    (r"\bshocking\b", "Emotional shock language", "high"),
    (r"\bbombshell\b", "Sensational framing", "high"),
    (r"\bexplos[ei]ve\b", "Sensational framing", "medium"),
    (r"\bstunning\b", "Emotional amplifier", "medium"),
    (r"\bterrifyin?g\b", "Fear language", "medium"),
    (r"\bfurious\b", "Emotional amplifier", "medium"),
    (r"\bdevastating\b", "Emotional amplifier", "medium"),
    # Urgency bait
    (r"\burgent\b", "Urgency bait", "high"),
    (r"\bbreaking\b", "Urgency framing", "medium"),
    (r"\balert\b", "Urgency bait", "medium"),
    (r"\bact now\b", "Call-to-urgency", "high"),
    # Conspiracy / distrust
    (r"\bdeep state\b", "Conspiracy framing", "high"),
    (r"\bshadow government\b", "Conspiracy framing", "high"),
    (r"\bwhistle ?blower\b", "Unverified inside-source claim", "medium"),
    (r"\binsider\b", "Vague authority claim", "medium"),
    (r"\belite[s]?\b", "Conspiracy framing ('elites')", "medium"),
    (r"\bpharma(ceutical)?\b", "Anti-institution framing", "medium"),
    (r"\bfake news\b", "Delegitimisation language", "medium"),
    # Sensational punctuation / caps
    (r"[A-Z]{4,}", "Excessive capitalisation (shouting)", "medium"),
    (r"!{2,}", "Multiple exclamation marks", "medium"),
    # Specific misleading health claims
    (r"\bno side effects?\b", "Implausible medical claim", "high"),
    (r"\bnaturally cures?\b", "Unverified natural cure claim", "high"),
    (r"\bdetox\b", "Pseudoscientific detox claim", "medium"),
    (r"\balkaline\b", "Pseudoscientific pH claim", "medium"),
    (r"\bquantum\b", "Pseudoscientific quantum claim", "medium"),
]


# ──────────────────────────────────────────────────────────────────────────────
# Pattern detection
# ──────────────────────────────────────────────────────────────────────────────

def detect_misleading_patterns(text: str) -> List[Dict]:
    """
    Scan raw text for pre-defined misleading language patterns.

    Parameters
    ----------
    text : str
        Original (uncleaned) input text.

    Returns
    -------
    list of dicts with keys: pattern, label, severity, matches
    """
    found = []
    for pattern, label, severity in MISLEADING_PATTERNS:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            found.append({
                "pattern": pattern,
                "label": label,
                "severity": severity,
                "matches": list(set(m.strip() for m in matches)),
            })
    return found


def compute_pattern_score(patterns: List[Dict]) -> float:
    """
    Compute a 0–1 suspicion score based on detected patterns.

    High-severity patterns contribute 0.15 each, medium 0.08.
    Score is capped at 1.0.
    """
    score = 0.0
    for p in patterns:
        score += 0.15 if p["severity"] == "high" else 0.08
    return min(score, 1.0)


# ──────────────────────────────────────────────────────────────────────────────
# Keyword highlighting
# ──────────────────────────────────────────────────────────────────────────────

def highlight_keywords(
    text: str,
    fake_words: List[Tuple[str, float]],
    real_words: List[Tuple[str, float]],
) -> str:
    """
    Return an HTML string with top model-feature words highlighted.

    Fake-pushing words → red / orange background.
    Real-pushing words → green background.

    Parameters
    ----------
    text : str
        Original raw input text.
    fake_words : list of (word, score)
    real_words : list of (word, score)

    Returns
    -------
    str — HTML-annotated text
    """
    fake_set = {w.lower() for w, _ in fake_words}
    real_set = {w.lower() for w, _ in real_words}

    tokens = text.split()
    highlighted = []
    for token in tokens:
        clean_tok = re.sub(r"[^a-zA-Z]", "", token).lower()
        if clean_tok in fake_set:
            highlighted.append(
                f'<mark style="background:#ffcccc;border-radius:3px;'
                f'padding:1px 3px;font-weight:bold" title="pushes toward FAKE">'
                f'{token}</mark>'
            )
        elif clean_tok in real_set:
            highlighted.append(
                f'<mark style="background:#ccffcc;border-radius:3px;'
                f'padding:1px 3px;font-weight:bold" title="pushes toward REAL">'
                f'{token}</mark>'
            )
        else:
            highlighted.append(token)
    return " ".join(highlighted)


# ──────────────────────────────────────────────────────────────────────────────
# Natural-language explanation generator
# ──────────────────────────────────────────────────────────────────────────────

def generate_explanation(
    text: str,
    label: str,
    confidence: float,
    proba: np.ndarray,
    patterns: List[Dict],
    fake_words: List[Tuple[str, float]],
    real_words: List[Tuple[str, float]],
) -> str:
    """
    Compose a multi-sentence plain-English explanation for the prediction.

    Parameters
    ----------
    text : str
        Original input text.
    label : str
        'FAKE' or 'REAL'.
    confidence : float
        Probability of the predicted class.
    proba : np.ndarray
        [P(FAKE), P(REAL)].
    patterns : list
        Output of detect_misleading_patterns().
    fake_words : list of (word, score)
        Model features pointing toward FAKE.
    real_words : list of (word, score)
        Model features pointing toward REAL.

    Returns
    -------
    str — multi-paragraph explanation.
    """
    lines = []
    pct = confidence * 100

    # ── Sentence 1: core verdict ──
    if label == "FAKE":
        lines.append(
            f"🔴 **This text is classified as FAKE NEWS with {pct:.1f}% confidence.**"
        )
    else:
        lines.append(
            f"🟢 **This text is classified as REAL NEWS with {pct:.1f}% confidence.**"
        )

    # ── Sentence 2: probability breakdown ──
    lines.append(
        f"The model assigned a {proba[0]*100:.1f}% probability of being fake "
        f"and a {proba[1]*100:.1f}% probability of being real."
    )

    # ── Sentence 3: confidence interpretation ──
    if confidence >= 0.90:
        lines.append("The model is **highly confident** in this assessment.")
    elif confidence >= 0.70:
        lines.append("The model is **moderately confident** in this assessment.")
    else:
        lines.append(
            "The model is **uncertain** — the text shows mixed signals. "
            "Treat this result with extra caution."
        )

    # ── Misleading patterns section ──
    if patterns and label == "FAKE":
        high_patterns = [p for p in patterns if p["severity"] == "high"]
        med_patterns  = [p for p in patterns if p["severity"] == "medium"]

        lines.append("\n**Why this looks suspicious:**")
        if high_patterns:
            hp_labels = "; ".join(p["label"] for p in high_patterns[:4])
            lines.append(f"- **High-risk patterns detected:** {hp_labels}.")
        if med_patterns:
            mp_labels = "; ".join(p["label"] for p in med_patterns[:4])
            lines.append(f"- **Medium-risk patterns detected:** {mp_labels}.")

        all_matches = []
        for p in patterns[:5]:
            all_matches.extend(p["matches"])
        if all_matches:
            match_str = ", ".join(f'"{m}"' for m in list(dict.fromkeys(all_matches))[:6])
            lines.append(
                f"- Flagged words/phrases: {match_str}. "
                "These are commonly found in sensationalised or misleading content."
            )
    elif label == "FAKE" and not patterns:
        lines.append(
            "\nNo obvious sensationalist phrases were found, but the overall "
            "language pattern and vocabulary distribution match fake-news characteristics "
            "learned from training data."
        )

    # ── Feature word section ──
    if fake_words:
        top_fake = ", ".join(f'"{w}"' for w, _ in fake_words[:5])
        lines.append(
            f"\n**Words pushing toward FAKE:** {top_fake}. "
            "These words frequently appear in misinformation."
        )
    if real_words:
        top_real = ", ".join(f'"{w}"' for w, _ in real_words[:5])
        lines.append(
            f"**Words pushing toward REAL:** {top_real}. "
            "These words are more common in credible, factual reporting."
        )

    # ── Advice ──
    if label == "FAKE":
        lines.append(
            "\n💡 **Advice:** Cross-check this story with trusted sources "
            "(Reuters, AP News, BBC, etc.). Look for primary sources, named experts, "
            "and verifiable data before sharing."
        )
    else:
        lines.append(
            "\n✅ **Note:** While this text appears credible, always verify news "
            "independently from multiple reputable sources."
        )

    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Convenience: full explanation bundle
# ──────────────────────────────────────────────────────────────────────────────

def explain(
    text: str,
    label: str,
    confidence: float,
    proba: np.ndarray,
    fake_words: List[Tuple[str, float]],
    real_words: List[Tuple[str, float]],
) -> Dict:
    """
    Produce the full explanation bundle used by the Streamlit app.

    Returns
    -------
    dict with keys:
        explanation_text : str   — markdown explanation
        highlighted_html : str   — HTML with colour-highlighted keywords
        patterns         : list  — detected misleading patterns
        pattern_score    : float — 0-1 suspicion score from patterns
    """
    patterns = detect_misleading_patterns(text)
    pattern_score = compute_pattern_score(patterns)
    explanation_text = generate_explanation(
        text, label, confidence, proba, patterns, fake_words, real_words
    )
    highlighted_html = highlight_keywords(text, fake_words, real_words)

    return {
        "explanation_text": explanation_text,
        "highlighted_html": highlighted_html,
        "patterns": patterns,
        "pattern_score": pattern_score,
    }
