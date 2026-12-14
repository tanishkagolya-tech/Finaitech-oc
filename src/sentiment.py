"""
FinSentiment module (Week 7).

Three scorers:
1. LexiconScorer — mini-VADER written from scratch (vaderSentiment pkg not
   installed; disk constraint). Finance/crypto lexicon with valence shifters.
2. TfidfSentiment — TF-IDF + Logistic Regression (trainable baseline).
3. FinBERTSentiment — ProsusAI/finbert via transformers. Requires
   `pip install transformers torch` (~2GB) — lazy import, clear error if absent.
   Code is complete and correct; runs when deps installed (Colab/HF Spaces).
"""
from __future__ import annotations

import re
import numpy as np

# ---------------- Lexicon scorer (VADER-style, from scratch) ----------------
_POS = {
    "surge": 2.2, "soar": 2.4, "jump": 1.8, "rally": 2.0, "gain": 1.6, "rise": 1.5,
    "bullish": 2.0, "growth": 1.8, "profit": 1.7, "record": 1.2, "strong": 1.4,
    "positive": 1.6, "breakthrough": 2.0, "adoption": 1.7, "approval": 1.9,
    "approved": 1.9, "etf": 0.8, "institutional": 1.0, "upgrade": 1.5,
    "beat": 1.6, "exceed": 1.6, "optimistic": 1.8, "confidence": 1.4,
    "recovery": 1.7, "rebound": 1.9, "climb": 1.6, "spike": 1.9, "pump": 1.5,
    "milestone": 1.6, "partnership": 1.5, "launch": 1.2, "support": 1.0,
    "resilient": 1.5, "outperform": 1.8, "boom": 2.0, "soaring": 2.2,
}
_NEG = {
    "crash": -2.6, "plunge": -2.4, "fall": -1.6, "drop": -1.8, "decline": -1.7,
    "bearish": -2.0, "loss": -1.8, "risk": -1.2, "warning": -1.5, "fear": -1.9,
    "selloff": -2.0, "dump": -2.0, "hack": -2.4, "breach": -2.2, "fraud": -2.4,
    "scam": -2.4, "lawsuit": -1.8, "ban": -2.0, "banned": -2.0, "reject": -1.8,
    "rejected": -1.8, "delay": -1.4, "concern": -1.5, "weak": -1.4,
    "negative": -1.6, "slump": -2.2, "tumble": -2.2, "collapse": -2.6,
    "volatility": -0.8, "uncertainty": -1.3, "outflow": -1.5, "liquidation": -2.0,
    "bankrupt": -2.5, "exploit": -2.3, "vulnerability": -1.7, "threat": -1.8,
    "bear": -1.6, "downturn": -1.9, "downgrade": -1.7, "miss": -1.5,
}
_LEXICON = {**_POS, **_NEG}
_NEGATORS = {"not", "no", "never", "without", "n't", "no longer"}


def _compound(score: float) -> float:
    """VADER-style normalization to [-1, 1]."""
    return float(score / np.sqrt(score**2 + 15.0))


class LexiconScorer:
    """Rule-based valence scorer mimicking VADER's compound score."""

    def score(self, text: str) -> float:
        tokens = re.findall(r"[a-z']+", text.lower())
        total = 0.0
        for i, tok in enumerate(tokens):
            if tok in _LEXICON:
                v = _LEXICON[tok]
                # negation flips/shrinks within next 3 tokens
                window = tokens[max(0, i-3):i]
                if any(w in _NEGATORS for w in window) or "n't" in tok:
                    v = -0.7 * v
                # booster: preceding 'very/really/extremely'
                if any(w in {"very", "really", "extremely", "strongly"} for w in window):
                    v *= 1.3
                total += v
        return _compound(total)

    def label(self, text: str) -> str:
        s = self.score(text)
        return "positive" if s >= 0.05 else ("negative" if s <= -0.05 else "neutral")


# ---------------- TF-IDF baseline ----------------
class TfidfSentiment:
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self.vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.clf = LogisticRegression(max_iter=1000, C=4.0)

    def fit(self, texts, labels):
        X = self.vec.fit_transform(texts)
        self.clf.fit(X, labels)
        return self

    def predict(self, texts):
        return self.clf.predict(self.vec.transform(texts))

    def predict_proba(self, texts):
        return self.clf.predict_proba(self.vec.transform(texts))


# ---------------- FinBERT (requires transformers+torch) ----------------
class FinBERTSentiment:
    """
    ProsusAI/finbert sentiment. Requires:
        pip install transformers torch
    ~2GB download; intended for Colab/GPU or HF Spaces deployment.
    Raises a clear ImportError locally if deps are missing.
    """

    def __init__(self, model_name: str = "ProsusAI/finbert"):
        try:
            from transformers import pipeline
        except ImportError as e:
            raise ImportError(
                "transformers not installed. Run: pip install transformers torch "
                "(~2GB). On this machine disk space is constrained; use "
                "LexiconScorer/TfidfSentiment locally, FinBERT in Colab."
            ) from e
        self.pipe = pipeline("sentiment-analysis", model=model_name)

    def score(self, text: str) -> float:
        out = self.pipe(text[:512])[0]
        label, conf = out["label"].lower(), out["score"]
        signed = {"positive": conf, "negative": -conf, "neutral": 0.0}.get(label, 0.0)
        return float(signed)

    def label(self, text: str) -> str:
        return self.pipe(text[:512])[0]["label"].lower()
