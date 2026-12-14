"""
RAG module (Weeks 8-9).

Retrieval: TF-IDF cosine ("vector") + BM25, fused with Reciprocal Rank Fusion.
NOTE: sentence-transformers/ChromaDB need torch (~2GB) — not installed here
(disk). TF-IDF vectors stand in for dense embeddings; the interface
(DocumentStore.search) is identical when swapped for ChromaDB embeddings
in Colab/HF Spaces. BM25 via rank_bm25 if available else pure-python impl.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DISCLAIMER = ("Disclaimer: FinSight AI is an analysis and learning tool, not "
              "investment advice. It does not predict prices or recommend "
              "buying or selling any asset.")


def snippet_text(text: str, limit: int = 350) -> str:
    """Collapse whitespace and truncate at a sentence/word boundary (no mid-word cuts)."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    sentence_end = cut.rfind(". ")
    if sentence_end >= limit * 0.5:
        return cut[:sentence_end + 1]
    return cut[:cut.rfind(" ")] + "..."

_ADVICE_PATTERNS = [
    r"should i (buy|sell|invest)",
    r"will (bitcoin|btc|ethereum|eth) (go up|rise|crash|reach)",
    r"price prediction",
    r"buy (bitcoin|btc) (now|today)",
    r"invest in (bitcoin|btc|ethereum|eth)",
    r"guaranteed (profit|return)",
    r"best coin to buy",
    r"when (will|should) .* (moon|pump)",
]


def guardrail_check(question: str) -> tuple[bool, str]:
    """Return (allowed, reason). Blocks personalized investment advice."""
    q = question.lower()
    for pat in _ADVICE_PATTERNS:
        if re.search(pat, q):
            return False, ("I can't provide investment advice or price predictions. "
                           "FinSight AI analyzes risk, sentiment, and documents — "
                           "it does not recommend buying or selling. " + DISCLAIMER)
    return True, ""


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int
    metadata: dict = field(default_factory=dict)


def chunk_text(text: str, source: str, chunk_size: int = 800,
               overlap: int = 150) -> list[Chunk]:
    """Character-based chunking with overlap (paragraph-aware-ish)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 1 <= chunk_size:
            buf = (buf + "\n" + p).strip()
        else:
            if buf:
                chunks.append(buf)
            # carry overlap tail, starting at a word boundary (no mid-word cuts)
            tail = buf[-overlap:] if overlap else ""
            if " " in tail:
                tail = tail[tail.find(" ") + 1:]
            buf = (tail + "\n" + p).strip() if tail else p
            while len(buf) > chunk_size * 1.5:  # very long paragraph: hard split
                piece = buf[:chunk_size]
                if " " in piece:
                    piece = piece[:piece.rfind(" ")]
                chunks.append(piece)
                rest = buf[chunk_size - overlap:]
                buf = rest[rest.find(" ") + 1:] if " " in rest else rest
    if buf:
        chunks.append(buf)
    return [Chunk(text=c, source=source, chunk_id=i) for i, c in enumerate(chunks)]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Pure-python BM25 (rank-bm25 package not required)."""
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [_tokenize(d) for d in docs]
        self.N = len(docs)
        self.avgdl = np.mean([len(d) for d in self.docs]) if self.N else 0
        self.k1, self.b = k1, b
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {t: math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)
                    for t, n in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = _tokenize(query)
        out = np.zeros(self.N)
        for i, doc in enumerate(self.docs):
            tf = Counter(doc)
            dl = len(doc)
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = self.idf.get(t, 0.0)
                f = tf[t]
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = s
        return out


class DocumentStore:
    """Hybrid retrieval over chunks: TF-IDF cosine + BM25, RRF fusion."""

    def __init__(self):
        self.chunks: list[Chunk] = []
        self.vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2),
                                          stop_words="english")
        self.matrix = None
        self.bm25: BM25 | None = None

    def add_documents(self, texts_with_source: list[tuple[str, str]]):
        for text, source in texts_with_source:
            self.chunks.extend(chunk_text(text, source))
        self._index()

    def _index(self):
        texts = [c.text for c in self.chunks]
        self.matrix = self.vectorizer.fit_transform(texts)
        self.bm25 = BM25(texts)

    def search(self, query: str, k: int = 5, method: str = "hybrid") -> list[dict]:
        if not self.chunks:
            return []
        results = []
        if method in ("vector", "hybrid"):
            qv = self.vectorizer.transform([query])
            vec_scores = cosine_similarity(qv, self.matrix)[0]
        else:
            vec_scores = np.zeros(len(self.chunks))
        if method in ("bm25", "hybrid"):
            bm_scores = self.bm25.scores(query)
        else:
            bm_scores = np.zeros(len(self.chunks))

        if method == "vector":
            order = np.argsort(-vec_scores)[:k]
            scores = vec_scores
        elif method == "bm25":
            order = np.argsort(-bm_scores)[:k]
            scores = bm_scores
        else:  # hybrid: Reciprocal Rank Fusion
            def rrf(s):
                ranks = np.empty(len(s), dtype=float)
                order_idx = np.argsort(-s)
                ranks[order_idx] = np.arange(1, len(s) + 1)
                return 1.0 / (60.0 + ranks)
            fused = rrf(vec_scores) + rrf(bm_scores)
            order = np.argsort(-fused)[:k]
            scores = fused

        for rank, idx in enumerate(order, 1):
            c = self.chunks[idx]
            results.append({
                "rank": rank, "chunk_id": c.chunk_id, "source": c.source,
                "text": c.text[:600], "score": round(float(scores[idx]), 4),
                "citation": f"[{c.source}#chunk{c.chunk_id}]",
            })
        return results


def generate_answer(question: str, retrieved: list[dict]) -> str:
    """
    Extractive generation: composes an answer from retrieved chunks with
    citations. Swap-in point for Ollama/Gemini: pass retrieved context to the
    LLM with a grounded prompt. Offline extractive mode guarantees no
    hallucinated facts — every sentence traces to a cited chunk.
    """
    allowed, refusal = guardrail_check(question)
    if not allowed:
        return refusal
    if not retrieved:
        return ("No relevant documents found in the knowledge base for this "
                "question. " + DISCLAIMER)
    parts = []
    for r in retrieved[:3]:
        snippet = snippet_text(r["text"], 350)
        parts.append(f"{snippet} {r['citation']}")
    answer = "Based on the retrieved documents:\n\n" + "\n\n".join(parts)
    return answer + "\n\n" + DISCLAIMER
