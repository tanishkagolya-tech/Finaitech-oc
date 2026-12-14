"""
FinSight Analyst Agent (Week 10).

Hand-built tool-calling loop (reason -> call tool -> observe -> answer),
the pattern LangGraph formalizes. The router is rule-based because no LLM
runtime is installed locally (Ollama needs ~4GB; disk-constrained) — the
tool interface is identical when an LLM drives selection. Every numeric
claim in the answer comes from a tool output (never invented), and the
answer cites which tools were called.
"""
from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from paths import DB_PATH, MODEL_PATH, DOCS_DIR  # noqa: E402
from risk import historical_var, sharpe_ratio, detect_regimes, regime_summary  # noqa: E402
from rag import DocumentStore, guardrail_check, snippet_text, DISCLAIMER
from sentiment import LexiconScorer

# Load fraud model lazily (joblib pickle from Week 3-4)
_MODEL = None


def _load_fraud_model():
    global _MODEL
    if _MODEL is None:
        import joblib
        _MODEL = joblib.load(MODEL_PATH)
    return _MODEL


def load_prices(symbol: str) -> pd.Series:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        "SELECT date, close FROM prices WHERE symbol=? ORDER BY date",
        conn, params=[symbol], parse_dates=["date"])
    conn.close()
    return df.set_index("date")["close"]


def tool_get_market_stats(symbol: str = "BTC-USD") -> dict:
    p = load_prices(symbol)
    lr = np.log(p / p.shift(1)).dropna()
    return {
        "symbol": symbol,
        "latest_close": round(float(p.iloc[-1]), 2),
        "latest_date": str(p.index[-1].date()),
        "var_95_pct": round(historical_var(lr, 0.95) * 100, 2),
        "sharpe": round(sharpe_ratio(lr), 3),
        "ann_vol_pct": round(float(lr.std() * np.sqrt(365) * 100), 1),
    }


def tool_get_volatility_regime(symbol: str = "BTC-USD") -> dict:
    p = load_prices(symbol)
    regimes = detect_regimes(p, n_regimes=3)
    current = regimes.iloc[-1]["regime_name"]
    return {"symbol": symbol, "current_regime": current,
            "summary": regime_summary(regimes)}


def tool_get_sentiment(headlines: list[str]) -> dict:
    lex = LexiconScorer()
    scores = [lex.score(h) for h in headlines]
    avg = float(np.mean(scores)) if scores else 0.0
    label = "positive" if avg >= 0.05 else ("negative" if avg <= -0.05 else "neutral")
    return {"n_headlines": len(headlines), "avg_compound": round(avg, 3), "label": label}


_QUERY_EXPANSIONS = {
    "eth": "ethereum ether",
    "ethereum": "eth ether",
    "ether": "ethereum eth",
    "btc": "bitcoin",
    "bitcoin": "btc",
}


def _expand_query_terms(query: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", query.lower())
    terms = list(tokens)
    for tok in tokens:
        terms += _QUERY_EXPANSIONS.get(tok, "").split()
    return terms


_STOPWORDS = {
    "what", "is", "the", "a", "an", "do", "does", "how", "why", "in", "on",
    "of", "to", "and", "or", "are", "was", "were", "be", "been", "it", "its",
    "this", "that", "these", "those", "for", "with", "as", "at", "by", "from",
    "can", "could", "should", "will", "would", "explain", "tell", "me",
    "please", "about",
}


def tool_search_documents(query: str, k: int = 3) -> list[dict]:
    if not hasattr(tool_search_documents, "_store"):
        store = DocumentStore()
        for fp in sorted(DOCS_DIR.glob("*.txt")):
            store.add_documents([(fp.read_text(encoding="utf-8"), fp.stem)])
        tool_search_documents._store = store
    # Strip stop words so they can't satisfy the relevance guard or swamp
    # BM25 (e.g. "is" appears in nearly every chunk).
    terms = [t for t in _expand_query_terms(query) if t not in _STOPWORDS]
    if not terms:
        terms = _expand_query_terms(query)
    res = tool_search_documents._store.search(" ".join(terms), k=k, method="hybrid")
    # Relevance guard: drop chunks sharing no term with the (expanded) query.
    # With zero vocabulary overlap TF-IDF/BM25 score everything 0 and the
    # hybrid ranker returns arbitrary chunks (e.g. "eth" never appears in
    # the docs, which say "Ethereum"/"ether").
    return [r for r in res
            if any(re.search(rf"\b{re.escape(t)}\b", r["text"].lower()) for t in terms)]


def tool_score_transaction(features: dict) -> dict:
    bundle = _load_fraud_model()
    cols = bundle["features"]
    x = pd.DataFrame([[float(features.get(c, 0.0)) for c in cols]], columns=cols)
    proba = float(bundle["model"].predict_proba(x)[0, 1])
    thr = float(bundle["threshold"])
    return {"fraud_probability": round(proba, 4), "threshold": thr,
            "is_flagged": bool(proba >= thr), "model": bundle["model_name"]}


TOOLS = {
    "get_market_stats": tool_get_market_stats,
    "get_volatility_regime": tool_get_volatility_regime,
    "get_sentiment": tool_get_sentiment,
    "search_documents": tool_search_documents,
    "score_transaction": tool_score_transaction,
}


def route(question: str) -> list[str]:
    """Intent routing (LLM-free stand-in; LangGraph/LLM drops in here)."""
    q = question.lower()
    tools = []
    if any(w in q for w in ["price", "latest", "value", "stats", "var", "sharpe", "stats"]):
        tools.append("get_market_stats")
    if any(w in q for w in ["volatil", "regime", "calm", "turbulent", "risk"]):
        tools.append("get_volatility_regime")
    if any(w in q for w in ["sentiment", "news", "headline", "mood"]):
        tools.append("get_sentiment")
    if any(w in q for w in ["document", "whitepaper", "sec", "regulation",
                            "how does", "what is", "explain", "why"]):
        tools.append("search_documents")
    if any(w in q for w in ["fraud", "transaction", "score this"]):
        tools.append("score_transaction")
    return tools or ["search_documents"]


HEADLINE_POOL = [
    "Bitcoin surges to record high as institutional adoption grows",
    "Ethereum rallies on positive regulatory approval news",
    "Crypto market crashes on hack fears and panic selloff",
    "Bitcoin fears grow as exchange breach triggers liquidations",
]


def answer_question(question: str) -> dict:
    """Full agent loop: guardrail -> route -> call tools -> compose cited answer."""
    allowed, refusal = guardrail_check(question)
    if not allowed:
        return {"question": question, "blocked": True, "answer": refusal,
                "tools_used": [], "citations": []}

    symbol = "ETH-USD" if "eth" in question.lower() else "BTC-USD"
    tool_names = route(question)
    observations, citations = {}, []

    for name in tool_names:
        if name == "get_market_stats":
            observations[name] = tool_get_market_stats(symbol)
        elif name == "get_volatility_regime":
            observations[name] = tool_get_volatility_regime(symbol)
        elif name == "get_sentiment":
            observations[name] = tool_get_sentiment(HEADLINE_POOL)
        elif name == "search_documents":
            res = tool_search_documents(question)
            observations[name] = res
            citations += [r["citation"] for r in res]
        elif name == "score_transaction":
            obs = {"note": "Provide features via /fraud/score endpoint; "
                           "agent demo uses zero-vector scoring"}
            observations[name] = obs

    # Compose answer ONLY from observations
    lines = []
    for name, obs in observations.items():
        if name == "get_market_stats":
            lines.append(
                f"{obs['symbol']} latest close ${obs['latest_close']:,.2f} "
                f"({obs['latest_date']}). Daily VaR95 = {obs['var_95_pct']}%, "
                f"annualized vol = {obs['ann_vol_pct']}%, Sharpe = {obs['sharpe']}.")
        elif name == "get_volatility_regime":
            lines.append(f"Current volatility regime for {obs['symbol']}: {obs['current_regime']}.")
        elif name == "get_sentiment":
            lines.append(f"News sentiment (n={obs['n_headlines']}): {obs['label']} "
                         f"(avg compound {obs['avg_compound']}).")
        elif name == "search_documents":
            if not obs:
                lines.append("No relevant document found in the knowledge base "
                             "for this question.")
            for r in obs[:2]:
                lines.append(f"{snippet_text(r['text'], 220)} {r['citation']}")
        elif name == "score_transaction":
            lines.append(obs["note"])

    answer = "\n".join(lines) + "\n\n" + DISCLAIMER
    return {"question": question, "blocked": False, "answer": answer,
            "tools_used": tool_names, "citations": citations,
            "observations": {k: (v if not isinstance(v, list) else f"<{len(v)} chunks>")
                             for k, v in observations.items()}}
