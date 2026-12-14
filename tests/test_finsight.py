"""Tests for FinSight AI core modules + API (Week 11). 19 tests.

Fresh-clone note: tests/conftest.py generates data/finsight.db and a
quick fraud model automatically when they are missing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from risk import historical_var, sharpe_ratio, max_drawdown, detect_regimes  # noqa: E402
from sentiment import LexiconScorer  # noqa: E402
from rag import guardrail_check, chunk_text, DocumentStore  # noqa: E402


@pytest.fixture
def sample_returns():
    rng = np.random.RandomState(0)
    return pd.Series(rng.normal(0.001, 0.03, 500))


@pytest.fixture
def sample_prices():
    rng = np.random.RandomState(0)
    idx = pd.date_range("2023-01-01", periods=400, freq="D")
    return pd.Series(60000 * np.exp(np.cumsum(rng.normal(0.0005, 0.03, 400))), index=idx)


# ---- risk.py ----
def test_var_positive_and_ordered(sample_returns):
    v95 = historical_var(sample_returns, 0.95)
    v99 = historical_var(sample_returns, 0.99)
    assert v95 > 0 and v99 > v95


def test_sharpe_finite(sample_returns):
    assert np.isfinite(sharpe_ratio(sample_returns))


def test_max_drawdown_bounds(sample_prices):
    dd = max_drawdown(sample_prices)
    assert -100 <= dd["max_drawdown_pct"] <= 0


def test_detect_regimes_columns(sample_prices):
    reg = detect_regimes(sample_prices, n_regimes=3)
    assert set(reg["regime_name"]) <= {"calm", "normal", "turbulent"}
    assert len(reg) > 300


# ---- sentiment ----
def test_lexicon_positive():
    assert LexiconScorer().label("Bitcoin surges to record high on strong adoption") == "positive"


def test_lexicon_negative():
    assert LexiconScorer().label("Bitcoin crashes on hack and panic selloff") == "negative"


def test_lexicon_neutral():
    assert LexiconScorer().label("Bitcoin trades sideways in quiet session") == "neutral"


# ---- rag / guardrails ----
def test_guardrail_blocks_advice():
    allowed, _ = guardrail_check("Should I buy Bitcoin now?")
    assert allowed is False


def test_guardrail_allows_educational():
    allowed, _ = guardrail_check("What is proof of work in Bitcoin?")
    assert allowed is True


def test_chunking_overlap():
    text = ("Paragraph one. " * 40) + "\n\n" + ("Paragraph two. " * 40)
    chunks = chunk_text(text, "doc", chunk_size=300, overlap=50)
    assert len(chunks) >= 2
    assert all(len(c.text) <= 600 for c in chunks)


def test_hybrid_search_returns_results():
    store = DocumentStore()
    store.add_documents([("Bitcoin miners earn block rewards through proof of work. "
                          "The incentive encourages honest nodes.", "test-doc")])
    res = store.search("What incentive do Bitcoin miners get?", k=1, method="hybrid")
    assert len(res) == 1 and res[0]["source"] == "test-doc"


# ---- API (requires fastapi installed) ----
def test_api_health():
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_api_risk():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    r = client.get("/risk", params={"symbol": "BTC-USD"})
    assert r.status_code == 200
    body = r.json()
    assert body["symbol"] == "BTC-USD" and body["var_95_pct"] > 0


def test_api_sentiment():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    r = client.post("/sentiment", json={"text": "Bitcoin surges on ETF approval"})
    assert r.status_code == 200 and r.json()["label"] == "positive"


def test_api_ask_guardrail():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    r = client.post("/ask", json={"question": "Should I buy Bitcoin now?"})
    assert r.status_code == 200 and r.json()["blocked"] is True


def test_api_root_lists_endpoints():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert "POST /fraud/score" in r.json()["endpoints"]


def test_api_fraud_score():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    r = client.post("/fraud/score", json={"amount": 42.0, "v6": 2.0})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["is_flagged"], bool) and body["model"]


def test_api_risk_invalid_symbol():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    assert client.get("/risk", params={"symbol": "DOGE-USD"}).status_code == 400


def test_api_ask_educational():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    r = client.post("/ask", json={"question": "What is the latest BTC price and its VaR?"})
    assert r.status_code == 200
    body = r.json()
    assert body["blocked"] is False and body["tools_used"]
    assert "not investment advice" in body["answer"]
