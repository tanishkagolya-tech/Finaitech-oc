"""
FinSight AI API (Week 11).
Endpoints: GET /health, POST /fraud/score, GET /risk, POST /sentiment, POST /ask
No secrets: model path + DB path from env with safe defaults; no API keys used.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent import answer_question, tool_score_transaction  # noqa: E402
from paths import DB_PATH  # noqa: E402
from risk import (historical_var, sharpe_ratio, detect_regimes,  # noqa: E402
                  regime_summary, annualized_volatility)
from sentiment import LexiconScorer  # noqa: E402

app = FastAPI(title="FinSight AI", version="1.0.0",
              description="Crypto & fintech risk intelligence. Analysis tool — not investment advice.")

LEX = LexiconScorer()
_DB_HINT = ("Database not found. Run: python src/generate_synthetic_data.py "
            "&& python src/regen_fraud_data.py && python src/setup_db.py")


def _load_prices(symbol: str) -> pd.Series:
    import sqlite3
    if symbol not in ("BTC-USD", "ETH-USD"):
        raise HTTPException(400, "symbol must be BTC-USD or ETH-USD")
    if not DB_PATH.exists():
        raise HTTPException(503, _DB_HINT)
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        "SELECT date, close FROM prices WHERE symbol=? ORDER BY date",
        conn, params=[symbol], parse_dates=["date"])
    conn.close()
    if df.empty:
        raise HTTPException(404, f"No price data for {symbol}")
    return df.set_index("date")["close"]


class FraudScoreRequest(BaseModel):
    time_seconds: float = 0.0
    amount: float = Field(..., ge=0, description="Transaction amount")
    v1: float = 0.0; v2: float = 0.0; v3: float = 0.0; v4: float = 0.0; v5: float = 0.0
    v6: float = 0.0; v7: float = 0.0; v8: float = 0.0; v9: float = 0.0; v10: float = 0.0
    v11: float = 0.0; v12: float = 0.0; v13: float = 0.0; v14: float = 0.0; v15: float = 0.0
    v16: float = 0.0; v17: float = 0.0; v18: float = 0.0; v19: float = 0.0; v20: float = 0.0
    v21: float = 0.0; v22: float = 0.0; v23: float = 0.0; v24: float = 0.0; v25: float = 0.0
    v26: float = 0.0; v27: float = 0.0; v28: float = 0.0

    def to_features(self) -> dict:
        return self.model_dump()


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)


@app.get("/")
def root():
    return {
        "service": "finsight-ai",
        "description": "Crypto & fintech risk intelligence — analysis tool, not investment advice.",
        "endpoints": {
            "GET /health": "liveness + disclaimer",
            "GET /risk?symbol=BTC-USD": "VaR, Sharpe, annualized vol, current regime (BTC-USD | ETH-USD)",
            "POST /fraud/score": "score a transaction {amount, v1..v28} -> fraud probability + flag",
            "POST /sentiment": "score headline text {text} -> compound score + label",
            "POST /ask": "analyst agent {question} -> cited, guard-railed answer",
        },
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": "finsight-ai",
            "disclaimer": "Analysis tool, not investment advice."}


@app.post("/fraud/score")
def fraud_score(req: FraudScoreRequest):
    try:
        return tool_score_transaction(req.to_features())
    except FileNotFoundError:
        raise HTTPException(503, "Fraud model not trained yet. Run: python src/fraud_week34.py")


@app.get("/risk")
def risk(symbol: str = "BTC-USD"):
    p = _load_prices(symbol)
    lr = np.log(p / p.shift(1)).dropna()
    regimes = detect_regimes(p, n_regimes=3)
    return {
        "symbol": symbol,
        "latest_close": round(float(p.iloc[-1]), 2),
        "var_95_pct": round(historical_var(lr, 0.95) * 100, 2),
        "var_99_pct": round(historical_var(lr, 0.99) * 100, 2),
        "sharpe": round(sharpe_ratio(lr), 3),
        "ann_vol_pct": round(annualized_volatility(lr) * 100, 1),
        "current_regime": regimes.iloc[-1]["regime_name"],
        "regimes": regime_summary(regimes),
    }


@app.post("/sentiment")
def sentiment(req: SentimentRequest):
    s = LEX.score(req.text)
    return {"text": req.text[:200], "compound_score": round(s, 4),
            "label": LEX.label(req.text)}


@app.post("/ask")
def ask(req: AskRequest):
    return answer_question(req.question)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
