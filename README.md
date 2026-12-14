# FinSight AI

**12-Week Flagship Project**: Crypto & Fintech Risk Intelligence with ML + DS + NLP + RAG + LLM Agents + MLOps

> **Disclaimer**: This is an analysis and learning tool, **not investment advice or a trading bot**.  
> The system analyzes market risk and transaction patterns—it does **not** predict Bitcoin prices or provide financial recommendations. All models are for educational purposes.

## Overview

FinSight AI analyzes Bitcoin/Ethereum markets and fintech transactions for risk and insight. It combines:

1. **Fraud Detection** - XGBoost model on imbalanced transaction data with SHAP explainability
2. **Market Risk Analytics** - Volatility forecasting, regime detection, anomaly detection
3. **News Sentiment** - FinBERT-based sentiment analysis
4. **RAG Assistant** - Retrieval-augmented generation over whitepapers, regulatory docs, and news with citations
5. **Analyst Agent** - LLM agent that answers questions like "why did BTC move today?" by calling tools

## Architecture

```
Data Layer       → SQLite (prices, transactions, news, documents)
Risk & ML Layer  → Fraud model (XGBoost + SHAP), GARCH/XGBoost volatility, regimes, anomaly detection
NLP Layer        → FinBERT sentiment, embeddings
RAG Layer        → Chunking, ChromaDB + BM25 hybrid, reranker, citations
LLM/Agent Layer  → Ollama LLM, tool-calling agent, guardrails, Pydantic outputs
Serving Layer    → FastAPI, Docker, MLflow, Streamlit, CI, cloud deploy
```

**Request Flow**: User question → Agent selects tools (market stats, regime, sentiment, doc search, fraud scorer) → Tools return data → LLM composes cited, guard-railed answer → JSON response to dashboard.

## Tech Stack

| Layer | Choice |
|-------|--------|
| Market data | yfinance (BTC-USD, ETH-USD), CoinGecko free API |
| Fraud data | Kaggle Credit Card Fraud Detection (0.17% positive) |
| Database | SQLite |
| ML/Time Series | scikit-learn, XGBoost, arch (GARCH), hmmlearn, SHAP, MLflow |
| NLP | FinBERT (ProsusAI/finbert), Sentence-Transformers |
| Vector Search | ChromaDB/FAISS + rank-bm25 |
| LLM | Ollama + Llama 3.2 3B / Qwen2.5 3B (CPU-friendly) |
| Agent | Raw tool-calling loop → LangGraph |
| Serving | FastAPI, Docker, pytest, GitHub Actions, Streamlit |

## Project Structure

```
Finaitech/               # FinSight AI
├── data/                # SQLite DB (generated), documents/ (RAG corpus), queries.sql, raw/ (generated CSVs)
├── notebooks/           # EDA/model notebooks, figures/, results/ (JSON outputs per week)
├── src/                 # Core modules + week scripts
│   ├── risk.py          # VaR, Sharpe, drawdown, regimes
│   ├── sentiment.py     # lexicon / TF-IDF / FinBERT (optional) scorers
│   ├── rag.py           # hybrid retrieval + guardrails + citations
│   ├── agent.py         # tool-calling analyst agent
│   ├── paths.py         # repo-root anchored DB/model/doc paths (env-overridable)
│   ├── generate_synthetic_data.py / regen_fraud_data.py / setup_db.py  # data pipeline
│   ├── fraud_week34.py / volatility_week5.py / risk_week6.py           # modeling weeks
│   ├── sentiment_week7.py / rag_week89.py / agent_week10.py            # NLP/RAG/agent weeks
│   └── download_data.py # real yfinance + Kaggle download path
├── api/
│   └── main.py          # FastAPI app (/, /health, /risk, /fraud/score, /sentiment, /ask)
├── dashboard.py         # Streamlit dashboard
├── tests/               # Pytest suite (conftest.py bootstraps DB+model on fresh clones)
├── Dockerfile / requirements.txt / requirements-optional.txt
├── .env.example         # copy to .env if you need overrides (no secrets required)
└── README.md
```

## Quick Start

### Prerequisites
- Python 3.10+
- 8 GB RAM minimum (for local LLM)
- Git

### Setup

```bash
# Clone repository
git clone https://github.com/tanishkagolya-tech/Finaitech-oc.git
cd Finaitech-oc

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies (core only; heavy swap-ins in requirements-optional.txt)
pip install -r requirements.txt

# Generate dev data + database (synthetic; swap in src/download_data.py for real data)
python src/generate_synthetic_data.py   # BTC/ETH prices -> data/raw/
python src/regen_fraud_data.py          # fraud transactions -> data/raw/creditcard.csv
python src/setup_db.py                  # -> data/finsight.db

# Train the fraud model used by the API/agent
python src/fraud_week34.py              # -> models/fraud_model.joblib

# Run the test suite (19 tests; on a fresh clone tests/conftest.py can
# also bootstrap the DB + a quick model automatically)
python -m pytest tests/ -q
```

## Week-by-Week Progress

- [x] **Week 1**: Setup, data collection, SQL (20 queries)
- [x] **Week 2**: EDA and statistics for finance (2 notebooks, 6 insights)
- [x] **Week 3**: Fraud detection baseline (LogReg/RF/GBM, PR-AUC)
- [x] **Week 4**: Explainability (permutation importance) + Isolation Forest
- [x] **Week 5**: Volatility forecasting vs naive baselines (walk-forward)
- [x] **Week 6**: Regimes (KMeans) + VaR/Sharpe/drawdown in `src/risk.py`
- [x] **Week 7**: Sentiment (lexicon + TF-IDF; FinBERT code complete, needs torch)
- [x] **Week 8**: RAG retrieval (vector/BM25/hybrid, hit@5 + MRR)
- [x] **Week 9**: RAG generation + guardrails (advice refusal, citations)
- [x] **Week 10**: Analyst agent (tool-calling loop, 15/15 tests pass)
- [x] **Week 11**: FastAPI + Docker + Streamlit + 19 pytest tests (all pass)
- [x] **Week 12**: CI (GitHub Actions), notebooks, this README
- [x] **Hardening**: fresh-clone runnable (test bootstrap, Docker builds data+model in-image), repo-root path anchoring (`src/paths.py`), trimmed core `requirements.txt` (+ `requirements-optional.txt` for heavy swap-ins), MIT `LICENSE`

## Results (measured on dev synthetic data — see Limitations)

### Fraud Detection (Weeks 3–4) — test set, 17 positives
| Model | PR-AUC | ROC-AUC | Precision | Recall |
|-------|--------|---------|-----------|--------|
| Logistic Regression | **0.976** | 1.000 | 1.000 | 0.882 |
| LogReg (balanced) | 0.958 | 1.000 | 0.586 | 1.000 |
| Random Forest | 0.788 | 0.998 | 1.000 | 0.118 |
| RF (balanced) | 0.962 | 1.000 | 1.000 | 0.412 |
| HistGBM | 0.300 | 0.769 | 0.368 | 0.412 |
| HistGBM (balanced) | 0.767 | 0.940 | 0.500 | 0.824 |
| Isolation Forest (unsupervised) | 0.028 | 0.927 | 0.000 | 0.000 |

Cost-optimal threshold (missed fraud = 100× false alarm): **0.04** → cost 10 vs 200 at 0.5. Always-legit accuracy = 99.79% while catching nothing.

### Volatility Forecasting (Week 5) — walk-forward, RMSE vs naive
| Model | BTC RMSE | vs naive | ETH RMSE | vs naive |
|-------|----------|----------|----------|----------|
| Naive (yesterday) | 0.02220 | baseline | 0.02478 | baseline |
| Rolling 30d std | 0.01621 | −27.0% | 0.01799 | −27.4% |
| EWMA | 0.01608 | −27.6% | 0.01787 | −27.9% |
| GARCH(1,1) | 0.01612 | −27.4% | 0.01799 | −27.4% |
| GBM + lags | 0.01936 | −12.8% | 0.01993 | −19.6% |

Honest conclusion: smoothing methods beat naive by ~27%; GARCH/EWMA/rolling differ by <1% — the ML lag model adds nothing here.

### Risk Metrics (Week 6)
| Metric | BTC | ETH |
|--------|-----|-----|
| VaR 95% (daily) | 3.79% | 3.86% |
| Sharpe | 0.507 | 0.361 |
| Max drawdown | −59.2% | −91.5% |
| Ann. volatility | 51.3% | 58.3% |

### Sentiment (Week 7) — 55 labeled headlines (template dev set)
| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| Lexicon (mini-VADER) | 0.964 | 0.961 |
| TF-IDF + LogReg (5-fold CV) | 0.855 | — |
| FinBERT | code complete; needs `pip install transformers torch` (~2GB) |

Sentiment → next-day volatility correlation: **r = 0.05 (no relationship)** — reported honestly. Lexicon accuracy is inflated because templates contain lexicon words; TF-IDF CV (0.855) is the more credible estimate.

### RAG (Weeks 8–9) — 30 questions, 5 documents / 20 chunks
| Method | Hit@5 | MRR |
|--------|-------|-----|
| TF-IDF vector | 1.000 | 0.983 |
| BM25 | 1.000 | 1.000 |
| Hybrid (RRF) | 1.000 | 1.000 |

Small corpus inflates these numbers; methodology (metrics, fusion, citations) is the deliverable. Guardrails: 6/6 tests pass (advice refused, educational allowed).

### Agent (Week 10)
15/15 test questions pass: correct tool routing, advice blocked, numbers only from tools.

## Limitations

- **Synthetic dev data**: prices are GARCH-simulated and fraud data is generated with planted shifts (real Kaggle PR-AUC ≈ 0.85 vs 0.98 here). Swap in yfinance + Kaggle for final numbers — pipeline is identical (`src/download_data.py`, needs `pip install yfinance`).
- **Dependency substitutions** (local disk constraints, documented in DECISION_LOG.md): HistGradientBoosting for XGBoost, permutation importance for SHAP, TF-IDF vectors for dense embeddings, KMeans for HMM, mini-lexicon for VADER, extractive generation for LLM. Each has a marked swap-in point.
- Fraud dataset is synthetic/historical; real-world fraud patterns evolve
- Crypto markets are highly volatile and non-stationary; volatility forecasts have wide uncertainty
- Sentiment template accuracy is inflated (lexicon words in templates); TF-IDF CV is the credible estimate
- RAG corpus is small (5 docs) — retrieval metrics are optimistic
- LLM may hallucinate despite guardrails; always verify citations

## Running the API & Dashboard

```bash
# API (FastAPI) — run from the repo root; paths are anchored there regardless
uvicorn api.main:app --host 0.0.0.0 --port 8000
# Endpoints: GET / (endpoint index), GET /health, GET /risk?symbol=BTC-USD,
#            POST /fraud/score, POST /sentiment, POST /ask

# Dashboard (Streamlit)
streamlit run dashboard.py

# Tests (fresh clone works out of the box — conftest bootstraps DB + quick model)
python -m pytest tests/ -q

# Docker (image generates the dev DB + fraud model during build; no host artifacts needed)
docker build -t finsight-ai .
docker run -p 8000:8000 finsight-ai
```

## Reproducing Results

```bash
python src/generate_synthetic_data.py   # BTC/ETH prices
python src/regen_fraud_data.py          # fraud transactions
python src/setup_db.py                  # SQLite
python src/eda_week2.py                 # Week 2 stats + charts
python src/fraud_week34.py              # Weeks 3-4 models
python src/volatility_week5.py          # Week 5 forecasts
python src/risk_week6.py                # Week 6 risk metrics
python src/sentiment_week7.py           # Week 7 sentiment
python src/rag_week89.py                # Weeks 8-9 RAG eval
python src/agent_week10.py              # Week 10 agent tests
```

## License

MIT License - see LICENSE file for details.

---

*Built by Tanishka Golya | B.Tech AI & Data Science | Target: Data Scientist / ML roles*
