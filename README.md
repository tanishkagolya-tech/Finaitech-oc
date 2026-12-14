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
finsight-ai/
├── data/              # Datasets (SQLite DB, raw files)
├── notebooks/         # EDA and modeling notebooks
├── src/               # Core ML/business logic modules
│   └── risk.py        # Risk metrics, regimes
├── api/               # FastAPI application
│   └── routes/        # Route handlers
├── tests/             # Pytest test suite
├── requirements.txt
├── .env               # Environment variables (not committed)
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
git clone https://github.com/<username>/finsight-ai.git
cd finsight-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download data
python src/download_data.py

# Initialize database
python src/setup_db.py
```

## Week-by-Week Progress

- [x] **Week 1**: Setup, data collection, SQL
- [ ] **Week 2**: EDA and statistics for finance
- [ ] **Week 3**: Fraud detection baseline
- [ ] **Week 4**: Explainability and anomaly detection
- [ ] **Week 5**: Volatility forecasting (stretch)
- [ ] **Week 6**: Regimes and risk metrics (stretch)
- [ ] **Week 7**: News sentiment with FinBERT
- [ ] **Week 8**: RAG Part 1 - Retrieval
- [ ] **Week 9**: RAG Part 2 - Generation and guardrails
- [ ] **Week 10**: Analyst agent
- [ ] **Week 11**: Backend, MLOps and dashboard
- [ ] **Week 12**: Deploy and interview readiness

## Results

*Results tables will be populated as each week completes. Every claim includes a baseline comparison.*

### Fraud Detection (Week 3-4)
| Model | PR-AUC | Precision | Recall | F1 |
|-------|--------|-----------|--------|----|
| Logistic Regression (baseline) | - | - | - | - |
| Random Forest | - | - | - | - |
| XGBoost | - | - | - | - |

### Volatility Forecasting (Week 5)
| Model | RMSE | MAE | vs Naive |
|-------|------|-----|----------|
| Naive (yesterday) | - | - | baseline |
| Rolling Std | - | - | - |
| GARCH | - | - | - |
| XGBoost | - | - | - |

### Sentiment (Week 7)
| Model | Accuracy | F1 |
|-------|----------|----|
| VADER (baseline) | - | - |
| TF-IDF + LogReg | - | - |
| FinBERT | - | - |

### RAG Retrieval (Week 8)
| Method | Hit@5 | MRR |
|--------|-------|-----|
| Vector only | - | - |
| BM25 only | - | - |
| Hybrid | - | - |

## Limitations

- Fraud dataset is synthetic/historical; real-world fraud patterns evolve
- Crypto markets are highly volatile and non-stationary; volatility forecasts have wide uncertainty
- Sentiment correlation with markets does not imply causation
- RAG quality depends on document corpus coverage
- LLM may hallucinate despite guardrails; always verify citations

## License

MIT License - see LICENSE file for details.

---

*Built by Tanishka Golya | B.Tech AI & Data Science | Target: Data Scientist / ML roles*
