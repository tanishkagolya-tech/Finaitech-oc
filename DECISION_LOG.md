# FinSight AI - Decision Log

One line per tool/model/parameter choice with reason. Updated weekly.

## Week 1: Setup, Data, SQL

| Date | Decision | Choice | Reason |
|------|----------|--------|--------|
| 2026-12-14 | Database | SQLite | Zero-config, file-based, sufficient for 12-week project; PostgreSQL later if needed |
| 2026-12-14 | Price data source | Synthetic (GARCH-generated) | yfinance requires disk space unavailable on C: (144MB free); synthetic mimics volatility clustering + fat tails for EDA |
| 2026-12-14 | Fraud dataset size | 30,000 rows (subset) | Full Kaggle 284k rows = 160MB exceeds available disk; 30k preserves 0.173% fraud rate for methodology |
| 2026-12-14 | Python environment | Anaconda base | Disk constraint prevents venv with torch etc.; Anaconda has pandas/numpy/sklearn pre-installed |
| 2026-12-14 | SQL approach | Window functions in SQLite | Demonstrates interview skills: LAG, ROWS BETWEEN, NTILE, gaps-and-islands |

## Week 2: EDA

| Date | Decision | Choice | Reason |
|------|----------|--------|--------|
| 2026-12-14 | Returns definition | Log returns | Stationary (ADF p<0.001) vs prices non-stationary (p=0.11); time-additive |
| 2026-12-14 | Tail risk | Historical VaR | Excess kurtosis 11.9–26.3 → Gaussian VaR understates tails |

## Week 3: Fraud detection

| Date | Decision | Choice | Result |
|------|----------|--------|--------|
| 2026-12-14 | GBM implementation | HistGradientBoosting | XGBoost wheel unavailable (disk); same GBM family |
| 2026-12-14 | Primary metric | PR-AUC | 0.215% prevalence; always-legit = 99.79% accuracy, zero detection |
| 2026-12-14 | Threshold | Cost-optimal 0.04 | Missed fraud = 100× false alarm; cost 200 → 10 |

## Week 4: Explainability

| Date | Decision | Choice | Reason |
|------|----------|--------|--------|
| 2026-12-14 | Importance method | Permutation (PR-AUC drop) | SHAP package unavailable (disk); model-agnostic, recovers planted features |

## Week 5: Volatility

| Date | Decision | Choice | Reason |
|------|----------|--------|--------|
| 2026-12-14 | GARCH fitting | Manual MLE via scipy | arch library not installed; identical GARCH(1,1) likelihood |
| 2026-12-14 | Validation | Walk-forward 70/30 split, no shuffle | Time-series leakage prevention |

## Week 6: Regimes & risk

| Date | Decision | Choice | Reason |
|------|----------|--------|--------|
| 2026-12-14 | Regime model | KMeans on (vol, \|ret\|) | hmmlearn unavailable; clusters ordered by volatility |

## Week 7: Sentiment

| Date | Decision | Choice | Reason |
|------|----------|--------|--------|
| 2026-12-14 | Lexicon | Mini-VADER from scratch | vaderSentiment not installed; same compound normalization |
| 2026-12-14 | FinBERT | Code complete, deferred | transformers+torch ~2GB exceeds disk; runs in Colab/HF Spaces |

## Weeks 8–9: RAG

| Date | Decision | Choice | Reason |
|------|----------|--------|--------|
| 2026-12-14 | Vectors | TF-IDF cosine | sentence-transformers needs torch; identical search interface |
| 2026-12-14 | Fusion | Reciprocal Rank Fusion (k=60) | Standard, parameter-light hybrid of vector + BM25 |
| 2026-12-14 | Generation | Extractive + citations | Zero hallucination by construction; LLM swap-in documented |

## Week 10: Agent

| Date | Decision | Choice | Reason |
|------|----------|--------|--------|
| 2026-12-14 | Router | Rule-based intent routing | No local LLM runtime (Ollama ~4GB); tool interface LLM-ready |

## Week 11: Serving

| Date | Decision | Choice | Reason |
|------|----------|--------|--------|
| 2026-12-14 | API | FastAPI (installed) | Schema validation via Pydantic; /health /risk /fraud/score /sentiment /ask |
| 2026-12-14 | Secrets | None required | .env.example placeholders only; .env gitignored |
