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

## Week 2: EDA (pending)

*To be filled*

## Week 3: Fraud Detection (pending)

*To be filled*
