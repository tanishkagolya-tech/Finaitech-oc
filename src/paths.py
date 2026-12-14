"""Repo-root anchored paths.

All runtime files (SQLite DB, trained fraud model, RAG documents) are
resolved relative to the repository root, not the process working
directory — so the API, dashboard, agent and tests work no matter
where they are launched from. Override with env vars:

    FINSIGHT_DB     path to finsight.db        (default: <root>/data/finsight.db)
    FINSIGHT_MODEL  path to fraud model bundle (default: <root>/models/fraud_model.joblib)
    FINSIGHT_DOCS   path to RAG documents dir  (default: <root>/data/documents)

Relative env values are also resolved against the repo root.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _resolve(env_var: str, default: Path) -> Path:
    raw = os.getenv(env_var)
    if not raw:
        return default
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p


DB_PATH = _resolve("FINSIGHT_DB", ROOT / "data" / "finsight.db")
MODEL_PATH = _resolve("FINSIGHT_MODEL", ROOT / "models" / "fraud_model.joblib")
DOCS_DIR = _resolve("FINSIGHT_DOCS", ROOT / "data" / "documents")
