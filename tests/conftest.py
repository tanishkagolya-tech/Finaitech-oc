"""Pytest bootstrap: make a fresh clone pass with a single command.

The API/agent tests need two generated artifacts that are gitignored:
``data/finsight.db`` and ``models/fraud_model.joblib``. When they are
missing (fresh clone, CI), generate them by running the project's own
canonical scripts, then train a small fraud model so the suite stays
fast. When they already exist this fixture is a no-op.

Canonical full training (all Week 3–4 models) stays
``python src/fraud_week34.py``; the quick model here is test scaffolding
with the same bundle format (model/features/threshold/model_name).
"""
from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from paths import DB_PATH, MODEL_PATH  # noqa: E402


def _run(script: str) -> None:
    r = subprocess.run([sys.executable, str(ROOT / "src" / script)],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"bootstrap script {script} failed:\n{r.stdout}\n{r.stderr}")


def _train_quick_model() -> None:
    import joblib
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM transactions", conn)
    conn.close()
    features = ["time_seconds", "amount"] + [f"v{i}" for i in range(1, 29)]
    model = Pipeline([("sc", StandardScaler()),
                      ("m", LogisticRegression(max_iter=1000, C=1.0,
                                               class_weight="balanced"))])
    model.fit(df[features].values, df["is_fraud"].values)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features, "threshold": 0.5,
                 "model_name": "logreg_bal (test bootstrap)"}, MODEL_PATH)


@pytest.fixture(scope="session", autouse=True)
def _ensure_artifacts():
    if not DB_PATH.exists():
        _run("generate_synthetic_data.py")
        _run("regen_fraud_data.py")
        _run("setup_db.py")
    if not MODEL_PATH.exists():
        _train_quick_model()
    yield
