"""
FinSight AI — risk metrics & regime module (Week 6).

Implements:
- Historical Value at Risk (VaR)
- Maximum drawdown
- Sharpe ratio (annualized)
- Volatility regimes via KMeans clustering on (return, volatility)
  (HMM via hmmlearn not installed; KMeans documented as fallback)
- Backtest pitfalls documentation

All functions take a pandas Series of daily log returns (or prices where noted).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical-simulation VaR as a positive loss number (e.g. 0.05 = 5%)."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0,1)")
    return float(-np.percentile(returns.dropna(), (1 - confidence) * 100))


def max_drawdown(prices: pd.Series) -> dict:
    """Maximum drawdown and its peak/trough dates."""
    roll_max = prices.cummax()
    drawdown = (prices - roll_max) / roll_max
    trough_idx = drawdown.idxmin()
    peak_idx = roll_max.loc[:trough_idx].idxmax()
    return {
        "max_drawdown_pct": round(float(drawdown.min() * 100), 2),
        "peak_date": str(prices.loc[peak_idx].name)[:10] if hasattr(prices.loc[peak_idx], "name") else str(peak_idx)[:10],
        "trough_date": str(trough_idx)[:10],
        "current_drawdown_pct": round(float(drawdown.iloc[-1] * 100), 2),
    }


def sharpe_ratio(returns: pd.Series, risk_free_annual: float = 0.02,
                 periods_per_year: int = 365) -> float:
    """Annualized Sharpe ratio. Crypto trades 365 days/year."""
    r = returns.dropna()
    excess_daily = r - (risk_free_annual / periods_per_year)
    vol = r.std()
    if vol == 0 or np.isnan(vol):
        return 0.0
    return float(excess_daily.mean() / vol * np.sqrt(periods_per_year))


def annualized_volatility(returns: pd.Series, periods_per_year: int = 365) -> float:
    return float(returns.std() * np.sqrt(periods_per_year))


def rolling_volatility(returns: pd.Series, window: int = 30,
                       periods_per_year: int = 365) -> pd.Series:
    return returns.rolling(window).std() * np.sqrt(periods_per_year)


def detect_regimes(prices: pd.Series, n_regimes: int = 3,
                   vol_window: int = 30, seed: int = 42) -> pd.DataFrame:
    """
    Cluster days into volatility regimes using KMeans on
    (rolling volatility, |daily return|). Regimes labeled by vol level:
    0=calm, 1=normal, 2=turbulent (for 3 regimes).
    """
    log_ret = np.log(prices / prices.shift(1))
    feats = pd.DataFrame({
        "vol": log_ret.rolling(vol_window).std(),
        "abs_ret": log_ret.abs(),
    }).dropna()
    X = StandardScaler().fit_transform(feats)
    km = KMeans(n_clusters=n_regimes, random_state=seed, n_init=10)
    labels = km.fit_predict(X)

    # Order clusters by mean volatility so labels are interpretable
    centers_vol = pd.Series(labels).groupby(labels).apply(
        lambda idx: feats["vol"].iloc[idx.values].mean())
    order = centers_vol.sort_values().index.tolist()
    remap = {old: new for new, old in enumerate(order)}
    mapped = np.array([remap[l] for l in labels])

    names = {0: "calm", 1: "normal", 2: "turbulent"}
    out = feats.copy()
    out["regime"] = mapped
    out["regime_name"] = [names.get(r, f"regime_{r}") for r in mapped]
    out["log_return"] = log_ret.loc[out.index]
    return out


def regime_summary(regimes: pd.DataFrame) -> dict:
    """Per-regime stats: share of days, mean vol, mean return."""
    s = {}
    for name, g in regimes.groupby("regime_name"):
        s[name] = {
            "days": int(len(g)),
            "share_pct": round(len(g) / len(regimes) * 100, 1),
            "mean_ann_vol_pct": round(float(g["vol"].mean() * np.sqrt(365) * 100), 1),
            "mean_daily_return_pct": round(float(g["log_return"].mean() * 100), 3),
        }
    return s


BACKTEST_PITFALLS = """
Backtest pitfalls (Week 6 note):
1. Look-ahead bias: using data not available at decision time
   (e.g., adjusting returns with future volatility = leakage).
2. Survivorship bias: only studying assets that survived (dead coins excluded).
3. Overfitting: tuning parameters on the test period; with 100s of configs,
   a 'winning' backtest is expected by chance alone.
4. Walk-forward discipline: train on past, test on future, roll forward —
   implemented in src/volatility_week5.py.
5. Non-stationarity: crypto regimes shift; past vol relationships decay.
"""
