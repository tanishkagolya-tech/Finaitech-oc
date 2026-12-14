#!/usr/bin/env python3
"""
Week 5: Volatility forecasting with walk-forward validation.
Models: naive (yesterday's vol), rolling std, EWMA, GARCH(1,1) via manual
estimation (arch library not installed — GARCH implemented with scipy),
XGBoost stand-in = HistGradientBoostingRegressor with lag features.
Target: next-day realized volatility (abs log return proxy / rolling std).
Honest comparison vs baselines with RMSE/MAE.
"""
import json
import sqlite3
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

conn = sqlite3.connect("data/finsight.db")
prices = pd.read_sql("SELECT * FROM prices ORDER BY date", conn, parse_dates=["date"])
conn.close()


def garch_forecast(returns):
    """Fit GARCH(1,1) by MLE (scipy) and return in-sample one-step vol + params."""
    r = returns - returns.mean()

    def nll(params):
        omega, alpha, beta = params
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
            return 1e10
        n = len(r)
        sigma2 = np.zeros(n)
        sigma2[0] = np.var(r)
        for t in range(1, n):
            sigma2[t] = omega + alpha * r[t-1]**2 + beta * sigma2[t-1]
        return 0.5 * np.sum(np.log(2*np.pi*sigma2) + r**2/sigma2)

    res = minimize(nll, x0=[1e-6, 0.08, 0.90], method="Nelder-Mead",
                   options={"maxiter": 500})
    omega, alpha, beta = res.x
    n = len(r)
    sigma2 = np.zeros(n)
    sigma2[0] = np.var(r)
    for t in range(1, n):
        sigma2[t] = omega + alpha * r[t-1]**2 + beta * sigma2[t-1]
    # one-step-ahead forecast vol for each t
    fc = np.sqrt(omega + alpha * r**2 + beta * sigma2)
    return fc, (float(omega), float(alpha), float(beta))


def ewma_vol(returns, lam=0.94):
    """EWMA volatility (RiskMetrics style)."""
    var = np.zeros(len(returns))
    var[0] = np.var(returns[:30])
    for t in range(1, len(returns)):
        var[t] = lam * var[t-1] + (1 - lam) * returns[t-1]**2
    return np.sqrt(var)


def run_symbol(sym):
    d = prices[prices.symbol == sym].copy().reset_index(drop=True)
    d["log_ret"] = np.log(d["close"] / d["close"].shift(1))
    d = d.dropna().reset_index(drop=True)
    r = d["log_ret"].values

    # Realized vol target: next-day |return| smoothed (proxy), and rolling std
    d["target_vol"] = d["log_ret"].abs().shift(-1)  # next day absolute return

    # Walk-forward: train first 70%, test last 30% (no shuffling!)
    n = len(d)
    split = int(n * 0.7)

    # Features for ML model: lags of |ret|, squared ret, rolling vols
    feat = pd.DataFrame(index=d.index)
    feat["abs_ret_lag1"] = d["log_ret"].abs().shift(1)
    feat["abs_ret_lag2"] = d["log_ret"].abs().shift(2)
    feat["sq_ret_lag1"] = (d["log_ret"]**2).shift(1)
    feat["roll_std_7"] = d["log_ret"].rolling(7).std().shift(1)
    feat["roll_std_30"] = d["log_ret"].rolling(30).std().shift(1)
    feat["roll_mean_abs_7"] = d["log_ret"].abs().rolling(7).mean().shift(1)

    # Baselines on test segment — build aligned frame, drop NaNs (last-day target)
    naive_full = d["log_ret"].abs().shift(1)
    rolling_full = d["log_ret"].rolling(30).std().shift(1) * 0.8
    ewma_pred_full = ewma_vol(r) * 0.8
    garch_fc_full, params = garch_forecast(r[:split])
    omega, alpha, beta = params
    sigma2_test = np.zeros(n - split)
    prev_r2 = r[split-1]**2
    prev_s2 = np.var(r[:split])
    for i in range(n - split):
        sigma2_test[i] = omega + alpha * prev_r2 + beta * prev_s2
        prev_r2 = r[split+i]**2
        prev_s2 = sigma2_test[i]
    garch_full = pd.Series(np.nan, index=d.index)
    garch_full.iloc[split:] = np.sqrt(sigma2_test) * 0.8

    eval_df = pd.DataFrame({
        "y": d["target_vol"], "naive": naive_full, "rolling30": rolling_full,
        "ewma": pd.Series(ewma_pred_full, index=d.index), "garch11": garch_full,
    }).iloc[split:].dropna()
    y_test = eval_df["y"].values

    # ML model
    mask = feat.notna().all(axis=1) & d["target_vol"].notna()
    Xall, yall = feat[mask], d.loc[mask, "target_vol"]
    idx = Xall.index.values
    tr_idx = idx[idx < split]
    te_idx = idx[idx >= split]
    ml = HistGradientBoostingRegressor(random_state=42, max_iter=300, learning_rate=0.06)
    ml.fit(feat.loc[tr_idx], d.loc[tr_idx, "target_vol"])
    ml_pred = ml.predict(feat.loc[te_idx])
    y_ml = d.loc[te_idx, "target_vol"].values

    def scores(y_true, p):
        return {"rmse": round(float(np.sqrt(mean_squared_error(y_true, p))), 5),
                "mae": round(float(mean_absolute_error(y_true, p)), 5)}

    res = {
        "symbol": sym, "n": n, "train_end": str(d["date"].iloc[split].date()),
        "garch_params": {"omega": params[0], "alpha": params[1], "beta": params[2],
                         "persistence": round(params[1] + params[2], 4)},
        "naive": scores(y_test, eval_df["naive"].values),
        "rolling30": scores(y_test, eval_df["rolling30"].values),
        "ewma": scores(y_test, eval_df["ewma"].values),
        "garch11": scores(y_test, eval_df["garch11"].values),
        "hgb_lags": scores(y_ml, ml_pred),
    }
    naive_rmse = res["naive"]["rmse"]
    for k in ["rolling30", "ewma", "garch11", "hgb_lags"]:
        res[k]["vs_naive_rmse_pct"] = round((res[k]["rmse"] - naive_rmse) / naive_rmse * 100, 1)

    print(f"\n=== {sym} volatility forecast (target: next-day |log ret|, test={len(y_test)}d) ===")
    print(f"GARCH(1,1): omega={params[0]:.2e} alpha={params[1]:.3f} beta={params[2]:.3f} persistence={params[1]+params[2]:.3f}")
    for k in ["naive", "rolling30", "ewma", "garch11", "hgb_lags"]:
        extra = f" ({res[k]['vs_naive_rmse_pct']:+.1f}% vs naive)" if "vs_naive_rmse_pct" in res[k] else ""
        print(f"  {k:10s} RMSE={res[k]['rmse']:.5f} MAE={res[k]['mae']:.5f}{extra}")
    return res


results = {s: run_symbol(s) for s in ["BTC-USD", "ETH-USD"]}
with open("notebooks/results/volatility_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved notebooks/results/volatility_results.json")
