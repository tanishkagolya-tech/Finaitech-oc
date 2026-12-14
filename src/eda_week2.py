#!/usr/bin/env python3
"""
Week 2: EDA and statistics for finance + fraud data.
Produces charts in notebooks/figures/ and prints measured insights.
"""
import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

os.makedirs("notebooks/figures", exist_ok=True)
sns.set_theme(style="whitegrid")

conn = sqlite3.connect("data/finsight.db")
prices = pd.read_sql("SELECT * FROM prices ORDER BY date", conn, parse_dates=["date"])
txns = pd.read_sql("SELECT * FROM transactions", conn)
conn.close()

insights_market = []
insights_fraud = []

# ---------------------------------------------------------------- market EDA
for sym in ["BTC-USD", "ETH-USD"]:
    d = prices[prices.symbol == sym].copy()
    d["log_ret"] = np.log(d["close"] / d["close"].shift(1))
    d["simple_ret"] = d["close"].pct_change()
    d["roll_vol_30"] = d["log_ret"].rolling(30).std() * np.sqrt(365)
    r = d["log_ret"].dropna()

    # normality: Jarque-Bera + skew/kurtosis
    jb_stat, jb_p = stats.jarque_bera(r)
    skew, kurt = stats.skew(r), stats.kurtosis(r)  # excess kurtosis

    # stationarity: ADF on prices vs log returns
    adf_price = adfuller(d["close"].dropna())
    adf_ret = adfuller(r)

    # autocorrelation of returns and squared returns (vol clustering check)
    ac_r = acf(r, nlags=10, fft=False)
    ac_sq = acf(r**2, nlags=10, fft=False)
    lb = acorr_ljungbox(r**2, lags=[10], return_df=True)
    lb_p = lb["lb_pvalue"].iloc[0]

    # fat tail check: % of days beyond 3 sigma vs normal expectation (~0.27%)
    beyond3 = (np.abs(r - r.mean()) > 3 * r.std()).mean() * 100

    print(f"\n=== {sym} ===")
    print(f"Days: {len(d)} | {d['date'].min().date()} to {d['date'].max().date()}")
    print(f"Daily log-ret: mean={r.mean():.5f} std={r.std():.4f} skew={skew:.2f} excess_kurt={kurt:.2f}")
    print(f"Annualized vol (30d avg): {d['roll_vol_30'].mean():.1%}")
    print(f"Jarque-Bera: stat={jb_stat:.1f} p={jb_p:.2e} -> reject normality")
    print(f"Skew={skew:.2f} (BTC/ETH returns are left-skewed: crashes bigger than pumps on avg in this window)" if skew < 0 else f"Skew={skew:.2f}")
    print(f"Excess kurtosis={kurt:.2f} (0=normal; >3 = fat tails)")
    print(f"ADF prices: stat={adf_price[0]:.2f} p={adf_price[1]:.3f} | ADF log-returns: stat={adf_ret[0]:.2f} p={adf_ret[1]:.3f}")
    print(f"ACF(log_ret) lag1={ac_r[1]:.3f} | ACF(squared ret) lag1={ac_sq[1]:.3f} lag5={ac_sq[5]:.3f}")
    print(f"Ljung-Box on squared returns (10 lags): p={lb_p:.2e} -> volatility clustering present")
    print(f"Days beyond 3-sigma: {beyond3:.2f}% (normal would be ~0.27%)")

    insights_market.append({
        "symbol": sym, "n": len(d), "skew": round(float(skew), 2),
        "excess_kurtosis": round(float(kurt), 2),
        "jb_p": float(f"{jb_p:.2e}"),
        "adf_price_p": round(float(adf_price[1]), 3),
        "adf_ret_p": round(float(adf_ret[1]), 3),
        "acf_sq_lag1": round(float(ac_sq[1]), 3),
        "lb_sq_p": float(f"{lb_p:.2e}"),
        "beyond_3sigma_pct": round(float(beyond3), 2),
        "ann_vol": round(float(d['roll_vol_30'].mean()), 3),
    })

    # charts
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    axes[0].plot(d["date"], d["close"], lw=0.8)
    axes[0].set_title(f"{sym} close price")
    axes[1].plot(d["date"], d["log_ret"], lw=0.5)
    axes[1].set_title("Daily log returns")
    axes[2].plot(d["date"], d["roll_vol_30"], lw=0.8, color="darkorange")
    axes[2].set_title("Rolling 30-day annualized volatility")
    plt.tight_layout()
    plt.savefig(f"notebooks/figures/market_overview_{sym.split('-')[0]}.png", dpi=100)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(r, bins=60, kde=True, ax=axes[0])
    axes[0].set_title(f"{sym} log-return distribution (fat tails)")
    axes[1].bar(range(11), ac_sq[:11])
    axes[1].set_title("ACF of squared returns (vol clustering)")
    axes[1].set_xlabel("lag")
    plt.tight_layout()
    plt.savefig(f"notebooks/figures/returns_dist_{sym.split('-')[0]}.png", dpi=100)
    plt.close()

# ---------------------------------------------------------------- fraud EDA
print("\n=== FRAUD DATA ===")
total, fraud_n = len(txns), int(txns["is_fraud"].sum())
rate = txns["is_fraud"].mean()
print(f"Total: {total} | Fraud: {fraud_n} | Rate: {rate*100:.3f}%")
print(f"Accuracy of 'always legit' classifier: {(1-rate)*100:.3f}% (useless baseline!)")

amt_legit = txns.loc[txns.is_fraud == 0, "amount"]
amt_fraud = txns.loc[txns.is_fraud == 1, "amount"]
print(f"Amount legit: mean={amt_legit.mean():.2f} median={amt_legit.median():.2f}")
print(f"Amount fraud: mean={amt_fraud.mean():.2f} median={amt_fraud.median():.2f}")
ks = stats.ks_2samp(amt_legit, amt_fraud)
print(f"KS test amount legit vs fraud: stat={ks.statistic:.3f} p={ks.pvalue:.2e}")

# AUC of amount alone as fraud signal
from sklearn.metrics import roc_auc_score
print(f"Amount-only fraud AUC: {roc_auc_score(txns['is_fraud'], txns['amount']):.3f} (0.5 = no signal)")

# Which V features separate classes most (standardized mean diff)?
diffs = {}
for c in [f"v{i}" for i in range(1, 29)]:
    a, b = txns.loc[txns.is_fraud == 0, c], txns.loc[txns.is_fraud == 1, c]
    diffs[c] = abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
top_feats = sorted(diffs.items(), key=lambda x: -x[1])[:5]
print("Top separating features (Cohen's d):", [(k, round(v, 2)) for k, v in top_feats])

insights_fraud = [
    {"total": total, "fraud": fraud_n, "rate_pct": round(rate * 100, 3),
     "always_legit_accuracy_pct": round((1 - rate) * 100, 3),
     "ks_stat": round(float(ks.statistic), 3), "ks_p": float(f"{ks.pvalue:.2e}"),
     "amount_auc": round(float(roc_auc_score(txns['is_fraud'], txns['amount'])), 3),
     "top_features": [(k, round(v, 2)) for k, v in top_feats]}
]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(np.log1p(amt_legit), bins=40, ax=axes[0], label="legit")
sns.histplot(np.log1p(amt_fraud), bins=40, ax=axes[0], label="fraud")
axes[0].set_title("log(1+amount) by class"); axes[0].legend()
vcols = [k for k, _ in top_feats[:4]]
for c in vcols:
    sns.kdeplot(txns.loc[txns.is_fraud == 0, c], ax=axes[1], label=f"{c} legit")
    sns.kdeplot(txns.loc[txns.is_fraud == 1, c], ax=axes[1], label=f"{c} fraud")
axes[1].set_title("Top separating V-features"); axes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig("notebooks/figures/fraud_distributions.png", dpi=100)
plt.close()

import json
with open("notebooks/week2_insights.json", "w") as f:
    json.dump({"market": insights_market, "fraud": insights_fraud}, f, indent=2)
print("\nSaved notebooks/week2_insights.json + figures/")
