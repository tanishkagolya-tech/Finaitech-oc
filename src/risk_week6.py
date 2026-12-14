#!/usr/bin/env python3
"""Week 6 runner: risk metrics + regimes for BTC/ETH. Saves JSON results."""
import json
import sqlite3
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, "src")
from risk import (historical_var, max_drawdown, sharpe_ratio,
                  annualized_volatility, detect_regimes, regime_summary,
                  BACKTEST_PITFALLS)

conn = sqlite3.connect("data/finsight.db")
prices = pd.read_sql("SELECT * FROM prices ORDER BY date", conn, parse_dates=["date"])
conn.close()

out = {}
for sym in ["BTC-USD", "ETH-USD"]:
    d = prices[prices.symbol == sym].set_index("date")["close"]
    log_ret = np.log(d / d.shift(1)).dropna()
    regimes = detect_regimes(d, n_regimes=3)
    out[sym] = {
        "var_95_pct": round(historical_var(log_ret, 0.95) * 100, 2),
        "var_99_pct": round(historical_var(log_ret, 0.99) * 100, 2),
        "sharpe": round(sharpe_ratio(log_ret), 3),
        "ann_vol_pct": round(annualized_volatility(log_ret) * 100, 1),
        "max_drawdown": max_drawdown(d),
        "regimes": regime_summary(regimes),
    }
    print(f"\n=== {sym} ===")
    print(f"VaR95={out[sym]['var_95_pct']}%  VaR99={out[sym]['var_99_pct']}%  "
          f"Sharpe={out[sym]['sharpe']}  AnnVol={out[sym]['ann_vol_pct']}%")
    print(f"MaxDD={out[sym]['max_drawdown']['max_drawdown_pct']}% "
          f"({out[sym]['max_drawdown']['peak_date']} -> {out[sym]['max_drawdown']['trough_date']})")
    for k, v in out[sym]["regimes"].items():
        print(f"  {k}: {v['share_pct']}% days, ann vol {v['mean_ann_vol_pct']}%, mean ret {v['mean_daily_return_pct']}%/day")

with open("notebooks/results/risk_results.json", "w") as f:
    json.dump(out, f, indent=2)
with open("notebooks/results/backtest_pitfalls.txt", "w") as f:
    f.write(BACKTEST_PITFALLS)
print("\nSaved risk_results.json + backtest_pitfalls.txt")
