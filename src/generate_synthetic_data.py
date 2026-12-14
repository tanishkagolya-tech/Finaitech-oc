#!/usr/bin/env python3
"""
Generate synthetic BTC/ETH price data.
Simpler stable approach: geometric Brownian motion with GARCH volatility.
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_crypto_prices(symbol, start_price, end_price, days=1825, seed=42):
    """Generate synthetic crypto prices with realistic characteristics."""
    np.random.seed(seed)
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n = len(dates)
    
    # GARCH(1,1) volatility process
    # sigma_t^2 = omega + alpha * eps_{t-1}^2 + beta * sigma_{t-1}^2
    omega = 0.00001
    alpha = 0.08
    beta = 0.90
    
    # Total drift needed to go from start to end
    total_log_return = np.log(end_price / start_price)
    daily_drift = total_log_return / n
    
    # Generate shocks (fat-tailed t-distribution)
    shocks = np.random.standard_t(df=5, size=n)
    shocks = shocks / np.sqrt(5/3)  # Normalize to unit variance
    
    # Add occasional jumps
    jump_mask = np.random.random(n) < 0.015
    jump_sizes = np.random.choice([-0.10, -0.07, 0.08, 0.12], size=n)
    shocks[jump_mask] += jump_sizes[jump_mask] / 0.03  # Scale jumps
    
    # Generate volatility path
    sigma2 = np.zeros(n)
    sigma2[0] = 0.0006  # ~2.45% daily vol
    
    log_returns = np.zeros(n)
    
    for i in range(1, n):
        # GARCH update
        eps_prev = shocks[i-1] * np.sqrt(sigma2[i-1])
        sigma2[i] = omega + alpha * eps_prev**2 + beta * sigma2[i-1]
        sigma2[i] = np.clip(sigma2[i], 0.0001, 0.015)  # 1% to 12.2% daily vol
        
        # Return = drift + vol * shock
        log_returns[i] = daily_drift + np.sqrt(sigma2[i]) * shocks[i]
    
    # Convert to prices
    prices = np.zeros(n)
    prices[0] = start_price
    for i in range(1, n):
        prices[i] = prices[i-1] * np.exp(log_returns[i])
    
    # Adjust to hit end price exactly (scale final segment)
    # This ensures realistic endpoint
    adjustment = end_price / prices[-1]
    if 0.5 < adjustment < 2.0:  # Only adjust if reasonable
        prices = prices * adjustment**np.linspace(0, 1, n)
    
    volatility = np.sqrt(sigma2)
    
    # OHLCV
    opens = np.roll(prices, 1)
    opens[0] = start_price
    
    intraday = volatility * prices * np.random.uniform(0.2, 0.8, n)
    highs = prices + intraday * np.random.uniform(0, 1, n)
    lows = prices - intraday * np.random.uniform(0, 1, n)
    highs = np.maximum(highs, np.maximum(opens, prices))
    lows = np.minimum(lows, np.minimum(opens, prices))
    
    base_vol = 15000000 if symbol == "BTC-USD" else 8000000
    volumes = (base_vol * np.random.lognormal(0, 0.4, n) * (1 + np.abs(log_returns)*15)).astype(int)
    
    df = pd.DataFrame({
        'date': dates,
        'open': opens,
        'high': highs,
        'low': lows,
        'close': prices,
        'volume': volumes,
        'dividends': 0,
        'stock_splits': 0,
        'symbol': symbol
    })
    
    return df


def main():
    print("="*70)
    print("Generating Synthetic Crypto Data")
    print("="*70)
    print("\nNote: Using synthetic data (yfinance not installed due to disk space)")
    
    os.makedirs("data/raw", exist_ok=True)
    
    # BTC: $16,500 -> ~$67,000, ETH: $1,200 -> ~$3,800
    btc_df = generate_crypto_prices("BTC-USD", 16500, 67000, days=1825, seed=42)
    eth_df = generate_crypto_prices("ETH-USD", 1200, 3800, days=1825, seed=123)
    
    btc_df.to_csv("data/raw/BTC_USD_daily.csv", index=False)
    eth_df.to_csv("data/raw/ETH_USD_daily.csv", index=False)
    
    print(f"\nBTC: {len(btc_df)} rows")
    print(f"  Range: ${btc_df['close'].min():,.0f} - ${btc_df['close'].max():,.0f}")
    print(f"  Start: ${btc_df['close'].iloc[0]:,.0f}  End: ${btc_df['close'].iloc[-1]:,.0f}")
    
    print(f"\nETH: {len(eth_df)} rows")
    print(f"  Range: ${eth_df['close'].min():,.0f} - ${eth_df['close'].max():,.0f}")
    print(f"  Start: ${eth_df['close'].iloc[0]:,.0f}  End: ${eth_df['close'].iloc[-1]:,.0f}")
    
    with open("data/raw/DATA_NOTE.txt", "w") as f:
        f.write("SYNTHETIC PRICE DATA\n")
        f.write("="*50 + "\n")
        f.write("Bitcoin/Ethereum prices generated with:\n")
        f.write("- GARCH(1,1) volatility clustering\n")
        f.write("- Fat-tailed shocks (Student-t)\n")
        f.write("- Occasional jumps\n")
        f.write("\nTo use real data: pip install yfinance then run src/download_data.py\n")


if __name__ == "__main__":
    main()
