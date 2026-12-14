#!/usr/bin/env python3
"""
Download market data (BTC-USD, ETH-USD) using yfinance.
Saves to data/ directory as CSV files.
"""

import os
import sys
from datetime import datetime, timedelta
import pandas as pd

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False
    print("Warning: yfinance not installed. Run: pip install yfinance")


def download_crypto_data(symbols=None, period="5y", interval="1d"):
    """Download daily crypto price data for multiple symbols."""
    if not HAS_YFINANCE:
        print("yfinance not available. Using synthetic data instead...")
        print("Run: python src/generate_synthetic_data.py")
        return
        
    if symbols is None:
        symbols = ["BTC-USD", "ETH-USD"]
    
    data_dir = "data/raw"
    os.makedirs(data_dir, exist_ok=True)
    
    for symbol in symbols:
        print(f"Downloading {symbol} ({period}, {interval})...")
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval)
        
        if df.empty:
            print(f"  Warning: No data returned for {symbol}")
            continue
        
        # Clean column names
        df = df.reset_index()
        df.columns = [c.lower() for c in df.columns]
        
        # Ensure date column is standardized
        if 'date' not in df.columns and 'index' in df.columns:
            df = df.rename(columns={'index': 'date'})
        
        # Add symbol column
        df['symbol'] = symbol
        
        # Convert datetime
        df['date'] = pd.to_datetime(df['date'])
        
        # Save
        filename = f"{symbol.replace('-', '_')}_daily.csv"
        filepath = os.path.join(data_dir, filename)
        df.to_csv(filepath, index=False)
        print(f"  Saved {len(df)} rows to {filepath}")
        print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
    
    print("\nDownload complete!")


def download_fraud_data():
    """
    Instructions for downloading Kaggle Credit Card Fraud dataset.
    Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
    """
    print("\n" + "="*70)
    print("FRAUD DATA DOWNLOAD INSTRUCTIONS")
    print("="*70)
    print("""
The Kaggle Credit Card Fraud Detection dataset is not directly 
downloadable without authentication. Please follow these steps:

Option 1: Manual Download
1. Go to https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Click 'Download' (requires Kaggle account)
3. Extract creditcard.csv to data/raw/ directory

Option 2: Kaggle API (if you have API credentials)
1. Install: pip install kaggle
2. Place kaggle.json in ~/.kaggle/ (Windows: C:\\Users\\<user>\\.kaggle\\)
3. Run: kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw/
4. Extract: unzip data/raw/creditcardfraud.zip -d data/raw/

Option 3: Alternative - Use sklearn's built-in dataset or generate synthetic
For development/testing without Kaggle access, we can generate a 
synthetic imbalanced dataset with similar characteristics.

Current status: Check if data/raw/creditcard.csv exists...
""")
    
    filepath = "data/raw/creditcard.csv"
    if os.path.exists(filepath):
        df = pd.read_csv(filepath, nrows=5)
        print(f"  [OK] Found existing file with {len(df.columns)} columns")
        print(f"  Columns: {list(df.columns)[:10]}...")
    else:
        print(f"  [X] File not found at {filepath}")
        print("\n  Generating synthetic fallback dataset for development...")
        generate_synthetic_fraud_data()


def generate_synthetic_fraud_data(n_samples=284807, n_fraud=492, seed=42):
    """Generate synthetic fraud data mimicking Kaggle dataset characteristics.

    Rows are built as legit/fraud matrices, stacked, then permuted ONCE
    as whole rows. (v1 shuffled every column independently, which severed
    the feature/label alignment and taught models noise — the row-aligned
    version lives in regen_fraud_data.py and is mirrored here.)
    """
    import numpy as np

    rng = np.random.RandomState(seed)
    n_neg = n_samples - n_fraud

    time = np.sort(rng.uniform(0, 172792, n_samples))

    # Amount: log-normal, fraud slightly smaller on average
    amount = np.concatenate([
        np.clip(rng.lognormal(mean=3, sigma=1.5, size=n_neg), 0.01, 10000),
        np.clip(rng.lognormal(mean=2.6, sigma=1.2, size=n_fraud), 0.01, 10000),
    ])

    # V1-V28: PCA-style components; fraud rows carry shifted means on some
    neg = rng.normal(0, 1, (n_neg, 28))
    pos = rng.normal(0, 1, (n_fraud, 28))
    for j in (0, 5, 11, 17):
        pos[:, j] = rng.normal(loc=rng.uniform(-2, 2), scale=0.8, size=n_fraud)
    X = np.vstack([neg, pos])
    y = np.array([0] * n_neg + [1] * n_fraud)

    perm = rng.permutation(len(y))  # single row permutation keeps alignment
    features = {f'V{i + 1}': X[perm, i] for i in range(28)}
    
    # Build DataFrame (amount + features + label all follow the same row permutation)
    df = pd.DataFrame({
        'Time': time,
        'Amount': amount[perm],
        **features,
        'Class': y[perm]
    })
    
    # Sort by time
    df = df.sort_values('Time').reset_index(drop=True)
    
    # Save
    os.makedirs("data/raw", exist_ok=True)
    filepath = "data/raw/creditcard.csv"
    df.to_csv(filepath, index=False)
    print(f"  [OK] Saved synthetic dataset to {filepath}")
    print(f"  Shape: {df.shape}")
    print(f"  Fraud rate: {df['Class'].mean()*100:.3f}%")
    print(f"  Fraud count: {int(df['Class'].sum())}")
    
    # Save note
    with open("data/raw/FRAUD_DATA_NOTE.txt", "w") as f:
        f.write("SYNTHETIC DATASET - GENERATED FOR DEVELOPMENT\n")
        f.write("="*50 + "\n")
        f.write("This is a synthetic dataset mimicking Kaggle Credit Card Fraud.\n")
        f.write("Replace with real Kaggle data for final results.\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")


if __name__ == "__main__":
    print("="*70)
    print("FinSight AI - Data Download")
    print("="*70)
    
    # Download crypto data
    download_crypto_data()
    
    # Download fraud data
    download_fraud_data()
    
    print("\n" + "="*70)
    print("All downloads complete!")
    print("="*70)
