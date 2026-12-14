#!/usr/bin/env python3
"""
Set up SQLite database with clean tables for FinSight AI.
Creates: prices, transactions, news, documents tables.
"""

import os
import sqlite3
import pandas as pd
from pathlib import Path


def create_database(db_path="data/finsight.db"):
    """Create SQLite database with schema."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Prices table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            date DATE NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL NOT NULL,
            volume REAL,
            dividends REAL DEFAULT 0,
            stock_splits REAL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, date)
        )
    """)
    
    # Transactions table (fraud data)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time_seconds INTEGER NOT NULL,
            amount REAL NOT NULL,
            v1 REAL, v2 REAL, v3 REAL, v4 REAL, v5 REAL,
            v6 REAL, v7 REAL, v8 REAL, v9 REAL, v10 REAL,
            v11 REAL, v12 REAL, v13 REAL, v14 REAL, v15 REAL,
            v16 REAL, v17 REAL, v18 REAL, v19 REAL, v20 REAL,
            v21 REAL, v22 REAL, v23 REAL, v24 REAL, v25 REAL,
            v26 REAL, v27 REAL, v28 REAL,
            is_fraud INTEGER NOT NULL CHECK(is_fraud IN (0, 1)),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # News table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS news (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            headline TEXT NOT NULL,
            source TEXT,
            url TEXT,
            published_at TIMESTAMP,
            symbol TEXT,
            sentiment_score REAL,
            sentiment_label TEXT CHECK(sentiment_label IN ('positive', 'negative', 'neutral')),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Documents table (for RAG)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            source_url TEXT,
            content TEXT NOT NULL,
            document_type TEXT CHECK(document_type IN ('whitepaper', 'regulation', 'news', 'docs', 'other')),
            symbol TEXT,
            published_at DATE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Create indexes for performance
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_prices_symbol_date ON prices(symbol, date)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_transactions_fraud ON transactions(is_fraud)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_news_symbol ON news(symbol)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_news_date ON news(published_at)")
    
    conn.commit()
    print(f"[OK] Database created at {db_path}")
    print(f"  Tables: prices, transactions, news, documents")
    
    return conn


def load_prices(conn):
    """Load BTC/ETH price data from CSV into prices table."""
    data_dir = Path("data/raw")
    
    for symbol in ["BTC-USD", "ETH-USD"]:
        filename = f"{symbol.replace('-', '_')}_daily.csv"
        filepath = data_dir / filename
        
        if not filepath.exists():
            print(f"  Warning: {filepath} not found, skipping {symbol}")
            continue
        
        df = pd.read_csv(filepath)
        print(f"  Loading {symbol}: {len(df)} rows...")
        
        # Standardize columns
        df = df.rename(columns={
            'Date': 'date', 'date': 'date',
            'Open': 'open', 'open': 'open',
            'High': 'high', 'high': 'high',
            'Low': 'low', 'low': 'low',
            'Close': 'close', 'close': 'close',
            'Volume': 'volume', 'volume': 'volume',
            'Dividends': 'dividends', 'dividends': 'dividends',
            'Stock Splits': 'stock_splits', 'stock_splits': 'stock_splits',
        })
        
        # Ensure required columns exist
        for col in ['dividends', 'stock_splits']:
            if col not in df.columns:
                df[col] = 0
        
        # Prepare for insertion
        df['symbol'] = symbol
        df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
        
        columns = ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'dividends', 'stock_splits']
        df_insert = df[columns]
        
        # Insert with REPLACE to handle duplicates
        df_insert.to_sql('prices', conn, if_exists='replace', index=False, 
                        schema=None) # This replaces table, we'll handle differently
        
        # Actually append (we already created table, so use append)
        # First, clear and reload properly
        # (The above replace is okay for initial load)
    
    print("  [OK] Prices loaded")


def load_prices_append(conn):
    """Load prices using append mode (preserves schema)."""
    data_dir = Path("data/raw")
    cursor = conn.cursor()
    
    # Clear existing data
    cursor.execute("DELETE FROM prices")
    conn.commit()
    
    for symbol in ["BTC-USD", "ETH-USD"]:
        filename = f"{symbol.replace('-', '_')}_daily.csv"
        filepath = data_dir / filename
        
        if not filepath.exists():
            print(f"  Warning: {filepath} not found, skipping {symbol}")
            continue
        
        df = pd.read_csv(filepath)
        print(f"  Loading {symbol}: {len(df)} rows...")
        
        # Standardize column names (lowercase)
        df.columns = [c.lower() for c in df.columns]
        
        # Handle date column variations
        date_col = None
        for col in ['date', 'index', 'datetime']:
            if col in df.columns:
                date_col = col
                break
        
        if date_col is None:
            print(f"  Error: No date column found in {filepath}")
            continue
        
        df = df.rename(columns={date_col: 'date'})
        
        # Ensure dividends/stock_splits exist
        if 'dividends' not in df.columns:
            df['dividends'] = 0
        if 'stock splits' in df.columns:
            df = df.rename(columns={'stock splits': 'stock_splits'})
        if 'stock_splits' not in df.columns:
            df['stock_splits'] = 0
        
        df['symbol'] = symbol
        df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
        
        columns = ['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'dividends', 'stock_splits']
        df_insert = df[columns]
        
        df_insert.to_sql('prices', conn, if_exists='append', index=False)
    
    print("  [OK] Prices loaded")


def load_transactions(conn):
    """Load fraud transaction data into transactions table."""
    filepath = Path("data/raw/creditcard.csv")
    
    if not filepath.exists():
        print(f"  Warning: {filepath} not found, skipping transactions")
        return
    
    df = pd.read_csv(filepath)
    print(f"  Loading transactions: {len(df)} rows...")
    print(f"    Fraud rate: {df['Class'].mean()*100:.3f}% ({int(df['Class'].sum())} fraud cases)")
    
    # Clear existing
    cursor = conn.cursor()
    cursor.execute("DELETE FROM transactions")
    conn.commit()
    
    # Rename Class to is_fraud
    df = df.rename(columns={'Class': 'is_fraud', 'Time': 'time_seconds', 'Amount': 'amount'})
    
    # Lowercase V columns
    df.columns = [c.lower() if c.startswith('V') else c for c in df.columns]
    
    columns = ['time_seconds', 'amount'] + [f'v{i}' for i in range(1, 29)] + ['is_fraud']
    df_insert = df[columns]
    
    df_insert.to_sql('transactions', conn, if_exists='append', index=False)
    print("  [OK] Transactions loaded")


def verify_database(conn):
    """Verify database contents."""
    cursor = conn.cursor()
    
    print("\n" + "="*70)
    print("DATABASE VERIFICATION")
    print("="*70)
    
    # Prices
    cursor.execute("SELECT symbol, COUNT(*) as count, MIN(date) as min_date, MAX(date) as max_date FROM prices GROUP BY symbol")
    rows = cursor.fetchall()
    print("\nPrices table:")
    for row in rows:
        print(f"  {row[0]}: {row[1]} rows, {row[2]} to {row[3]}")
    
    # Transactions
    cursor.execute("SELECT COUNT(*) as total, SUM(is_fraud) as fraud_count FROM transactions")
    row = cursor.fetchone()
    total, fraud = row
    print(f"\nTransactions table: {total} rows, {fraud} fraud ({fraud/total*100:.3f}%)")
    
    # News & Documents (empty for now)
    cursor.execute("SELECT COUNT(*) FROM news")
    print(f"News table: {cursor.fetchone()[0]} rows (will populate in Week 7)")
    
    cursor.execute("SELECT COUNT(*) FROM documents")
    print(f"Documents table: {cursor.fetchone()[0]} rows (will populate in Week 8)")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    print("="*70)
    print("FinSight AI - Database Setup")
    print("="*70)
    
    conn = create_database()
    
    print("\nLoading data...")
    load_prices_append(conn)
    load_transactions(conn)
    
    verify_database(conn)
    
    conn.close()
    print("\n[OK] Database setup complete!")
