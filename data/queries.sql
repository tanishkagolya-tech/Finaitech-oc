-- FinSight AI - SQL Queries
-- Week 1 Deliverable: 20 commented queries demonstrating JOINs, GROUP BY, window functions
-- Database: SQLite (data/finsight.db)

-- ============================================================================
-- BASIC QUERIES (1-5)
-- ============================================================================

-- Query 1: Basic price data for BTC (latest 10 days)
-- Demonstrates: SELECT, ORDER BY, LIMIT
SELECT 
    date OVER symbol AS ticker,
    date,
    close AS closing_price,
    volume
FROM prices
WHERE symbol = 'BTC-USD'
ORDER BY date DESC
LIMIT 10;

-- Query 2: Price range statistics by symbol
-- Demonstrates: GROUP BY, aggregate functions (MIN, MAX, AVG)
SELECT 
    symbol,
    COUNT(*) AS trading_days,
    MIN(date) AS start_date,
    MAX(date) AS end_date,
    MIN(close) AS min_close,
    MAX(close) AS max_close,
    AVG(close) AS avg_close
FROM prices
GROUP BY symbol;

-- Query 3: Top 10 highest volume days for BTC
-- Demonstrates: ORDER BY with aggregate
SELECT 
    date,
    close,
    volume
FROM prices
WHERE symbol = 'BTC-USD'
ORDER BY volume DESC
LIMIT 10;

-- Query 4: Fraud rate overall and by amount buckets
-- Demonstrates: CASE expressions, GROUP BY
SELECT 
    CASE 
        WHEN amount < 10 THEN '0-10'
        WHEN amount < 50 THEN '10-50'
        WHEN amount < 100 THEN '50-100'
        WHEN amount < 500 THEN '100-500'
        ELSE '500+'
    END AS amount_bucket,
    COUNT(*) AS transaction_count,
    SUM(is_fraud) AS fraud_count,
    ROUND(CAST(SUM(is_fraud) AS FLOAT) / COUNT(*) * 100, 3) AS fraud_rate_pct
FROM transactions
GROUP BY amount_bucket
ORDER BY MIN(amount);

-- Query 5: Average transaction amount by fraud status
-- Demonstrates: GROUP BY with conditional aggregation
SELECT 
    CASE WHEN is_fraud = 1 THEN 'Fraud' ELSE 'Legit' END AS transaction_type,
    COUNT(*) AS count,
    ROUND(AVG(amount), 2) AS avg_amount,
    ROUND(MIN(amount), 2) AS min_amount,
    ROUND(MAX(amount), 2) AS max_amount
FROM transactions
GROUP BY is_fraud;

-- ============================================================================
-- WINDOW FUNCTIONS (6-12)
-- ============================================================================

-- Query 6: 7-day moving average for BTC
-- Demonstrates: Window function AVG() OVER with frame specification
SELECT 
    date,
    close,
    AVG(close) OVER (
        ORDER BY date 
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ) AS ma_7d,
    AVG(close) OVER (
        ORDER BY date 
        ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
    ) AS ma_30d
FROM prices
WHERE symbol = 'BTC-USD'
ORDER BY date DESC
LIMIT 30;

-- Query 7: Daily returns (percentage change)
-- Demonstrates: LAG() window function
SELECT 
    date,
    close,
    LAG(close) OVER (ORDER BY date) AS prev_close,
    ROUND((close - LAG(close) OVER (ORDER BY date)) / LAG(close) OVER (ORDER BY date) * 100, 3) AS daily_return_pct
FROM prices
WHERE symbol = 'BTC-USD'
ORDER BY date DESC
LIMIT 20;

-- Query 8: Log returns (used in finance for modeling)
-- Demonstrates: LAG() with mathematical functions (LN)
SELECT 
    date,
    close,
    ROUND(LN(close / LAG(close) OVER (ORDER BY date)), 6) AS log_return
FROM prices
WHERE symbol = 'ETH-USD'
ORDER BY date DESC
LIMIT 20;

-- Query 9: Rolling volatility (7-day standard deviation of returns)
-- Demonstrates: Window functions with STDDEV (SQLite approximation via AVG of squared diffs)
-- Note: SQLite doesn't have STDDEV natively, using subquery approach
WITH returns AS (
    SELECT 
        date,
        LN(close / LAG(close) OVER (ORDER BY date)) AS log_return
    FROM prices
    WHERE symbol = 'BTC-USD'
)
SELECT 
    date,
    log_return,
    AVG(log_return) OVER (
        ORDER BY date 
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ) AS avg_return_7d,
    -- Rolling volatility approximation
    SQRT(
        AVG(log_return * log_return) OVER (
            ORDER BY date 
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ) - 
        AVG(log_return) OVER (
            ORDER BY date 
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ) * AVG(log_return) OVER (
            ORDER BY date 
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        )
    ) AS volatility_7d
FROM returns
WHERE log_return IS NOT NULL
ORDER BY date DESC
LIMIT 20;

-- Query 10: Rank days by closing price (within symbol)
-- Demonstrates: ROW_NUMBER(), RANK(), DENSE_RANK()
SELECT 
    symbol,
    date,
    close,
    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY close DESC) AS rank_highest,
    RANK() OVER (PARTITION BY symbol ORDER BY close DESC) AS rank_with_ties
FROM prices
ORDER BY symbol, rank_highest
LIMIT 20;

-- Query 11: Cumulative maximum (running peak) for drawdown calculation
-- Demonstrates: MAX() OVER with UNBOUNDED PRECEDING
SELECT 
    date,
    close,
    MAX(close) OVER (ORDER BY date) AS running_max,
    ROUND((close - MAX(close) OVER (ORDER BY date)) / MAX(close) OVER (ORDER BY date) * 100, 2) AS drawdown_pct
FROM prices
WHERE symbol = 'BTC-USD'
ORDER BY date DESC
LIMIT 30;

-- Query 12: Biggest drawdown days (worst performance from peak)
-- Demonstrates: Window functions in subquery with outer filtering
WITH drawdowns AS (
    SELECT 
        date,
        close,
        MAX(close) OVER (ORDER BY date) AS peak,
        (close - MAX(close) OVER (ORDER BY date)) / MAX(close) OVER (ORDER BY date) AS dd
    FROM prices
    WHERE symbol = 'BTC-USD'
)
SELECT 
    date,
    close,
    peak,
    ROUND(dd * 100, 2) AS drawdown_pct
FROM drawdowns
ORDER BY dd ASC
LIMIT 10;

-- ============================================================================
-- JOINs AND ADVANCED QUERIES (13-20)
-- ============================================================================

-- Query 13: Compare BTC vs ETH daily performance (self-join on date)
-- Demonstrates: JOIN between same table with different filters
SELECT 
    b.date,
    b.close AS btc_close,
    e.close AS eth_close,
    ROUND((e.close / b.close) * 1000, 2) AS eth_btc_ratio_milli,
    ROUND((b.close - e.close) / e.close * 100, 2) AS btc_premium_pct
FROM prices b
INNER JOIN prices e ON b.date = e.date
WHERE b.symbol = 'BTC-USD' AND e.symbol = 'ETH-USD'
ORDER BY b.date DESC
LIMIT 20;

-- Query 14: Monthly aggregated statistics
-- Demonstrates: DATE functions, GROUP BY with expressions
SELECT 
    symbol,
    STRFTIME('%Y-%m', date) AS year_month,
    COUNT(*) AS trading_days,
    ROUND(AVG(close), 2) AS avg_close,
    ROUND(MIN(close), 2) AS monthly_low,
    ROUND(MAX(close), 2) AS monthly_high,
    ROUND(SUM(volume), 0) AS total_volume
FROM prices
GROUP BY symbol, year_month
ORDER BY symbol, year_month DESC
LIMIT 24;

-- Query 15: Correlation proxy - days when both BTC and ETH moved same direction
-- Demonstrates: Complex JOIN with LAG in subqueries
WITH btc_returns AS (
    SELECT date, 
           (close - LAG(close) OVER (ORDER BY date)) / LAG(close) OVER (ORDER BY date) AS ret
    FROM prices WHERE symbol = 'BTC-USD'
),
eth_returns AS (
    SELECT date,
           (close - LAG(close) OVER (ORDER BY date)) / LAG(close) OVER (ORDER BY date) AS ret
    FROM prices WHERE symbol = 'ETH-USD'
)
SELECT 
    b.date,
    ROUND(b.ret * 100, 2) AS btc_return_pct,
    ROUND(e.ret * 100, 2) AS eth_return_pct,
    CASE 
        WHEN b.ret > 0 AND e.ret > 0 THEN 'Both Up'
        WHEN b.ret < 0 AND e.ret < 0 THEN 'Both Down'
        WHEN b.ret > 0 AND e.ret < 0 THEN 'BTC Up, ETH Down'
        WHEN b.ret < 0 AND e.ret > 0 THEN 'BTC Down, ETH Up'
        ELSE 'Flat'
    END AS direction_pattern
FROM btc_returns b
INNER JOIN eth_returns e ON b.date = e.date
WHERE b.ret IS NOT NULL AND e.ret IS NOT NULL
ORDER BY b.date DESC
LIMIT 30;

-- Query 16: Fraud transactions by hour (time_seconds converted)
-- Demonstrates: Arithmetic in SELECT, GROUP BY
SELECT 
    CAST(time_seconds / 3600 AS INTEGER) % 24 AS hour_of_day,
    COUNT(*) AS total_transactions,
    SUM(is_fraud) AS fraud_count,
    ROUND(CAST(SUM(is_fraud) AS FLOAT) / COUNT(*) * 100, 4) AS fraud_rate_pct
FROM transactions
GROUP BY hour_of_day
ORDER BY hour_of_day;

-- Query 17: High-value transactions analysis
-- Demonstrates: WHERE with aggregates, HAVING clause
SELECT 
    symbol,
    COUNT(*) AS days_above_50000,
    ROUND(AVG(close), 2) AS avg_close_on_high_days
FROM prices
WHERE close > 50000
GROUP BY symbol
HAVING COUNT(*) > 10
ORDER BY days_above_50000 DESC;

-- Query 18: Year-over-year growth by symbol
-- Demonstrates: Self-join on year for YoY comparison
WITH yearly AS (
    SELECT 
        symbol,
        CAST(STRFTIME('%Y', date) AS INTEGER) AS year,
        AVG(close) AS avg_price,
        MAX(close) AS year_high,
        MIN(close) AS year_low
    FROM prices
    GROUP BY symbol, year
)
SELECT 
    y1.symbol,
    y1.year,
    ROUND(y1.avg_price, 2) AS avg_price,
    ROUND(y1.year_high, 2) AS year_high,
    ROUND(y1.year_low, 2) AS year_low,
    ROUND((y1.avg_price - y2.avg_price) / y2.avg_price * 100, 2) AS yoy_growth_pct
FROM yearly y1
LEFT JOIN yearly y2 ON y1.symbol = y2.symbol AND y1.year = y2.year + 1
ORDER BY y1.symbol, y1.year;

-- Query 19: Consecutive up/down days streaks
-- Demonstrates: Window functions with gaps-and-islands pattern
WITH price_changes AS (
    SELECT 
        date,
        close,
        CASE WHEN close > LAG(close) OVER (ORDER BY date) THEN 1
             WHEN close < LAG(close) OVER (ORDER BY date) THEN -1
             ELSE 0 END AS direction
    FROM prices
    WHERE symbol = 'BTC-USD'
),
marked AS (
    SELECT 
        date,
        direction,
        ROW_NUMBER() OVER (ORDER BY date) - 
        ROW_NUMBER() OVER (PARTITION BY direction ORDER BY date) AS island_id
    FROM price_changes
    WHERE direction != 0
)
SELECT 
    direction,
    island_id,
    COUNT(*) AS streak_days,
    MIN(date) AS streak_start,
    MAX(date) AS streak_end
FROM marked
GROUP BY direction, island_id
ORDER BY streak_days DESC
LIMIT 10;

-- Query 20: Volatility regime classification (simplified)
-- Demonstrates: NTILE() window function for quantile buckets
WITH returns AS (
    SELECT 
        symbol,
        date,
        close,
        LN(close / LAG(close) OVER (PARTITION BY symbol ORDER BY date)) AS log_return
    FROM prices
)
SELECT 
    symbol,
    date,
    ROUND(log_return * 100, 3) AS return_pct,
    NTILE(4) OVER (PARTITION BY symbol ORDER BY ABS(log_return)) AS volatility_quartile,
    CASE NTILE(4) OVER (PARTITION BY symbol ORDER BY ABS(log_return))
        WHEN 1 THEN 'Low Vol'
        WHEN 2 THEN 'Medium Vol'
        WHEN 3 THEN 'High Vol'
        WHEN 4 THEN 'Extreme Vol'
    END AS regime
FROM returns
WHERE log_return IS NOT NULL
ORDER BY symbol, date DESC
LIMIT 40;

-- ============================================================================
-- END OF QUERIES
-- ============================================================================
