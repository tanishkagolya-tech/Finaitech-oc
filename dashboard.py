"""
FinSight AI Streamlit dashboard (Week 11).
Run: streamlit run dashboard.py
Shows: price/vol charts, risk metrics, fraud scorer, sentiment, analyst chat.
Disclaimer shown on every page (analysis tool, not investment advice).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from paths import DB_PATH  # noqa: E402

st.set_page_config(page_title="FinSight AI", layout="wide")
st.title("FinSight AI — Crypto & Fintech Risk Intelligence")
st.warning("Analysis and learning tool only — NOT investment advice. "
           "This system does not predict prices or recommend trades.")

try:
    import sqlite3
    conn = sqlite3.connect(DB_PATH)
    prices = pd.read_sql("SELECT * FROM prices ORDER BY date", conn, parse_dates=["date"])
    conn.close()
except Exception as e:
    st.error(f"Database not found ({e}). Run: python src/setup_db.py")
    st.stop()

symbol = st.sidebar.selectbox("Symbol", ["BTC-USD", "ETH-USD"])
d = prices[prices.symbol == symbol].copy()
d["log_ret"] = np.log(d["close"] / d["close"].shift(1))
d["roll_vol"] = d["log_ret"].rolling(30).std() * np.sqrt(365) * 100

tab1, tab2, tab3, tab4 = st.tabs(["Market & Risk", "Fraud Scorer", "Sentiment", "Analyst Chat"])

with tab1:
    fig = go.Figure(go.Scatter(x=d["date"], y=d["close"], name="close"))
    st.plotly_chart(fig, use_container_width=True)
    fig2 = go.Figure(go.Scatter(x=d["date"], y=d["roll_vol"], name="30d vol %"))
    st.plotly_chart(fig2, use_container_width=True)
    from risk import historical_var, sharpe_ratio, detect_regimes
    lr = d["log_ret"].dropna()
    c1, c2, c3 = st.columns(3)
    c1.metric("VaR 95% (daily)", f"{historical_var(lr, 0.95)*100:.2f}%")
    c2.metric("Sharpe", f"{sharpe_ratio(lr):.3f}")
    reg = detect_regimes(d.set_index("date")["close"])
    c3.metric("Current regime", reg.iloc[-1]["regime_name"])

with tab2:
    st.subheader("Score a transaction for fraud risk")
    amount = st.number_input("Amount ($)", min_value=0.0, value=50.0)
    v_cols = [f"v{i}" for i in range(1, 29)]
    feats = {c: st.slider(c, -5.0, 5.0, 0.0, 0.1) for c in v_cols}
    if st.button("Score transaction"):
        from agent import tool_score_transaction
        feats["amount"] = amount
        try:
            out = tool_score_transaction(feats)
            st.write(out)
        except FileNotFoundError:
            st.error("Fraud model not trained. Run: python src/fraud_week34.py")

with tab3:
    st.subheader("News sentiment (lexicon scorer)")
    text = st.text_area("Headline", "Bitcoin surges on ETF approval amid strong institutional adoption")
    if st.button("Analyze sentiment"):
        from sentiment import LexiconScorer
        lex = LexiconScorer()
        st.write({"score": round(lex.score(text), 4), "label": lex.label(text)})

with tab4:
    st.subheader("Ask the analyst agent")
    q = st.text_input("Question", "What is the latest BTC price and its VaR?")
    if st.button("Ask"):
        from agent import answer_question
        r = answer_question(q)
        st.write(r["answer"])
        st.write(f"Tools used: {r['tools_used']}")

st.caption("FinSight AI — Tanishka Golya | B.Tech AI & Data Science")
