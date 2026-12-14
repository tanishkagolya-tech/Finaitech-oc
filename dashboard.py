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
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;700;800&family=Inter:wght@400;500;600&display=swap');
.stApp {
    background: linear-gradient(135deg, #fef9f3, #e0f2fe, #ede9fe, #ecfdf5, #fef9f3);
    background-size: 400% 400%;
    animation: gradientBG 18s ease infinite;
    color: #1e293b;
    font-family: 'Inter', sans-serif;
}
@keyframes gradientBG { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
.stApp::before, .stApp::after {
    content: ""; position: fixed; border-radius: 50%; pointer-events: none; z-index: 0; filter: blur(90px); opacity: .45;
}
.stApp::before { width: 520px; height: 520px; background: #7dd3fc; top: -180px; left: -120px; }
.stApp::after { width: 520px; height: 520px; background: #c4b5fd; bottom: -200px; right: -100px; }
[data-testid="stMainBlockContainer"] { position: relative; z-index: 1; max-width: 1200px; padding-top: 2rem; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(255,255,255,.85), rgba(224,242,254,.8));
    border-right: 1px solid rgba(100,116,139,.18); backdrop-filter: blur(16px);
}
[data-testid="stSidebar"] * { color: #1e293b !important; }
h1 {
    font-family: 'Poppins', sans-serif !important; font-weight: 800 !important; font-size: 2.6rem !important;
    background: linear-gradient(90deg, #0284c7, #7c3aed, #db2777); -webkit-background-clip: text; background-clip: text; color: transparent !important;
    text-shadow: none; padding-bottom: .5rem;
}
h2, h3 { font-family: 'Poppins', sans-serif !important; color: #334155 !important; }
p, li, label, .stMarkdown { color: #334155 !important; }
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(255,255,255,.9), rgba(255,255,255,.55));
    border: 1px solid rgba(100,116,139,.18); border-radius: 18px; padding: 18px 20px;
    box-shadow: 0 10px 28px rgba(100,116,139,.16), inset 0 1px 0 rgba(255,255,255,.8); backdrop-filter: blur(14px);
}
[data-testid="stMetricValue"] { color: #0284c7 !important; font-family: 'Poppins', sans-serif !important; font-weight: 700; }
[data-testid="stMetricLabel"] { color: #64748b !important; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; font-size: .78rem; }
button[data-baseweb="tab"] {
    border-radius: 999px !important; padding: 10px 20px !important; margin: 4px;
    background: rgba(255,255,255,.75); color: #334155 !important; border: 1px solid rgba(100,116,139,.2);
    font-weight: 600; transition: all .3s ease;
}
button[data-baseweb="tab"]:hover { transform: translateY(-2px); background: #e0f2fe; }
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(90deg, #0284c7, #7c3aed, #db2777) !important; color: #fff !important;
    box-shadow: 0 8px 24px rgba(124,58,237,.35); border: none;
}
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #06b6d4, #8b5cf6, #ec4899); background-size: 180% 100%;
    color: #fff !important; border: none; border-radius: 999px; padding: .65rem 1.6rem;
    font-weight: 700; letter-spacing: .02em; transition: all .3s ease; box-shadow: 0 10px 26px rgba(139,92,246,.4);
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px) scale(1.02); background-position: 90% 50%; box-shadow: 0 14px 34px rgba(236,72,153,.45); color: #fff !important;
}
[data-testid="stPlotlyChart"], .stAlert, [data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,.75) !important; border: 1px solid rgba(100,116,139,.15) !important;
    border-radius: 18px !important; box-shadow: 0 10px 28px rgba(100,116,139,.14); backdrop-filter: blur(12px);
}
.stTextInput input, .stTextArea textarea, .stNumberInput input, .stSelectbox div[data-baseweb="select"] > div {
    background: rgba(255,255,255,.9) !important; border: 1px solid rgba(100,116,139,.25) !important;
    border-radius: 12px !important; color: #1e293b !important; caret-color: #0284c7;
}
.stTextInput input:focus, .stTextArea textarea:focus, .stNumberInput input:focus {
    border-color: #0284c7 !important; box-shadow: 0 0 0 3px rgba(2,132,199,.18) !important;
}
[data-testid="stSlider"] {
    background: rgba(255,255,255,.7); border: 1px solid rgba(100,116,139,.15);
    border-radius: 14px; padding: 10px 14px; margin-bottom: 4px;
}
[data-testid="stSlider"] label p { color: #334155 !important; font-weight: 600; }
[data-testid="stSlider"] div[data-baseweb="slider"] {
    background: #e2e8f0 !important; border-radius: 999px; height: 8px;
}
[data-testid="stSlider"] div[data-baseweb="slider"] > div {
    background: linear-gradient(90deg,#38bdf8,#a78bfa) !important; border-radius: 999px;
}
[data-testid="stSlider"] [role="slider"] {
    background: #ffffff !important; border: 2px solid #7c3aed !important;
    box-shadow: 0 2px 8px rgba(124,58,237,.35) !important;
}
.stCaption, [data-testid="stCaptionContainer"] p { color: #64748b !important; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: #e2e8f0; }
::-webkit-scrollbar-thumb { background: linear-gradient(180deg,#38bdf8,#a78bfa); border-radius: 999px; }
::selection { background: #a78bfa; color: #fff; }
</style>
""", unsafe_allow_html=True)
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
        score = lex.score(text)
        label = lex.label(text)
        c1, c2 = st.columns(2)
        c1.metric("Sentiment score (-1 to 1)", f"{score:.4f}")
        c2.metric("Label", label.capitalize())
        st.progress((score + 1) / 2)
        if label == "positive":
            st.success("Headline reads positive - bullish tone detected.")
        elif label == "negative":
            st.error("Headline reads negative - bearish tone detected.")
        else:
            st.info("Headline is roughly neutral.")

with tab4:
    st.subheader("Ask the analyst agent")
    q = st.text_input("Question", "What is the latest BTC price and its VaR?")
    if st.button("Ask"):
        from agent import answer_question
        r = answer_question(q)
        st.write(r["answer"])
        st.write(f"Tools used: {r['tools_used']}")

st.caption("FinSight AI — Tanishka Golya | B.Tech AI & Data Science")
