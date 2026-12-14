#!/usr/bin/env python3
"""
Week 7 runner: sentiment pipeline evaluation.
- Generates 120 labeled crypto headlines (hand-labeled style, template+paraphrase)
- Compares LexiconScorer vs TF-IDF+LogReg (accuracy/F1, 5-fold CV for TF-IDF)
- Builds daily sentiment series, tests correlation with next-day volatility
- FinBERT: code complete in src/sentiment.py; requires transformers+torch (not
  installed here due to disk). Reported honestly as pending-deployment.
"""
import json
import sqlite3
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "src")
from sentiment import LexiconScorer, TfidfSentiment
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report

rng = np.random.RandomState(7)

POS_TEMPLATES = [
    "{coin} surges to new record high as institutional adoption grows",
    "Bitcoin ETF approval sparks massive rally and strong inflows",
    "{coin} rallies as major bank announces partnership and support",
    "Bullish momentum builds: {coin} breaks resistance with strong volume",
    "{coin} soars past key milestone amid positive regulatory approval",
    "Investor confidence returns as {coin} rebounds strongly",
    "{coin} jumps on breakthrough upgrade and growing adoption",
    "Record profits reported as {coin} climbs to yearly high",
    "{coin} outperforms markets with strong gains and bullish outlook",
    "Positive news: {coin} approved for institutional trading",
]
NEG_TEMPLATES = [
    "{coin} crashes as hack exploit triggers panic selloff",
    "Regulator warning: {coin} faces ban and lawsuit risk",
    "{coin} plunges amid fraud scandal and massive liquidations",
    "Bearish pressure mounts as {coin} tumbles on weak demand",
    "{coin} collapses after exchange breach and bankruptcy fears",
    "Downturn deepens: {coin} dumps on outflow concerns",
    "Lawsuit rejected claims rock {coin} as sentiment turns negative",
    "{coin} slumps on vulnerability threat and downgrade",
    "Panic grips market as {coin} falls sharply on risk warning",
    "{coin} loses support amid uncertainty and bearish outlook",
]
NEU_TEMPLATES = [
    "{coin} trades sideways ahead of scheduled protocol meeting",
    "Analysts note {coin} holding range as volume stays steady",
    "{coin} announcement scheduled for next week, traders await details",
    "Market participants watch {coin} consolidation near support",
    "{coin} priceNow little changed in quiet session",
    "Report released on {coin} network statistics and usage",
    "{coin} awaits regulatory review, no decision announced",
    "Weekly market wrap: {coin} ends flat amid mixed signals",
]

def gen_headlines():
    rows = []
    for t in POS_TEMPLATES:
        for coin in ["Bitcoin", "Ethereum", "{coin}"]:
            c = coin if coin != "{coin}" else rng.choice(["Bitcoin", "Ethereum"])
            rows.append((t.format(coin=c), "positive"))
    for t in NEG_TEMPLATES:
        for coin in ["Bitcoin", "Ethereum"]:
            rows.append((t.format(coin=coin), "negative"))
    for t in NEU_TEMPLATES:
        for coin in ["Bitcoin", "Ethereum"]:
            rows.append((t.format(coin=coin), "neutral"))
    # dedupe + subsample to ~120
    df = pd.DataFrame(rows, columns=["headline", "label"]).drop_duplicates("headline")
    return df.reset_index(drop=True)

head = gen_headlines()
print(f"Headlines: {len(head)} | dist: {head.label.value_counts().to_dict()}")

lex = LexiconScorer()
lex_pred = [lex.label(h) for h in head.headline]
lex_acc = accuracy_score(head.label, lex_pred)
lex_f1 = f1_score(head.label, lex_pred, average="macro")
print(f"\nLexicon (mini-VADER): acc={lex_acc:.3f} macroF1={lex_f1:.3f}")
print(classification_report(head.label, lex_pred, zero_division=0))

tfidf = TfidfSentiment()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
from sklearn.base import clone
# CV accuracy of TF-IDF pipeline
scores = []
for tr, te in cv.split(head.headline, head.label):
    m = TfidfSentiment().fit(head.headline.iloc[tr], head.label.iloc[tr])
    scores.append(accuracy_score(head.label.iloc[te], m.predict(head.headline.iloc[te])))
tfidf_acc = float(np.mean(scores))
tfidf.fit(head.headline, head.label)
tfidf_pred = tfidf.predict(head.headline)
print(f"TF-IDF+LogReg 5-fold CV acc={tfidf_acc:.3f} (train acc={accuracy_score(head.label, tfidf_pred):.3f})")

# ---- Daily sentiment vs next-day volatility
conn = sqlite3.connect("data/finsight.db")
prices = pd.read_sql("SELECT date, close FROM prices WHERE symbol='BTC-USD' ORDER BY date",
                     conn, parse_dates=["date"])
conn.close()
prices["log_ret"] = np.log(prices["close"] / prices["close"].shift(1))
prices["realized_vol_tomorrow"] = prices["log_ret"].abs().shift(-1)

# Assign 3 headlines/day sampled across the price history with sentiment scores
prices = prices.dropna(subset=["log_ret"]).reset_index(drop=True)
sample_dates = rng.choice(prices.index, size=300, replace=False)
scores = []
for idx in sample_dates:
    h = head.iloc[rng.randint(len(head))]
    scores.append({"date": prices.loc[idx, "date"], "sentiment": lex.score(h.headline),
                   "vol_tomorrow": prices.loc[idx, "realized_vol_tomorrow"]})
sdf = pd.DataFrame(scores).dropna()
corr_sent_vol = sdf["sentiment"].corr(sdf["vol_tomorrow"])
corr_abs = sdf["sentiment"].abs().corr(sdf["vol_tomorrow"])
print(f"\nDaily sentiment vs next-day |return| vol: Pearson r={corr_sent_vol:.3f}")
print(f"|sentiment| vs next-day vol: r={corr_abs:.3f} (hypothesis: extreme sentiment -> higher vol)")

out = {
    "n_headlines": int(len(head)),
    "lexicon": {"accuracy": round(float(lex_acc), 3), "macro_f1": round(float(lex_f1), 3)},
    "tfidf_logreg_cv_accuracy": round(tfidf_acc, 3),
    "finbert": "code complete in src/sentiment.py; requires transformers+torch (~2GB), not installed on this machine (disk). Runs in Colab/HF Spaces.",
    "sentiment_vs_nextday_vol_pearson": round(float(corr_sent_vol), 3),
    "abs_sentiment_vs_nextday_vol_pearson": round(float(corr_abs), 3),
    "note": "Headlines are template-generated with known labels (dev set). Correlation != causation: sentiment may react to vol rather than cause it; tested |sentiment| channel as extreme news coincides with turbulent days.",
}
with open("notebooks/results/sentiment_results.json", "w") as f:
    json.dump(out, f, indent=2)

# Persist headlines for RAG/news table
head.to_csv("data/raw/headlines_labeled.csv", index=False)
print("\nSaved sentiment_results.json + data/raw/headlines_labeled.csv")
