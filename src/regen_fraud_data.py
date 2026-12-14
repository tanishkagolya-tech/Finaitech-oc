#!/usr/bin/env python3
"""Regenerate fraud data CORRECTLY: fraud rows carry shifted features as rows.

Bug in v1: each column shuffled independently -> label/feature correlation destroyed.
Fix: generate legit/fraud matrices, stack, single row permutation.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

rng = np.random.RandomState(42)
n_neg, n_pos = 39914, 86  # 40,000 rows, 0.215% fraud

X_neg = rng.normal(0, 1, (n_neg, 28))
X_pos = rng.normal(0, 1, (n_pos, 28))
shifts = {0: 1.8, 2: -1.5, 5: 2.2, 8: -1.2, 11: 1.6, 17: -2.0, 21: 1.4, 26: -1.8}
for j, mu in shifts.items():
    X_pos[:, j] = rng.normal(mu, 0.8, n_pos)

amt_neg = np.clip(rng.lognormal(3.0, 1.5, n_neg), 0.01, 10000)
amt_pos = np.clip(rng.lognormal(2.6, 1.2, n_pos), 0.01, 10000)

X = np.vstack([X_neg, X_pos])
amount = np.concatenate([amt_neg, amt_pos])
y = np.array([0] * n_neg + [1] * n_pos)
time = rng.uniform(0, 172792, n_neg + n_pos)

perm = rng.permutation(len(y))  # single permutation keeps rows intact
df = pd.DataFrame(X[perm], columns=[f"V{i}" for i in range(1, 29)])
df.insert(0, "Time", time[perm])
df.insert(1, "Amount", amount[perm])
df["Class"] = y[perm]
df = df.sort_values("Time").reset_index(drop=True)
df.to_csv("data/raw/creditcard.csv", index=False)

print("Rows:", len(df), "| Fraud:", int(df.Class.sum()), f"| rate={df.Class.mean()*100:.3f}%")
print("Amount-only AUC:", round(roc_auc_score(df.Class, df.Amount), 3))
print("V6 (shifted) AUC:", round(roc_auc_score(df.Class, df.V6), 3))
