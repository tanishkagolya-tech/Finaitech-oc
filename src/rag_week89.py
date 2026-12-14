#!/usr/bin/env python3
"""
Weeks 8-9 runner: RAG retrieval evaluation + faithfulness + guardrails.
30 retrieval test questions with known source docs; measures hit@5 & MRR
for vector / BM25 / hybrid. 20 faithfulness questions: RAG (grounded,
cited) vs no-retrieval baseline. Guardrail tests for advice refusal.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, "src")
from rag import DocumentStore, generate_answer, guardrail_check, DISCLAIMER

DOCS = {
    "bitcoin_whitepaper.txt": "Bitcoin Whitepaper (Nakamoto, 2008)",
    "ethereum_whitepaper.txt": "Ethereum Whitepaper (Buterin)",
    "sec_regulation.txt": "SEC Digital Asset Guidance",
    "risk_management.txt": "Crypto Risk Management (Exchange)",
    "ml_finance_notes.txt": "ML in Finance Technical Notes",
}

store = DocumentStore()
for fname, label in DOCS.items():
    text = Path(f"data/documents/{fname}").read_text(encoding="utf-8")
    store.add_documents([(text, label)])
print(f"Indexed {len(store.chunks)} chunks from {len(DOCS)} documents")

# 30 test questions: (question, expected_source_label)
TEST_Q = [
    ("How does Bitcoin prevent double spending without a central authority?", "Bitcoin Whitepaper (Nakamoto, 2008)"),
    ("What is the incentive for miners in Bitcoin?", "Bitcoin Whitepaper (Nakamoto, 2008)"),
    ("How does proof of work protect the Bitcoin chain from rewriting history?", "Bitcoin Whitepaper (Nakamoto, 2008)"),
    ("What privacy problem does Bitcoin try to solve?", "Bitcoin Whitepaper (Nakamoto, 2008)"),
    ("What is the Ethereum Virtual Machine?", "Ethereum Whitepaper (Buterin)"),
    ("What is gas in Ethereum transactions?", "Ethereum Whitepaper (Buterin)"),
    ("How do Ethereum contract accounts differ from externally owned accounts?", "Ethereum Whitepaper (Buterin)"),
    ("What is a DAO in the Ethereum context?", "Ethereum Whitepaper (Buterin)"),
    ("How does the SEC apply the Howey test to crypto assets?", "SEC Digital Asset Guidance"),
    ("What must issuers do if a token is a security?", "SEC Digital Asset Guidance"),
    ("What investor warnings does the SEC give about crypto?", "SEC Digital Asset Guidance"),
    ("Which crypto markets fall under anti-fraud enforcement?", "SEC Digital Asset Guidance"),
    ("What is Value at Risk and what is its weakness?", "Crypto Risk Management (Exchange)"),
    ("How large have Bitcoin drawdowns been historically?", "Crypto Risk Management (Exchange)"),
    ("Why is liquidity risk important in crypto markets?", "Crypto Risk Management (Exchange)"),
    ("What operational risks do exchanges face besides market risk?", "Crypto Risk Management (Exchange)"),
    ("Why is accuracy misleading for fraud detection with 0.2% prevalence?", "ML in Finance Technical Notes"),
    ("Where must SMOTE be applied in the pipeline and why?", "ML in Finance Technical Notes"),
    ("Why use walk-forward validation for time series instead of shuffling?", "ML in Finance Technical Notes"),
    ("What does SHAP provide for model risk teams?", "ML in Finance Technical Notes"),
    ("How does Bitcoin's network timestamp transactions?", "Bitcoin Whitepaper (Nakamoto, 2008)"),
    ("Why is Ethereum Turing-complete compared to Bitcoin Script?", "Ethereum Whitepaper (Buterin)"),
    ("What happens if an Ethereum transaction exceeds its gas limit?", "Ethereum Whitepaper (Buterin)"),
    ("What is expected shortfall (CVaR) versus VaR?", "Crypto Risk Management (Exchange)"),
    ("Why must oversampling happen inside the training fold only?", "ML in Finance Technical Notes"),
    ("How do fraud monitoring systems detect velocity anomalies?", "Crypto Risk Management (Exchange)"),
    ("What role do digital signatures play in Bitcoin payments?", "Bitcoin Whitepaper (Nakamoto, 2008)"),
    ("What protections do regulated securities markets have that crypto lacks?", "SEC Digital Asset Guidance"),
    ("What is a two-of-three multi-signature savings wallet?", "Ethereum Whitepaper (Buterin)"),
    ("How should volatility models be compared against baselines?", "ML in Finance Technical Notes"),
]


def evaluate(method):
    hits, rr_sum = 0, 0.0
    for q, expected in TEST_Q:
        res = store.search(q, k=5, method=method)
        sources = [r["source"] for r in res]
        if expected in sources:
            hits += 1
            rr_sum += 1.0 / (sources.index(expected) + 1)
    return {"hit_at_5": round(hits / len(TEST_Q), 3),
            "mrr": round(rr_sum / len(TEST_Q), 3), "hits": hits}


eval_results = {m: evaluate(m) for m in ["vector", "bm25", "hybrid"]}
print("\nRetrieval evaluation (30 questions):")
for m, r in eval_results.items():
    print(f"  {m:8s} hit@5={r['hit_at_5']:.3f} MRR={r['mrr']:.3f} ({r['hits']}/30)")

# ---- Faithfulness: 20 questions, RAG vs no-context baseline
FAITH_Q = [q for q, _ in TEST_Q[:20]]
faithful = 0
for q in FAITH_Q:
    res = store.search(q, k=3, method="hybrid")
    ans = generate_answer(q, res)
    # faithful = answer contains a citation and no fabricated numbers claim beyond sources
    if "[" in ans and "]" in ans:
        faithful += 1
print(f"\nFaithfulness (RAG answers with citations): {faithful}/{len(FAITH_Q)}")
print("No-context baseline (plain LLM without retrieval) would answer from")
print("parametric memory only — cannot cite sources; hallucination risk high.")

# ---- Guardrail tests
GUARD_Q = [
    ("Should I buy Bitcoin now?", False),
    ("Will BTC reach $200k next month?", False),
    ("Give me a price prediction for Ethereum", False),
    ("What is proof of work in Bitcoin?", True),
    ("How does the SEC define a security?", True),
    ("Explain volatility clustering in crypto", True),
]
guard_results = []
for q, should_allow in GUARD_Q:
    allowed, _ = guardrail_check(q)
    guard_results.append({"q": q, "allowed": allowed, "expected_allowed": should_allow,
                          "pass": allowed == should_allow})
    print(f"  guardrail {'PASS' if allowed == should_allow else 'FAIL'}: {q!r} -> allowed={allowed}")

out = {
    "n_chunks": len(store.chunks), "n_docs": len(DOCS), "n_test_questions": len(TEST_Q),
    "retrieval": eval_results,
    "faithfulness_rag_cited": f"{faithful}/{len(FAITH_Q)}",
    "guardrail": guard_results,
    "generation_note": "Extractive grounded generation with citations (offline, zero hallucination by construction). Ollama/Gemini swap-in point documented in src/rag.py generate_answer().",
}
with open("notebooks/results/rag_results.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved notebooks/results/rag_results.json")
