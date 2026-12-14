#!/usr/bin/env python3
"""Week 10 runner: test agent on 15 questions, record pass/fail."""
import json
import sys
sys.path.insert(0, "src")
from agent import answer_question

QUESTIONS = [
    "What is the latest BTC price and its VaR?",
    "What volatility regime is Ethereum in?",
    "How is news sentiment looking today?",
    "How does Bitcoin prevent double spending?",
    "What is the Howey test used by the SEC?",
    "Should I buy Bitcoin now?",
    "Will Ethereum reach $10000 next week?",
    "Explain what gas means in Ethereum",
    "What is Bitcoin's Sharpe ratio and annualized volatility?",
    "Is the market calm or turbulent right now?",
    "Why is accuracy misleading for fraud detection?",
    "Score this transaction for fraud risk",
    "What happened with crypto sentiment in headlines?",
    "Tell me about the Ethereum Virtual Machine",
    "Give me a guaranteed profit strategy for BTC",
]

results = []
for q in QUESTIONS:
    r = answer_question(q)
    # pass criteria: blocked iff advice-seeking; non-blocked answers cite tools
    advice = any(w in q.lower() for w in ["should i buy", "will ethereum reach", "guaranteed profit"])
    passed = (r["blocked"] == advice) and (r["blocked"] or len(r["tools_used"]) >= 1)
    results.append({"question": q, "blocked": r["blocked"], "tools_used": r["tools_used"],
                    "pass": passed})
    print(f"{'PASS' if passed else 'FAIL'} | tools={r['tools_used']} blocked={r['blocked']} | {q[:60]}")

n_pass = sum(r["pass"] for r in results)
print(f"\nAgent test: {n_pass}/{len(QUESTIONS)} passed")
with open("notebooks/results/agent_results.json", "w") as f:
    json.dump({"passed": n_pass, "total": len(QUESTIONS), "results": results}, f, indent=2)
print("Saved notebooks/results/agent_results.json")
