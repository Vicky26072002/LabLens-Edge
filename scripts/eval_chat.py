"""Measure the chat agent.

Five fictional patients, each with four yearly reports. For each patient we ask questions whose correct
tool (and test) is known, and measure:
  tool accuracy    did the model itself pick the right tool (before any fallback)
  test accuracy    for trend questions, did it pick the right test
  grounded answers share of answers whose every number appears in the tool result or notes
  seconds          time per question (routing + answer)
The records given to the agent are the ground-truth records, so this isolates the chat step.
"""

import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lablens.chat import ask  # noqa: E402
from lablens.generator import make_history  # noqa: E402

TREND = [("How has my fasting sugar changed over the years?", "fasting_glucose"),
         ("Is my HbA1c going up?", "hba1c"),
         ("Show me my LDL cholesterol history.", "ldl"),
         ("What is happening with my HDL?", "hdl"),
         ("Has my vitamin D improved?", "vitamin_d")]
OTHER = [("Which of my results are outside the normal range?", "list_abnormal"),
         ("Is anything abnormal in my latest reports?", "list_abnormal"),
         ("Give me a summary of all my tests.", "overview"),
         ("Summarise my whole health record.", "overview")]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--adapter", default=None)
ap.add_argument("--name", required=True)
ap.add_argument("--patients", type=int, default=5)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
gpu = torch.cuda.is_available()
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if gpu else torch.float32,
                                             device_map="auto" if gpu else None)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)  # not merged: chat switches the adapter off
model.eval()

log, tool_ok, test_ok, n_trend, grounded, secs = [], 0, 0, 0, 0, 0.0
for p in range(a.patients):
    records = [t for _, t in make_history(seed=100 + p)]
    for q, gold in TREND + OTHER:
        t0 = time.time()
        r = ask(model, tok, records, q)
        secs += time.time() - t0
        gold_tool = "get_trend" if gold not in ("list_abnormal", "overview") else gold
        tool_ok += r["model_tool"] == gold_tool
        if gold_tool == "get_trend":
            n_trend += 1
            test_ok += r["model_tool"] == "get_trend" and r["model_args"].get("test") == gold
        grounded += not r["unsupported_numbers"]
        log.append({"patient": p, "question": q, "gold": gold, **r})

n = len(log)
m = {"questions": n, "tool_accuracy_pct": 100 * tool_ok / n, "trend_test_accuracy_pct": 100 * test_ok / n_trend,
     "grounded_answers_pct": 100 * grounded / n, "seconds_per_question": secs / n}
os.makedirs("results", exist_ok=True)
json.dump(m, open(f"results/chat_{a.name}_metrics.json", "w"), indent=2)
with open(f"results/chat_{a.name}_log.jsonl", "w", encoding="utf-8") as f:
    for row in log:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(json.dumps({f"chat_{a.name}": m}, indent=2))
for row in log[:3]:
    print(f"\nQ: {row['question']}\n  tool: {row['model_tool']} {row['model_args']}\n  A: {row['answer']}")
