"""End-to-end demo with the fine-tuned model:
four yearly reports of one (fictional) patient from four different labs -> extraction -> safety check ->
lifetime timeline -> chat questions answered with function calling and grounded notes.
"""

import argparse
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lablens.chat import ask  # noqa: E402
from lablens.generator import make_history  # noqa: E402
from lablens.prompt import messages, parse  # noqa: E402
from lablens.timeline import summary  # noqa: E402
from lablens.verify import check  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--adapter", default="outputs/lablens-lora")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
gpu = torch.cuda.is_available()
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16 if gpu else torch.float32,
                                             device_map="auto" if gpu else None)
if a.adapter and os.path.isdir(a.adapter):
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)  # not merged: chat switches the adapter off
model.eval()

records = []
for i, (report, _truth) in enumerate(make_history()):
    prompt = tok.apply_chat_template(messages(report), tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=400, do_sample=False, pad_token_id=tok.pad_token_id)
    raw = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    clean, issues = check(report, parse(raw))
    records.append(clean)
    print(f"\n=== Report {i + 1} ({time.time() - t0:.1f}s) ===\n{report}\n--- extracted ---\n{raw}")
    print("--- safety check ---", "passed" if not issues else issues)

print("\n=== Lifetime timeline (all values converted to standard units) ===")
print("\n".join(summary(records)))

for q in ["Is my sugar getting worse over the years?",
          "Which of my results are outside the normal range?",
          "What does my LDL trend mean?"]:
    r = ask(model, tok, records, q)
    print(f"\nQ: {q}\n  tool call: {r['tool']} {r['args']}\n  tool result: {r['tool_result']}\n  A: {r['answer']}")
    print("  unsupported numbers in answer:", r["unsupported_numbers"] or "none")
