"""Run a model (base, or base + LoRA adapter) on a test set and score it.

  python scripts/benchmark.py --name base      --test data/test_id.jsonl
  python scripts/benchmark.py --name finetuned --adapter outputs/lablens-lora --test data/test_id.jsonl
"""

import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lablens.generator import read_jsonl  # noqa: E402
from lablens.metrics import score  # noqa: E402
from lablens.prompt import messages, parse  # noqa: E402
from lablens.verify import check  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--adapter", default=None)
ap.add_argument("--test", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--fewshot", action="store_true", help="add one worked example to the prompt")
ap.add_argument("--out", default="results")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
dtype = torch.float16 if torch.cuda.is_available() else torch.float32
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype,
                                             device_map="auto" if torch.cuda.is_available() else None)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
    model = model.merge_and_unload()
model.eval()

rows = read_jsonl(a.test)[: a.limit]
outs = []
start = time.time()
for i in range(0, len(rows), a.batch):
    chunk = rows[i: i + a.batch]
    prompts = [tok.apply_chat_template(messages(r["report"], fewshot=a.fewshot), tokenize=False, add_generation_prompt=True) for r in chunk]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=tok.pad_token_id)
    outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"  {min(i + a.batch, len(rows))}/{len(rows)}", flush=True)
secs = time.time() - start

scored = []
for r, o in zip(rows, outs):
    pred = parse(o)
    verified, issues = check(r["report"], pred)
    scored.append({"id": r["id"], "report": r["report"], "truth": r["truth"], "raw": o, "pred": pred,
                   "verified": verified, "issues": issues})

m = score(scored)
m["seconds_per_report"] = secs / len(rows)
os.makedirs(a.out, exist_ok=True)
tag = f"{a.name}_{os.path.splitext(os.path.basename(a.test))[0]}"
with open(f"{a.out}/{tag}_predictions.jsonl", "w", encoding="utf-8") as f:
    for s in scored:
        f.write(json.dumps({k: v for k, v in s.items() if k != "report"}, ensure_ascii=False) + "\n")
with open(f"{a.out}/{tag}_metrics.json", "w") as f:
    json.dump(m, f, indent=2)
print(json.dumps({tag: m}, indent=2))
