"""Edge check: how fast is the fine-tuned model on a CPU only (no GPU), as on a clinic laptop?

Merges the LoRA adapter into the base model and times extraction of a few reports on CPU.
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
from lablens.prompt import messages, parse  # noqa: E402
from lablens.verify import check  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--adapter", default="outputs/lablens-lora")
ap.add_argument("--test", default="data/test_id.jsonl")
ap.add_argument("--n", type=int, default=5)
a = ap.parse_args()

torch.set_num_threads(os.cpu_count() or 2)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
model.eval()

times, tokens, ok = [], 0, 0
for r in read_jsonl(a.test)[: a.n]:
    prompt = tok.apply_chat_template(messages(r["report"]), tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=400, do_sample=False, pad_token_id=tok.eos_token_id)
    times.append(time.time() - t0)
    new = out[0, enc["input_ids"].shape[1]:]
    tokens += len(new)
    _, issues = check(r["report"], parse(tok.decode(new, skip_special_tokens=True)))
    ok += not issues

m = {"cpu_threads": torch.get_num_threads(), "reports": len(times),
     "seconds_per_report": sum(times) / len(times), "tokens_per_second": tokens / sum(times),
     "passed_safety_check": ok}
os.makedirs("results", exist_ok=True)
json.dump(m, open("results/cpu_speed.json", "w"), indent=2)
print(json.dumps(m, indent=2))
