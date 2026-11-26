"""LoRA fine-tuning of a small open model on the synthetic reports.

Runs on a free Google Colab T4 GPU (16 GB). Only the answer tokens are trained on (the prompt is masked),
so the model learns to read reports, not to repeat instructions.
"""

import argparse
import math
import os
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lablens.generator import read_jsonl  # noqa: E402
from lablens.prompt import messages, target  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--data", default="data/train.jsonl")
ap.add_argument("--out", default="outputs/lablens-lora")
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--max_len", type=int, default=1536)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# native bf16 needs Ampere or newer; a T4 reports bf16 as "supported" but emulates it ~10x slower
bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=(torch.bfloat16 if bf16 else torch.float16) if torch.cuda.is_available() else torch.float32,
                                             device_map="auto")
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
for p in model.parameters():  # LoRA weights in fp32 so fp16 mixed precision can unscale them
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()


class DS(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.items = []
        for r in rows:
            prompt = tok.apply_chat_template(messages(r["report"]), tokenize=False, add_generation_prompt=True)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tok(target(r["truth"]) + tok.eos_token, add_special_tokens=False)["input_ids"]
            ids = (p_ids + a_ids)[: a.max_len]
            labels = ([-100] * len(p_ids) + a_ids)[: a.max_len]
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    n = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), n), tok.pad_token_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
        lab[i, : len(y)] = torch.tensor(y)
        att[i, : len(x)] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


ds = DS(read_jsonl(a.data))
print(f"{len(ds)} training examples, longest {max(len(x[0]) for x in ds.items)} tokens")

steps = math.ceil(len(ds) / (a.batch * a.accum) * a.epochs)
args = TrainingArguments(
    output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine",
    warmup_steps=max(1, int(0.05 * steps)), per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum,
    logging_steps=10, save_strategy="no", report_to="none", fp16=torch.cuda.is_available() and not bf16, bf16=bf16,
    remove_unused_columns=False, gradient_checkpointing=True,
)
start = time.time()
Trainer(model=model, args=args, train_dataset=ds, data_collator=collate).train()
model.save_pretrained(a.out)
tok.save_pretrained(a.out)
print(f"training took {(time.time() - start) / 60:.1f} min; adapter saved to {a.out}")
