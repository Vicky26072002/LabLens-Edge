"""Collect the four metric files into one comparison table (printed and saved to results/summary.md)."""
import json
import os

ROWS = [("valid_json_pct", "Valid JSON output (%)"), ("date_accuracy_pct", "Date correct (%)"),
        ("precision_pct", "Precision (%)"), ("recall_pct", "Recall (%)"), ("f1_pct", "F1 (%)"),
        ("report_exact_match_pct", "Whole report exactly right (%)"), ("wrong_values", "Wrong values (count)"),
        ("invented_numbers_pct", "Numbers not in the report (%)"),
        ("after_verifier_precision_pct", "Precision after safety check (%)"),
        ("after_verifier_wrong_values", "Wrong values after safety check (count)"),
        ("seconds_per_report", "Seconds per report (T4, batched)")]
COLS = [("base", "test_id", "Base (seen formats)"), ("fewshot", "test_id", "Base + example (seen)"),
        ("finetuned", "test_id", "Fine-tuned (seen)"), ("base", "test_ood", "Base (unseen formats)"),
        ("fewshot", "test_ood", "Base + example (unseen)"), ("finetuned", "test_ood", "Fine-tuned (unseen)")]
data = {}
for m, s, _ in COLS:
    p = f"results/{m}_{s}_metrics.json"
    data[(m, s)] = json.load(open(p)) if os.path.exists(p) else {}
lines = ["| Metric | " + " | ".join(c[2] for c in COLS) + " |", "|---|" + "---|" * len(COLS)]
for k, label in ROWS:
    cells = []
    for m, s, _ in COLS:
        v = data[(m, s)].get(k)
        cells.append("-" if v is None else (f"{v:.0f}" if "count" in label else f"{v:.2f}" if "Seconds" in label else f"{v:.1f}"))
    lines.append(f"| {label} | " + " | ".join(cells) + " |")
table = "\n".join(lines)
print(table)
os.makedirs("results", exist_ok=True)
open("results/summary.md", "w").write(table + "\n")
