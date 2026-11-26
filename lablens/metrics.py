"""Scoring. Everything is compared after normalisation to canonical units, so 6.1 mmol/L and 110 mg/dL
glucose count as the same answer, and a wrong unit shows up as a wrong value."""

from __future__ import annotations

from .schema import normalise
from .verify import numbers_in


def _items(record: dict | None) -> dict[str, float]:
    if not record:
        return {}
    return {t["test"]: t["value"] for t in normalise(record)["tests"]}


def score(rows: list[dict]) -> dict:
    """rows: [{"report", "truth", "pred" (parsed dict or None), "verified" (dict)}]"""
    n = len(rows)
    valid = sum(r["pred"] is not None for r in rows)
    date_ok = sum(bool(r["pred"]) and r["pred"].get("date") == r["truth"]["date"] for r in rows)

    def prf(key: str) -> tuple[float, float, float, int, int]:
        tp = fp = fn = exact = 0
        for r in rows:
            gold, pred = _items(r["truth"]), _items(r[key])
            hit = sum(1 for k, v in pred.items() if k in gold and abs(gold[k] - v) < 1e-6)
            tp += hit
            fp += len(pred) - hit
            fn += len(gold) - hit
            exact += int(hit == len(gold) == len(pred) and (r[key] or {}).get("date") == r["truth"]["date"])
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        return p, rc, f1, exact, fp

    p, rc, f1, exact, fp = prf("pred")
    vp, vrc, vf1, vexact, vfp = prf("verified")

    halluc = total_pred = 0
    for r in rows:
        printed = numbers_in(r["report"])
        for t in (r["pred"] or {}).get("tests", []) if isinstance((r["pred"] or {}).get("tests"), list) else []:
            if isinstance(t, dict) and isinstance(t.get("value"), (int, float)):
                total_pred += 1
                halluc += float(t["value"]) not in printed

    return {
        "reports": n,
        "valid_json_pct": 100 * valid / n,
        "date_accuracy_pct": 100 * date_ok / n,
        "precision_pct": 100 * p,
        "recall_pct": 100 * rc,
        "f1_pct": 100 * f1,
        "report_exact_match_pct": 100 * exact / n,
        "wrong_values": fp,
        "invented_numbers_pct": 100 * halluc / total_pred if total_pred else 0.0,
        "after_verifier_precision_pct": 100 * vp,
        "after_verifier_recall_pct": 100 * vrc,
        "after_verifier_wrong_values": vfp,
    }
