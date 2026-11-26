"""Rule-based safety check that runs after the model.

A wrong number in a health record is worse than a missing one, so every value the model returns is
checked with plain code before it is shown. Anything that fails is removed and reported.
"""

from __future__ import annotations

import re
from datetime import date

from .schema import TESTS, to_canonical

_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


def numbers_in(text: str) -> set[float]:
    return {float(m) for m in _NUM.findall(text)}


def check(report: str, record: dict | None) -> tuple[dict, list[str]]:
    """Return (cleaned_record, issues). cleaned_record keeps only test entries that passed every check."""
    if record is None:
        return {"date": None, "lab": None, "tests": []}, ["output is not valid JSON"]
    issues: list[str] = []
    printed = numbers_in(report)

    d = record.get("date")
    try:
        date.fromisoformat(str(d))
    except ValueError:
        issues.append(f"date '{d}' is not a valid YYYY-MM-DD date")
        d = None

    kept, seen = [], set()
    for t in record.get("tests", []) if isinstance(record.get("tests"), list) else []:
        if not isinstance(t, dict):
            issues.append("test entry is not an object")
            continue
        name, value, unit = t.get("test"), t.get("value"), t.get("unit")
        if name not in TESTS:
            issues.append(f"unknown test '{name}'")
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            issues.append(f"{name}: value '{value}' is not a number")
            continue
        if float(value) not in printed:
            issues.append(f"{name}: value {value} does not appear anywhere in the report (possible hallucination)")
            continue
        if unit is not None and unit not in TESTS[name]["units"]:
            issues.append(f"{name}: unit '{unit}' is not valid for this test")
            continue
        canon = to_canonical(name, float(value), unit)
        lo, hi = TESTS[name]["plausible"]
        if canon is None or not (lo <= canon <= hi):
            issues.append(f"{name}: {canon} {TESTS[name]['unit']} is outside the humanly possible range")
            continue
        if name in seen:
            issues.append(f"{name}: reported twice")
            continue
        seen.add(name)
        kept.append({"test": name, "value": value, "unit": unit})
    return {"date": d, "lab": record.get("lab"), "tests": kept}, issues
