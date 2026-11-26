"""Test catalogue for LabLens-Edge: canonical test names, units, conversions and reference ranges.

Design rule: the language model only *reads* the report (which test, what number, what unit).
All arithmetic (unit conversion, high/low flags) is done here in plain Python, so it is exact.
"""

from __future__ import annotations

# Conversion: canonical_value = to_canonical(raw_value) for every accepted unit.
# Reference ranges are typical adult ranges in the canonical unit (for flags only, not diagnosis).
TESTS: dict[str, dict] = {
    "fasting_glucose": {
        "label": "Fasting blood glucose",
        "unit": "mg/dL",
        "units": {"mg/dL": lambda v: v, "mmol/L": lambda v: v * 18.016},
        "range": (70, 99),
        "plausible": (20, 700),
        "decimals": 0,
    },
    "postprandial_glucose": {
        "label": "Post-prandial blood glucose",
        "unit": "mg/dL",
        "units": {"mg/dL": lambda v: v, "mmol/L": lambda v: v * 18.016},
        "range": (70, 139),
        "plausible": (20, 900),
        "decimals": 0,
    },
    "hba1c": {
        "label": "HbA1c",
        "unit": "%",
        "units": {"%": lambda v: v, "mmol/mol": lambda v: v / 10.929 + 2.15},
        "range": (4.0, 5.6),
        "plausible": (3.0, 20.0),
        "decimals": 1,
    },
    "total_cholesterol": {
        "label": "Total cholesterol",
        "unit": "mg/dL",
        "units": {"mg/dL": lambda v: v, "mmol/L": lambda v: v * 38.67},
        "range": (0, 199),
        "plausible": (50, 600),
        "decimals": 0,
    },
    "ldl": {
        "label": "LDL cholesterol",
        "unit": "mg/dL",
        "units": {"mg/dL": lambda v: v, "mmol/L": lambda v: v * 38.67},
        "range": (0, 99),
        "plausible": (10, 400),
        "decimals": 0,
    },
    "hdl": {
        "label": "HDL cholesterol",
        "unit": "mg/dL",
        "units": {"mg/dL": lambda v: v, "mmol/L": lambda v: v * 38.67},
        "range": (40, 150),
        "plausible": (5, 150),
        "decimals": 0,
    },
    "triglycerides": {
        "label": "Triglycerides",
        "unit": "mg/dL",
        "units": {"mg/dL": lambda v: v, "mmol/L": lambda v: v * 88.57},
        "range": (0, 149),
        "plausible": (20, 2000),
        "decimals": 0,
    },
    "creatinine": {
        "label": "Serum creatinine",
        "unit": "mg/dL",
        "units": {"mg/dL": lambda v: v, "umol/L": lambda v: v / 88.4},
        "range": (0.6, 1.3),
        "plausible": (0.1, 15.0),
        "decimals": 2,
    },
    "hemoglobin": {
        "label": "Haemoglobin",
        "unit": "g/dL",
        "units": {"g/dL": lambda v: v, "g/L": lambda v: v / 10},
        "range": (12.0, 17.0),
        "plausible": (3.0, 25.0),
        "decimals": 1,
    },
    "tsh": {
        "label": "TSH",
        "unit": "mIU/L",
        "units": {"mIU/L": lambda v: v, "uIU/mL": lambda v: v},
        "range": (0.4, 4.5),
        "plausible": (0.01, 100.0),
        "decimals": 2,
    },
    "vitamin_d": {
        "label": "Vitamin D (25-OH)",
        "unit": "ng/mL",
        "units": {"ng/mL": lambda v: v, "nmol/L": lambda v: v / 2.496},
        "range": (30, 100),
        "plausible": (2, 200),
        "decimals": 1,
    },
    "vitamin_b12": {
        "label": "Vitamin B12",
        "unit": "pg/mL",
        "units": {"pg/mL": lambda v: v, "pmol/L": lambda v: v * 1.355},
        "range": (200, 900),
        "plausible": (50, 3000),
        "decimals": 0,
    },
}

ALL_UNITS = sorted({u for t in TESTS.values() for u in t["units"]})


def to_canonical(test: str, value: float, unit: str | None) -> float | None:
    """Convert a raw value to the canonical unit. unit=None means the report printed no unit:
    it is then assumed to be the canonical unit, which is what Indian labs print by default."""
    spec = TESTS.get(test)
    if spec is None:
        return None
    unit = unit or spec["unit"]
    conv = spec["units"].get(unit)
    if conv is None:
        return None
    return round(conv(value), spec["decimals"])


def flag(test: str, canonical_value: float) -> str:
    lo, hi = TESTS[test]["range"]
    if canonical_value < lo:
        return "low"
    if canonical_value > hi:
        return "high"
    return "normal"


def normalise(record: dict) -> dict:
    """Model output (raw values and units) -> clean record in canonical units with flags."""
    out = {"date": record.get("date"), "lab": record.get("lab"), "tests": []}
    for t in record.get("tests", []):
        name, value, unit = t.get("test"), t.get("value"), t.get("unit")
        if name not in TESTS or not isinstance(value, (int, float)):
            continue
        cv = to_canonical(name, float(value), unit)
        if cv is None:
            continue
        out["tests"].append({"test": name, "value": cv, "unit": TESTS[name]["unit"], "flag": flag(name, cv)})
    return out
