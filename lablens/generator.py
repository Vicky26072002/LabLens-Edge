"""Synthetic Indian lab-report generator with exact ground truth.

Real lab reports are private, so LabLens-Edge never trains on patient data. Instead this module
writes realistic fake reports (many layouts, test names, units, typos and distracting extra tests)
and, because it wrote them, it knows the correct answer for every one.

Some test names and two layouts are kept out of training ("held-out") and used only in the
out-of-distribution test set, to measure whether the model generalises to formats it never saw.
All lab names, doctors and patients are fictional.
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta

from .schema import TESTS

# ---------------------------------------------------------------- vocabulary
ALIASES = {  # (seen in training, held out for the OOD test)
    "fasting_glucose": (["Glucose Fasting", "Fasting Blood Sugar", "FBS", "Blood Sugar (F)",
                         "Plasma Glucose - Fasting", "GLUCOSE, FASTING (F)", "Fasting Plasma Glucose (FPG)"],
                        ["Sugar Fasting", "Glu-F"]),
    "postprandial_glucose": (["Glucose PP", "Post Prandial Blood Sugar", "PPBS", "Blood Sugar (PP)",
                              "Plasma Glucose - 2hr PP", "GLUCOSE, POST PRANDIAL (PP), 2 HOURS"],
                             ["Sugar PP", "Glu-PP 2h"]),
    "hba1c": (["HbA1c", "Glycosylated Haemoglobin (HbA1c)", "HBA1C", "Glycated Hemoglobin",
               "HbA1c (Glycosylated Hemoglobin)"], ["A1C", "Glyco Hb"]),
    "total_cholesterol": (["Total Cholesterol", "Cholesterol - Total", "CHOLESTEROL, TOTAL", "S. Cholesterol",
                           "Serum Cholesterol"], ["T. Chol", "Chol Total"]),
    "ldl": (["LDL Cholesterol", "LDL - Direct", "Cholesterol - LDL", "LDL-C", "Low Density Lipoprotein"],
            ["LDL Chol (calc)", "Bad Cholesterol (LDL)"]),
    "hdl": (["HDL Cholesterol", "HDL - Direct", "Cholesterol - HDL", "HDL-C", "High Density Lipoprotein"],
            ["HDL Chol", "Good Cholesterol (HDL)"]),
    "triglycerides": (["Triglycerides", "TRIGLYCERIDES", "S. Triglycerides", "TG", "Serum Triglycerides"],
                      ["Trigs", "Triglyceride Level"]),
    "creatinine": (["Creatinine", "Serum Creatinine", "CREATININE, SERUM", "S. Creatinine"],
                   ["Creat", "Creatinine (Jaffe)"]),
    "hemoglobin": (["Haemoglobin", "Hemoglobin", "Hb", "HAEMOGLOBIN (Hb)", "Hgb"],
                   ["Haemoglobin Conc.", "Hb Level"]),
    "tsh": (["TSH", "Thyroid Stimulating Hormone", "TSH - Ultrasensitive", "TSH (3rd Generation)", "S. TSH"],
            ["Thyrotropin", "TSH Ultra"]),
    "vitamin_d": (["Vitamin D (25-OH)", "25-Hydroxy Vitamin D", "VITAMIN D TOTAL", "Vit D3", "25 OH Vitamin D"],
                  ["Calcidiol", "Vitamin-D Total (25 OH)"]),
    "vitamin_b12": (["Vitamin B12", "VITAMIN B12", "Cyanocobalamin", "Vit B12", "Serum B12"],
                    ["Cobalamin", "B-12 Level"]),
}

UNIT_SPELLINGS = {
    "mg/dL": ["mg/dL", "mg/dl", "mg/DL", "mg%"],
    "mmol/L": ["mmol/L", "mmol/l"],
    "%": ["%"],
    "mmol/mol": ["mmol/mol"],
    "umol/L": ["umol/L", "µmol/L", "micromol/L"],
    "g/dL": ["g/dL", "gm/dl", "g/dl", "gm%"],
    "g/L": ["g/L", "gm/L"],
    "mIU/L": ["mIU/L"],
    "uIU/mL": ["uIU/mL", "µIU/mL", "microIU/mL"],
    "ng/mL": ["ng/mL", "ng/ml"],
    "nmol/L": ["nmol/L", "nmol/l"],
    "pg/mL": ["pg/mL", "pg/ml"],
    "pmol/L": ["pmol/L", "pmol/l"],
}

# raw value from canonical value, per non-canonical unit (inverse of schema conversions)
TO_RAW = {
    "mmol/L:glucose": lambda v: v / 18.016,
    "mmol/L:lipid": lambda v: v / 38.67,
    "mmol/L:tg": lambda v: v / 88.57,
    "mmol/mol": lambda v: (v - 2.15) * 10.929,
    "umol/L": lambda v: v * 88.4,
    "g/L": lambda v: v * 10,
    "uIU/mL": lambda v: v,
    "nmol/L": lambda v: v * 2.496,
    "pmol/L": lambda v: v / 1.355,
}

RAW_DECIMALS = {"mg/dL": 0, "mmol/L": 1, "%": 1, "mmol/mol": 0, "umol/L": 0, "g/dL": 1, "g/L": 0,
                "mIU/L": 2, "uIU/mL": 2, "ng/mL": 1, "nmol/L": 1, "pg/mL": 0, "pmol/L": 0}

# realistic canonical-value sampling: (normal_low, normal_high, abnormal_low, abnormal_high)
SAMPLING = {
    "fasting_glucose": (75, 99, 100, 260), "postprandial_glucose": (90, 139, 140, 380),
    "hba1c": (4.6, 5.6, 5.7, 11.5), "total_cholesterol": (130, 199, 200, 320),
    "ldl": (55, 99, 100, 220), "hdl": (40, 75, 22, 39), "triglycerides": (60, 149, 150, 480),
    "creatinine": (0.6, 1.2, 1.3, 4.5), "hemoglobin": (12.0, 16.5, 7.0, 11.9),
    "tsh": (0.5, 4.4, 4.6, 18.0), "vitamin_d": (30, 70, 5, 29), "vitamin_b12": (210, 850, 90, 199),
}

DISTRACTORS = [  # look like lab lines but are not in the catalogue: the model must ignore them
    ("VLDL Cholesterol", (15, 45), "mg/dL", 0), ("Non-HDL Cholesterol", (90, 220), "mg/dL", 0),
    ("Chol/HDL Ratio", (2.5, 6.5), "", 1), ("LDL/HDL Ratio", (1.5, 4.5), "", 1),
    ("Mean Blood Glucose (estimated)", (90, 260), "mg/dL", 0), ("SGPT (ALT)", (12, 80), "U/L", 0),
    ("SGOT (AST)", (12, 70), "U/L", 0), ("Uric Acid", (3.0, 8.5), "mg/dL", 1),
    ("Blood Urea", (15, 60), "mg/dL", 0), ("eGFR", (45, 120), "mL/min/1.73m2", 0),
    ("T3, Total", (0.7, 1.9), "ng/mL", 2), ("T4, Total", (5.0, 12.5), "ug/dL", 1),
    ("Platelet Count", (1.5, 4.5), "lakhs/cumm", 2), ("Total WBC Count", (4000, 11000), "cells/cumm", 0),
    ("Serum Calcium", (8.5, 10.5), "mg/dL", 1), ("Sodium", (134, 146), "mmol/L", 0),
]

LABS = ["Sri Venkateswara Diagnostics", "Anugraha Clinical Lab", "Kaveri Pathology Centre", "Lotus Diagnostics",
        "Green Valley Labs", "Ganga Path Lab", "Nila Diagnostics", "Deccan Clinical Laboratory",
        "Arogya Health Lab", "Vaigai Scan & Labs", "Sahyadri Path Care", "Narmada Diagnostic Centre"]
FIRST = ["Lakshmi", "Ravi", "Priya", "Suresh", "Anita", "Mohammed", "Kavitha", "Arjun", "Fatima", "Rajesh",
         "Meena", "Karthik", "Deepa", "Imran", "Sunita", "Ganesh", "Divya", "Joseph", "Pooja", "Venkat"]
LAST = ["Iyer", "Sharma", "Reddy", "Khan", "Nair", "Patel", "Das", "Kumar", "Pillai", "Singh", "Rao", "Menon"]
DOCTORS = ["Dr. S. Raman MD (Path)", "Dr. A. Mehta MD", "Dr. K. Varghese DCP", "Dr. N. Bose MD (Biochem)"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
LONG_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]
SECTIONS = {"fasting_glucose": "DIABETES PROFILE", "postprandial_glucose": "DIABETES PROFILE",
            "hba1c": "DIABETES PROFILE", "total_cholesterol": "LIPID PROFILE", "ldl": "LIPID PROFILE",
            "hdl": "LIPID PROFILE", "triglycerides": "LIPID PROFILE", "creatinine": "KIDNEY FUNCTION",
            "hemoglobin": "HAEMATOLOGY", "tsh": "THYROID PROFILE", "vitamin_d": "VITAMINS",
            "vitamin_b12": "VITAMINS"}

TRAIN_LAYOUTS = ["dotted", "table", "columns", "colon"]
HELDOUT_LAYOUTS = ["csv", "value_first"]


def _fmt(v: float, d: int) -> str:
    return f"{v:.{d}f}"


def _date_str(rng: random.Random, d: date) -> str:
    style = rng.randrange(6)
    if style == 0:
        return d.strftime("%d/%m/%Y")
    if style == 1:
        return d.strftime("%d-%m-%Y")
    if style == 2:
        return f"{d.day:02d}-{MONTHS[d.month - 1]}-{d.year}"
    if style == 3:
        return d.isoformat()
    if style == 4:
        return f"{d.day} {MONTHS[d.month - 1]} {d.year}"
    return f"{LONG_MONTHS[d.month - 1]} {d.day}, {d.year}"


def _typo(rng: random.Random, s: str) -> str:
    """OCR-style noise on labels only (never on numbers, so ground truth stays exact)."""
    swaps = [("l", "1"), ("O", "0"), ("o", "0"), ("e", "c"), ("i", "l"), ("S", "5")]
    chars = list(s)
    idx = [i for i, c in enumerate(chars) if c.isalpha()]
    if not idx:
        return s
    i = rng.choice(idx)
    for a, b in swaps:
        if chars[i] == a:
            chars[i] = b
            break
    return "".join(chars)


def _unit_for(rng: random.Random, test: str) -> str:
    spec = TESTS[test]
    alts = [u for u in spec["units"] if u != spec["unit"]]
    if alts and rng.random() < 0.3:
        return rng.choice(alts)
    return spec["unit"]


def _raw_value(test: str, canonical: float, unit: str) -> float:
    if unit == TESTS[test]["unit"]:
        return canonical
    if unit == "mmol/L":
        key = {"fasting_glucose": "glucose", "postprandial_glucose": "glucose", "triglycerides": "tg"}.get(test, "lipid")
        return TO_RAW[f"mmol/L:{key}"](canonical)
    return TO_RAW[unit](canonical)


def make_report(rng: random.Random, heldout: bool = False) -> tuple[str, dict]:
    """Return (report_text, ground_truth). ground_truth uses raw printed values and units."""
    layout = rng.choice(HELDOUT_LAYOUTS if heldout else TRAIN_LAYOUTS)
    lab = rng.choice(LABS)
    d = date(2019, 1, 1) + timedelta(days=rng.randrange(0, 7 * 365))
    tests = rng.sample(list(TESTS), rng.randint(3, 8))
    if rng.random() < 0.6:  # group by section, as most labs do
        tests.sort(key=lambda t: SECTIONS[t])

    rows, truth_tests = [], []
    for t in tests:
        nl, nh, al, ah = SAMPLING[t]
        canon = rng.uniform(nl, nh) if rng.random() < 0.55 else rng.uniform(al, ah)
        unit = _unit_for(rng, t)
        dec = TESTS[t]["decimals"] if unit == TESTS[t]["unit"] else RAW_DECIMALS[unit]
        raw = round(_raw_value(t, canon, unit), dec)
        if raw <= 0:
            raw = round(10 ** -dec, dec) if dec else 1
        seen, held = ALIASES[t]
        name = rng.choice(held if (heldout and rng.random() < 0.7) else seen)
        if rng.random() < 0.15:
            name = _typo(rng, name)
        unit_text = rng.choice(UNIT_SPELLINGS[unit])
        printed_unit = unit
        if unit == TESTS[t]["unit"] and rng.random() < 0.1:
            unit_text, printed_unit = "", None  # unit missing: canonical by convention
        lo, hi = TESTS[t]["range"]
        if unit != TESTS[t]["unit"]:
            lo, hi = _raw_value(t, lo, unit), _raw_value(t, hi, unit)
        ref = f"{_fmt(max(lo, 0), dec)} - {_fmt(hi, dec)}" if rng.random() < 0.8 else ""
        mark = ""
        if not (lo <= raw <= hi) and rng.random() < 0.4:  # labs often mark out-of-range values
            mark = " *" if rng.random() < 0.3 else (" H" if raw > hi else " L")
        rows.append((name, _fmt(raw, dec) + mark, unit_text, ref))
        value = int(round(raw)) if dec == 0 else float(_fmt(raw, dec))
        truth_tests.append({"test": t, "value": value, "unit": printed_unit})

    # distractor lines, inserted at random positions
    for name, (a, b), unit, dec in rng.sample(DISTRACTORS, rng.randint(0, 4)):
        pos = rng.randint(0, len(rows))
        rows.insert(pos, (name, _fmt(rng.uniform(a, b), dec), unit, ""))

    patient = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    sex = rng.choice(["M", "F", "Male", "Female"])
    header = [lab.upper() if rng.random() < 0.5 else lab,
              rng.choice(["NABL Accredited Laboratory", "Department of Biochemistry", "Clinical Pathology Report", ""]),
              f"Patient: {patient}    Age/Sex: {rng.randint(22, 82)} Y / {sex}",
              f"Ref. By: {rng.choice(DOCTORS)}",
              f"{rng.choice(['Date', 'Reported On', 'Report Date', 'Sample Date'])}: {_date_str(rng, d)}",
              "-" * rng.randint(30, 60)]
    body = _render(rng, layout, rows)
    footer = [rng.choice(["*** End of Report ***", "Results relate only to the sample tested.",
                          "Please correlate clinically.", ""])]
    text = "\n".join([h for h in header if h] + body + [f for f in footer if f])
    truth = {"date": d.isoformat(), "lab": lab, "tests": truth_tests}
    return text, truth


def _render(rng: random.Random, layout: str, rows: list[tuple[str, str, str, str]]) -> list[str]:
    out = []
    if layout == "dotted":
        for n, v, u, r in rows:
            out.append(f"{n} {'.' * max(2, 30 - len(n))} {v} {u}" + (f"   ({r})" if r else ""))
    elif layout == "table":
        out.append("| Test | Result | Unit | Reference Range |")
        out.append("|------|--------|------|-----------------|")
        for n, v, u, r in rows:
            out.append(f"| {n} | {v} | {u} | {r} |")
    elif layout == "columns":
        out.append(f"{'TEST NAME':<40}{'RESULT':<12}{'UNITS':<12}BIO. REF. INTERVAL")
        for n, v, u, r in rows:
            out.append(f"{n:<40}{v:<12}{u:<12}{r}")
    elif layout == "colon":
        for n, v, u, r in rows:
            out.append(f"{n} : {v} {u}" + (f" (Ref: {r})" if r else ""))
    elif layout == "csv":  # held-out
        out.append("Investigation,Observed Value,Unit,Biological Reference Interval")
        for n, v, u, r in rows:
            out.append(f"{n},{v},{u},{r}")
    elif layout == "value_first":  # held-out
        for n, v, u, r in rows:
            out.append(f"{v} {u}  <-  {n}" + (f"  [normal {r}]" if r else ""))
    return out


def make_dataset(n: int, seed: int, heldout: bool = False) -> list[dict]:
    rng = random.Random(seed)
    data = []
    for i in range(n):
        text, truth = make_report(rng, heldout=heldout)
        data.append({"id": f"{'ood' if heldout else 'r'}{seed}-{i}", "report": text, "truth": truth})
    return data


def write_jsonl(rows: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_history(seed: int = 7, years: int = 4) -> list[tuple[str, dict]]:
    """One fictional person's yearly reports from different labs, with sugar and LDL slowly rising.
    Used by the demo to show the lifetime timeline and the chat agent."""
    rng = random.Random(seed)
    out = []
    fg, a1c, ldl, hdl, vitd = 94.0, 5.4, 118.0, 46.0, 18.0
    for y in range(years):
        d = date(2022 + y, rng.randint(1, 12), rng.randint(1, 28))
        lab = LABS[(seed + y) % len(LABS)]
        layout = TRAIN_LAYOUTS[y % len(TRAIN_LAYOUTS)]
        vals = {"fasting_glucose": (round(fg), "mg/dL"), "hba1c": (round(a1c, 1), "%"),
                "ldl": (round(ldl), "mg/dL"), "hdl": (round(hdl), "mg/dL"), "vitamin_d": (round(vitd, 1), "ng/mL")}
        if y == 1:  # one lab reports glucose in mmol/L
            vals["fasting_glucose"] = (round(fg / 18.016, 1), "mmol/L")
        rows, truth = [], []
        for t, (v, u) in vals.items():
            name = ALIASES[t][0][(y + 1) % len(ALIASES[t][0])]
            rows.append((name, str(v), rng.choice(UNIT_SPELLINGS[u]), ""))
            truth.append({"test": t, "value": v, "unit": u})
        rows.insert(2, ("VLDL Cholesterol", str(rng.randint(18, 40)), "mg/dL", ""))
        header = [lab, f"Patient: Lakshmi Iyer    Age/Sex: {52 + y} Y / F", f"Report Date: {_date_str(rng, d)}", "-" * 40]
        out.append(("\n".join(header + _render(rng, layout, rows)), {"date": d.isoformat(), "lab": lab, "tests": truth}))
        fg += rng.uniform(6, 11)
        a1c += rng.uniform(0.2, 0.35)
        ldl += rng.uniform(5, 12)
        vitd += rng.uniform(-2, 4)
    return out
