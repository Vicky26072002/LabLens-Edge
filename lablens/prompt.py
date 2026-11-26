"""The one prompt used for both the base model and the fine-tuned model (so the comparison is fair)."""

import json
import re

from .schema import ALL_UNITS, TESTS

SYSTEM = "You extract lab test results from Indian medical lab reports. You reply with JSON only."

_TEST_LIST = "\n".join(f"- {k}: {v['label']} (units: {', '.join(v['units'])})" for k, v in TESTS.items())

INSTRUCTIONS = f"""Read the lab report and return one JSON object:
{{"date": "YYYY-MM-DD", "lab": "<lab name>", "tests": [{{"test": "<key>", "value": <number>, "unit": "<unit or null>"}}]}}

Rules:
1. Only report these tests, using exactly these keys:
{_TEST_LIST}
2. Ignore every other line (for example VLDL, Non-HDL, ratios, liver, kidney or blood-count tests not listed).
3. "value" is the number exactly as printed. Do not convert units and do not round.
4. "unit" must be one of: {", ".join(ALL_UNITS)}. Write it in that exact spelling (mg/dl -> mg/dL, mg% -> mg/dL,
   gm/dl -> g/dL, µmol/L -> umol/L, µIU/mL -> uIU/mL). If the report prints no unit, use null.
5. Keep the tests in the order they appear. Do not add tests that are not in the report.

Report:
"""


def messages(report: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": INSTRUCTIONS + report}]


def target(truth: dict) -> str:
    return json.dumps(truth, ensure_ascii=False)


def parse(text: str) -> dict | None:
    """Pull the first JSON object out of model output. Returns None if there is none."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None
