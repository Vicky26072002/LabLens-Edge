"""LabLens Chat: a small conversational agent over a person's lifetime lab record.

How it stays grounded:
  1. The model never sees free text it could misread; it sees tool results built by code from the
     verified record.
  2. It must first choose a tool (function calling, as JSON). Code runs the tool.
  3. A small knowledge base about each test is retrieved by keyword (simple RAG) and passed in.
  4. The answer is checked: any number in it that is not in the tool results is flagged.
It works with the same local model used for extraction, so nothing leaves the device.
"""

from __future__ import annotations

import json


from .schema import TESTS, flag, normalise
from .timeline import build, summary
from .verify import numbers_in

KNOWLEDGE = {
    "fasting_glucose": "Fasting glucose is blood sugar after 8+ hours without food. 100-125 mg/dL is often called "
                       "prediabetes and 126 or more on two tests suggests diabetes; a doctor confirms this.",
    "postprandial_glucose": "Post-prandial glucose is blood sugar 2 hours after a meal. Under 140 mg/dL is usual.",
    "hba1c": "HbA1c shows the average blood sugar over the last 2-3 months. 5.7-6.4% is often called "
             "prediabetes and 6.5% or more suggests diabetes.",
    "total_cholesterol": "Total cholesterol is all cholesterol in the blood. Under 200 mg/dL is desirable.",
    "ldl": "LDL is the 'bad' cholesterol that builds up in arteries and raises heart risk. Lower is better.",
    "hdl": "HDL is the 'good' cholesterol that removes cholesterol from arteries. Higher is better; under 40 is low.",
    "triglycerides": "Triglycerides are blood fats that rise with sugar, refined carbs and alcohol. Under 150 is usual.",
    "creatinine": "Creatinine is a waste product cleared by the kidneys. A rising value can mean the kidneys are "
                  "clearing less well.",
    "hemoglobin": "Haemoglobin carries oxygen in red blood cells. Low values (anaemia) are common in India, "
                  "often from low iron.",
    "tsh": "TSH controls the thyroid. High TSH often means an underactive thyroid; low TSH an overactive one.",
    "vitamin_d": "Vitamin D supports bones and immunity. Under 20 ng/mL is deficient and is very common in India.",
    "vitamin_b12": "Vitamin B12 is needed for nerves and blood. Low levels are common in vegetarians.",
}

TOOLS = {
    "get_trend": "Values of one test over time. Args: {\"test\": <key>}",
    "list_abnormal": "Every test whose latest value is outside the normal range. Args: {}",
    "overview": "Latest value and trend of every test. Args: {}",
}

ROUTER = ("You are LabLens, a careful health-record assistant. Choose ONE tool for the user's question and reply "
          "with JSON only: {\"tool\": <name>, \"args\": {...}}.\nTools:\n"
          + "\n".join(f"- {k}: {v}" for k, v in TOOLS.items())
          + "\nTest keys: " + ", ".join(TESTS)
          + "\nRules: if the question is about ONE test (its history, whether it is rising, falling or better), use "
            "get_trend with that test's key. If it asks what is abnormal, high, low or out of range, use "
            "list_abnormal. Use overview only for a summary of everything."
            "\nExamples (these tests are only examples):"
            "\nQ: Are my kidneys getting worse? -> {\"tool\": \"get_trend\", \"args\": {\"test\": \"creatinine\"}}"
            "\nQ: Tell me how my thyroid value moved. -> {\"tool\": \"get_trend\", \"args\": {\"test\": \"tsh\"}}"
            "\nQ: Did my triglycerides come down? -> {\"tool\": \"get_trend\", \"args\": {\"test\": \"triglycerides\"}}"
            "\nQ: Do I have any results I should worry about? -> {\"tool\": \"list_abnormal\", \"args\": {}}"
            "\nQ: Give me the big picture of my blood tests. -> {\"tool\": \"overview\", \"args\": {}}")

ANSWER = ("You are LabLens, a careful health-record assistant. Answer the user's question in 2-4 short, plain "
          "sentences using ONLY the tool result and the background notes. Use the numbers exactly as given. "
          "Do not diagnose and do not suggest medicines; say when they should talk to their doctor.")


def _keyword_test(question: str) -> str | None:
    q = question.lower()
    hints = {"sugar": "fasting_glucose", "glucose": "fasting_glucose", "diabet": "hba1c", "a1c": "hba1c",
             "ldl": "ldl", "bad chol": "ldl", "hdl": "hdl", "good chol": "hdl", "cholesterol": "total_cholesterol",
             "triglycer": "triglycerides", "kidney": "creatinine", "creatinine": "creatinine",
             "haemoglobin": "hemoglobin", "hemoglobin": "hemoglobin", "anaemia": "hemoglobin", "anemia": "hemoglobin",
             "thyroid": "tsh", "tsh": "tsh", "vitamin d": "vitamin_d", "b12": "vitamin_b12"}
    for k, v in hints.items():
        if k in q:
            return v
    return None


def run_tool(records: list[dict], tool: str, args: dict) -> str:
    series = build(records)
    if tool == "get_trend":
        t = args.get("test")
        if t not in series:
            return f"No results for '{t}' in the record."
        pts = ", ".join(f"{d}: {v:g} {TESTS[t]['unit']}" for d, v in series[t])
        return f"{TESTS[t]['label']} over time: {pts}. Latest is {flag(t, series[t][-1][1])}; normal range " \
               f"{TESTS[t]['range'][0]}-{TESTS[t]['range'][1]} {TESTS[t]['unit']}."
    if tool == "list_abnormal":
        bad = [f"{TESTS[t]['label']} {p[-1][1]:g} {TESTS[t]['unit']} ({flag(t, p[-1][1])}, on {p[-1][0]})"
               for t, p in series.items() if flag(t, p[-1][1]) != "normal"]
        return "Outside normal range: " + ("; ".join(bad) if bad else "none") + "."
    return "\n".join(summary(records))


def _chat(model, tok, system: str, user: str, max_new_tokens: int = 200) -> str:
    """Chat steps run with the LoRA adapter switched off (if one is loaded). The adapter was trained only to
    read reports; with it on, the model tends to answer general tool questions in the extraction format.
    Keeping one base model with a switchable adapter gives both skills with one model in memory."""
    import contextlib
    ctx = model.disable_adapter() if hasattr(model, "disable_adapter") else contextlib.nullcontext()
    with ctx:
        return _generate(model, tok, system, user, max_new_tokens)


def _generate(model, tok, system: str, user: str, max_new_tokens: int) -> str:
    import torch
    prompt = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                     tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def ask(model, tok, records: list[dict], question: str) -> dict:
    """Answer a question about the record. Returns the tool call, tool result, answer and any flagged numbers."""
    raw = _chat(model, tok, ROUTER, question, 80)
    try:
        call = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        tool, args = call.get("tool"), call.get("args") or {}
    except (json.JSONDecodeError, AttributeError):
        tool, args = None, {}
    if not isinstance(args, dict):
        args = {}
    model_tool, model_args = tool, dict(args)  # what the model chose, before any fallback (for evaluation)
    if tool not in TOOLS:  # fall back to a safe default instead of guessing
        tool, args = ("get_trend", {"test": _keyword_test(question)}) if _keyword_test(question) else ("overview", {})
    if tool == "get_trend" and args.get("test") not in TESTS:
        args["test"] = _keyword_test(question)
    result = run_tool(records, tool, args)
    tests = [args["test"]] if args.get("test") else [t for t in TESTS if TESTS[t]["label"] in result]
    notes = " ".join(KNOWLEDGE[t] for t in tests[:3] if t in KNOWLEDGE)
    answer = _chat(model, tok, ANSWER, f"Question: {question}\n\nTool result:\n{result}\n\nBackground notes:\n{notes}")
    allowed = numbers_in(result) | numbers_in(notes) | numbers_in(question)
    unsupported = sorted(n for n in numbers_in(answer) if n not in allowed)
    return {"tool": tool, "args": args, "model_tool": model_tool, "model_args": model_args, "tool_result": result,
            "answer": answer, "unsupported_numbers": unsupported}


def clean_records(records: list[dict]) -> list[dict]:
    return [normalise(r) for r in records]


