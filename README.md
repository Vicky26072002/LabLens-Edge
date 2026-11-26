# LabLens-Edge

**A small, private language model that reads messy Indian lab reports offline, checks its own numbers, and answers questions about a person's lifetime health record.**

Indian families collect years of blood reports from different labs. Every lab names tests differently ("FBS", "Glucose Fasting", "Blood Sugar (F)") and some use different units (mg/dL or mmol/L). Nobody combines them, so slow changes such as sugar or LDL creeping up over four years go unnoticed. Sending the reports to a large cloud chatbot means private health data leaves the device, and a large model can still misread a unit or invent a number.

LabLens-Edge is a 1.5B-parameter open model, fine-tuned for this one job, that runs on a laptop or a free GPU with no internet:

1. **Extract**: messy report text in, structured JSON out (test, value, unit, date, lab).
2. **Normalise in code, not in the model**: unit conversion and high/low flags are plain Python, so the arithmetic is always exact.
3. **Safety check**: every value the model returns must appear in the report, have a valid unit and lie in a humanly possible range. Anything else is removed and reported.
4. **Lifetime timeline**: reports from different labs and years become one trend per test.
5. **Chat agent**: questions such as "Is my sugar getting worse?" are answered with function calling (the model picks a tool, code runs it), a small knowledge base about each test (retrieval), and a final check that every number in the answer came from the tool result.

## Training data without patient data

Real lab reports are private, so the model is trained only on **synthetic reports** (`lablens/generator.py`). The generator writes realistic reports from 12 fictional labs in many layouts (dotted lines, tables, columns, "Test : value"), with 12 common tests, several names per test, alternative units, missing units, OCR-style typos, "H"/"L" markers and distracting lines that look similar but must be ignored (VLDL, Non-HDL, ratios, liver and blood-count tests). Because the code wrote each report, the correct answer is known exactly.

To check generalisation, two layouts (CSV and value-first) and two names per test are **never used in training** and appear only in a separate out-of-distribution test set.

## Results

Three versions of the same 1.5B model: as downloaded, with one worked example added to the prompt, and after LoRA fine-tuning. Each is tested on 200 new reports in seen formats and 200 in unseen formats (layouts and test names never used in training). Measured on a free Google Colab T4 GPU, run on 26-27 November 2026.

| Metric | Base (seen formats) | Base + example (seen) | Fine-tuned (seen) | Base (unseen formats) | Base + example (unseen) | Fine-tuned (unseen) |
|---|---|---|---|---|---|---|
| Valid JSON output (%) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.5 |
| Date correct (%) | 93.5 | 100.0 | 100.0 | 94.0 | 99.0 | 99.5 |
| Precision (%) | 68.3 | 89.7 | 100.0 | 47.1 | 76.3 | 93.5 |
| Recall (%) | 53.2 | 42.2 | 99.8 | 35.6 | 36.1 | 91.8 |
| F1 (%) | 59.8 | 57.4 | 99.9 | 40.5 | 49.0 | 92.6 |
| Whole report exactly right (%) | 3.0 | 4.5 | 99.0 | 1.5 | 1.0 | 73.0 |
| Wrong values (count) | 265 | 52 | 0 | 442 | 124 | 71 |
| Numbers not in the report (%) | 10.8 | 0.3 | 0.0 | 5.6 | 0.5 | 0.1 |
| Precision after safety check (%) | 87.4 | 93.5 | 100.0 | 64.0 | 84.4 | 96.8 |
| Wrong values after safety check (count) | 82 | 31 | 0 | 220 | 73 | 34 |
| Seconds per report (T4, batched) | 1.76 | 2.39 | 1.01 | 1.77 | 2.30 | 1.00 |

What this shows:

- **Fine-tuning is what makes it work.** F1 goes from 59.8% to 99.9% on seen formats and from 40.5% to 92.6% on layouts and test names the model never saw in training. Whole reports read exactly right go from 3% to 99% (seen) and from 1.5% to 73% (unseen).
- **Prompt engineering alone is not enough.** Adding a worked example to the prompt stops the base model inventing numbers (10.8% down to 0.3%), but it then skips many tests, so recall and F1 do not improve.
- **The safety check helps most where the model is weakest.** On unseen formats it raises the base model's precision from 47.1% to 64.0% and the fine-tuned model's from 93.5% to 96.8%, by removing values that are not in the report or are impossible.
- **The small model is fast.** The fine-tuned model reads a report in about 1 second on a free T4 GPU (batched), faster than the base model because it writes only the JSON.

### Chat agent

45 questions (5 fictional patients x 9 questions), scoring the tool the model itself chose, before any fallback.

| Version | Right tool (%) | Right test for trend questions (%) | Answers with no invented numbers (%) |
|---|---|---|---|
| First prompt (base model) | 44.4 | 20.0 | 100 |
| Prompt with rules and examples (base model) | 88.9 | 80.0 | 100 |
| Same prompt, LoRA adapter on | 55.6 | 100.0 | 100 |
| Final: adapter on for reading, off for chat | 88.9 | 80.0 | 100 |

With the extraction adapter on, the model stopped writing valid tool calls for "what is abnormal" and "summary" questions: training on one JSON format leaked into another task. The final design keeps one base model in memory and switches the LoRA adapter on only while reading reports.

### Without a GPU

On the free Colab CPU (2 cores, 32-bit weights, no quantisation) the fine-tuned model read 5 of 5 test reports correctly, passing the safety check, at about 118 seconds per report (1.4 tokens/s). That is fine for a one-time background job when a report is added, not for live chat. 4-bit quantisation is the next step and has not been measured yet.

### Demo

`python scripts/demo.py` reads four yearly reports of one fictional patient from four labs (one prints glucose in mmol/L). All four pass the safety check and the timeline shows fasting glucose 94 -> 104 -> 113 -> 122 mg/dL and HbA1c 5.4 -> 5.6 -> 6.0 -> 6.2 %, matching the true values exactly. In the chat part, the number check flagged the "2" in "type 2 diabetes": a false alarm, but the check is meant to be strict.

## Run it

Open `notebooks/LabLens_Edge_Colab.ipynb` in Google Colab, choose **Runtime > Change runtime type > T4 GPU**, then **Run all** (about 90 minutes; training is 44 minutes). Or locally with an NVIDIA GPU:

```bash
pip install -r requirements.txt
python scripts/make_data.py --train 2000 --test 200
python scripts/benchmark.py --name base --test data/test_id.jsonl
python scripts/train_lora.py
python scripts/benchmark.py --name finetuned --adapter outputs/lablens-lora --test data/test_id.jsonl
python scripts/results_table.py
python scripts/demo.py
```

## Layout

```
lablens/schema.py      tests, units, conversions, reference ranges
lablens/generator.py   synthetic report generator with exact labels
lablens/prompt.py      the single prompt used for base and fine-tuned model
lablens/verify.py      rule-based safety check on model output
lablens/metrics.py     precision, recall, exact match, invented numbers
lablens/timeline.py    lifetime trend per test
lablens/chat.py        chat agent: function calling, retrieval, grounded answers
scripts/               data, training, benchmark, results table, demo
notebooks/             one-click Colab notebook
```

## Limits

- Trained and tested on synthetic reports. Real scanned reports need an OCR step first and a test on real (consented, anonymised) data.
- 12 tests only. Adding a test means adding it to `schema.py` and the generator, then retraining.
- Reference ranges are typical adult values, used only for high/low flags. This is not a diagnostic tool.
- A large cloud model would likely be more accurate on very messy reports. The point here is a small model that is private, free to run and measured.
