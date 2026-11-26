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

Base model vs the same model after LoRA fine-tuning, on 200 new reports in seen formats and 200 in unseen formats. Measured on a free Google Colab T4 GPU. Full numbers: `results/summary.md`.

_Results table is added after the training run._

## Run it

Open `notebooks/LabLens_Edge_Colab.ipynb` in Google Colab, choose **Runtime > Change runtime type > T4 GPU**, then **Run all** (about 60-75 minutes). Or locally with an NVIDIA GPU:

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
