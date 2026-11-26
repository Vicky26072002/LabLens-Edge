"""Create the synthetic datasets.

  train.jsonl     training reports (seen layouts and test names)
  test_id.jsonl   new reports in the same styles (in-distribution test)
  test_ood.jsonl  reports in two layouts and with test names never seen in training (out-of-distribution test)
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lablens.generator import make_dataset, write_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data")
ap.add_argument("--train", type=int, default=2000)
ap.add_argument("--test", type=int, default=200)
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
write_jsonl(make_dataset(a.train, seed=1), f"{a.out}/train.jsonl")
write_jsonl(make_dataset(a.test, seed=2), f"{a.out}/test_id.jsonl")
write_jsonl(make_dataset(a.test, seed=3, heldout=True), f"{a.out}/test_ood.jsonl")
print(f"wrote {a.train} train, {a.test} in-distribution test, {a.test} out-of-distribution test to {a.out}/")
