"""REST client for the Lab 6 champion model served by ./serve_model.sh.

Academic benchmark on a public dataset: outputs are class IDs, NOT a medical diagnosis.
Usage: python predict.py --demo        (override the endpoint with SERVING_URL=http://127.0.0.1:<port>)
"""
import math
import numbers
import os
import sys

import requests

SERVING_URL = os.environ.get("SERVING_URL", "http://127.0.0.1:5003")
LABELS = {0: "benign", 1: "malignant"}
_STATS = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity",
          "concave points", "symmetry", "fractal dimension"]
# Same 30 names and order as the trained model's signature (checked in tests).
FEATURES = [f"mean {s}" for s in _STATS] + [f"{s} error" for s in _STATS] + [f"worst {s}" for s in _STATS]


def build_payload(records):
    """List of {feature: value} dicts -> MLflow 'dataframe_split' JSON body, columns in model order."""
    if not records:
        raise ValueError("no records to predict")
    rows = []
    for i, rec in enumerate(records):
        missing = [f for f in FEATURES if f not in rec]
        unexpected = [k for k in rec if k not in FEATURES]
        if missing or unexpected:
            raise ValueError(f"record {i}: missing {missing}, unexpected {unexpected}")
        bad = [f for f in FEATURES if isinstance(rec[f], bool) or not isinstance(rec[f], numbers.Real)
               or not math.isfinite(rec[f])]
        if bad:
            raise ValueError(f"record {i}: non-numeric or non-finite values for {bad}")
        rows.append([float(rec[f]) for f in FEATURES])
    return {"dataframe_split": {"columns": FEATURES, "data": rows}}


def parse_response(body):
    """MLflow scoring response {'predictions': [...]} -> list of class IDs (0/1)."""
    ids = [int(p) for p in body["predictions"]]
    if any(i not in LABELS for i in ids):
        raise ValueError(f"unexpected class IDs in response: {ids}")
    return ids


def post(payload, url=SERVING_URL, timeout=10):
    """Raw POST to /invocations; returns the requests.Response (no status check)."""
    return requests.post(f"{url}/invocations", json=payload, timeout=timeout)


def predict(records, url=SERVING_URL, timeout=10):
    resp = post(build_payload(records), url, timeout)
    if not resp.ok:
        raise RuntimeError(f"serving request failed: HTTP {resp.status_code}: {resp.text[:300]}")
    return parse_response(resp.json())


def _demo():
    import train  # demo rows come from the validation partition, never the held-out test set
    X, y = train.load_data()
    val = train.split_indices(y)["validation"]
    rows = [val[(y.iloc[val] == c).to_numpy()][0] for c in (0, 1)]
    for pos, pred in zip(rows, predict(X.iloc[rows].to_dict("records"))):
        print(f"validation row {pos}: predicted class {pred} ({LABELS[pred]}), recorded label {y.iloc[pos]} "
              f"({LABELS[int(y.iloc[pos])]})")
    print("Academic benchmark only: not a medical diagnosis.")


if __name__ == "__main__":
    if sys.argv[1:] != ["--demo"]:
        sys.exit(__doc__)
    _demo()
