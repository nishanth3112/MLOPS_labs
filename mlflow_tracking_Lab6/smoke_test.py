"""Phase 1 infrastructure smoke test for the Lab 6 MLflow tracking server.

The param/metric logged here are SYNTHETIC infrastructure-validation values,
not ML performance results. Start the server first: ./start_mlflow.sh
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5002")
EXPERIMENT_NAME = "lab6-smoke-test"
PARAM = ("synthetic_param", "infra-check")
METRIC = ("synthetic_metric", 0.123)
TAG = ("purpose", "infrastructure-validation-not-ml-results")
ARTIFACT = {"check": "artifact round-trip", "synthetic": True}


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        sys.exit(1)


mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(run_name="phase1-infra-smoke-test") as run:
    mlflow.log_param(*PARAM)
    mlflow.log_metric(*METRIC)
    mlflow.set_tag(*TAG)
    mlflow.log_dict(ARTIFACT, "smoke/artifact.json")
run_id = run.info.run_id

client = MlflowClient()
r = client.get_run(run_id)
check(r.data.params.get(PARAM[0]) == PARAM[1], f"param {PARAM[0]}={PARAM[1]}")
check(r.data.metrics.get(METRIC[0]) == METRIC[1], f"metric {METRIC[0]}={METRIC[1]} (synthetic)")
check(r.data.tags.get(TAG[0]) == TAG[1], f"tag {TAG[0]}={TAG[1]}")
check(r.info.status == "FINISHED", "run status FINISHED")

with tempfile.TemporaryDirectory() as d:
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="smoke/artifact.json", dst_path=d)
    with open(path) as f:
        check(json.load(f) == ARTIFACT, "artifact smoke/artifact.json downloaded and matches")

# Registry check: a successful search proves the backend serves the Model Registry API.
models = client.search_registered_models()
check(isinstance(models, list), f"model registry reachable ({len(models)} registered models)")

# The notebook and tests identify this lab's server by this run (train.SMOKE_TEST_RUN_ID).
(Path(__file__).parent / "results" / "smoke_test_run.json").write_text(json.dumps(
    {"experiment_name": EXPERIMENT_NAME, "run_name": r.info.run_name, "run_id": run_id}, indent=2) + "\n")

print(f"\nALL CHECKS PASSED  tracking_uri={TRACKING_URI}  experiment={EXPERIMENT_NAME}  run_id={run_id}")
