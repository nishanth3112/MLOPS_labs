"""Integration tests: need the Lab 6 tracking server (./start_mlflow.sh) and model serving (./serve_model.sh).

Run from the Lab 6 folder:  .venv/bin/python -m pytest tests/test_serving.py
These tests FAIL (not skip) with a clear message if a server is down, so they can never pass silently.
"""
import json
import os
from pathlib import Path

import mlflow
import pytest
import requests
from mlflow import MlflowClient

import predict
import train

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5002")
SERVING_URL = os.environ.get("SERVING_URL", "http://127.0.0.1:5003")
REGISTRY = json.loads((Path(__file__).parents[1] / "results" / "model_registry.json").read_text())


def _require(url, hint):
    try:
        requests.get(url, timeout=5).raise_for_status()
    except requests.RequestException as e:
        pytest.fail(f"{url} not reachable ({e.__class__.__name__}); start it with {hint}")


@pytest.fixture(scope="module")
def client():
    _require(f"{TRACKING_URI}/health", "./start_mlflow.sh")
    mlflow.set_tracking_uri(TRACKING_URI)
    return MlflowClient()


@pytest.fixture(scope="module")
def champion(client):
    return mlflow.sklearn.load_model(REGISTRY["alias_model_uri"])


@pytest.fixture(scope="module")
def val_rows():
    X, y = train.load_data()
    return X.iloc[train.split_indices(y)["validation"]]  # never the held-out test set


@pytest.fixture(scope="module")
def serving():
    _require(f"{SERVING_URL}/ping", "./serve_model.sh")


def test_tracking_server_is_lab6(client):
    smoke = client.get_run(train.SMOKE_TEST_RUN_ID)
    assert client.get_experiment(smoke.info.experiment_id).name == "lab6-smoke-test"


def test_champion_alias_resolves_to_registered_version(client):
    mv = client.get_model_version_by_alias(REGISTRY["registered_model_name"], "champion")
    assert mv.version == REGISTRY["version"] and mv.source == REGISTRY["source_model_uri"]
    assert mv.run_id == REGISTRY["source_training_run_id"]


def test_champion_loads_with_expected_schema(champion):
    assert list(champion.feature_names_in_) == predict.FEATURES and list(champion.classes_) == [0, 1]
    schema = mlflow.models.get_model_info(REGISTRY["alias_model_uri"]).signature.inputs.input_names()
    assert schema == predict.FEATURES


def test_serving_single_and_batch_match_direct_model(serving, champion, val_rows):
    single = val_rows.iloc[:1]
    assert predict.predict(single.to_dict("records"), SERVING_URL) == champion.predict(single).tolist()
    batch = val_rows.iloc[:20]
    api = predict.predict(batch.to_dict("records"), SERVING_URL)
    assert len(api) == 20 and api == champion.predict(batch).tolist()


def test_serving_rejects_missing_feature(serving, val_rows):
    payload = predict.build_payload(val_rows.iloc[:1].to_dict("records"))
    payload["dataframe_split"]["columns"] = payload["dataframe_split"]["columns"][1:]
    payload["dataframe_split"]["data"] = [row[1:] for row in payload["dataframe_split"]["data"]]
    resp = predict.post(payload, SERVING_URL)
    assert resp.status_code == 400 and "mean radius" in resp.text
