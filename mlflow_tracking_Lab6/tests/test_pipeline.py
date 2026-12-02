"""Fast unit tests: no tracking server, no serving process, no network.

Run from the Lab 6 folder:  .venv/bin/python -m pytest tests/test_pipeline.py
"""
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

import predict
import train


@pytest.fixture(scope="module")
def data():
    X, y = train.load_data()
    return X, y, train.split_indices(y)


def test_dataset_shape_and_label_mapping(data):
    X, y, _ = data
    assert X.shape == (569, 30) and set(y) == {0, 1}
    assert (y == 1).sum() == 212 and (y == 0).sum() == 357  # 1 = malignant after remapping
    assert train.LABELS == {0: "benign", 1: "malignant"}


def test_fingerprints_are_deterministic(data):
    X, y, splits = data
    X2, y2 = train.load_data()
    assert train.fingerprints(X, y, splits) == train.fingerprints(X2, y2, train.split_indices(y2))
    changed = X.copy()
    changed.iloc[0, 0] += 1e-6
    assert train.fingerprints(changed, y, splits)["dataset_sha256"] != train.fingerprints(X, y, splits)["dataset_sha256"]


def test_splits_disjoint_complete_and_stratified(data):
    _, y, splits = data
    tr, va, te = (set(splits[k]) for k in ("train", "validation", "test"))
    assert not (tr & va or tr & te or va & te) and len(tr | va | te) == 569
    assert {k: len(v) for k, v in splits.items()} == {"train": 397, "validation": 86, "test": 86}
    assert all(abs(y.iloc[v].mean() - y.mean()) < 0.02 for v in splits.values())


def test_twelve_candidate_configurations():
    assert list(train.CANDIDATES) == [f"{f}-0{i}" for f in ("LR", "RF", "GB", "SVM") for i in (1, 2, 3)]
    modes = list(train.LOGGING_MODES.values())
    assert modes.count("manual") == modes.count("autolog") == 6


@pytest.mark.parametrize("cid", list(train.CANDIDATES))
def test_pipeline_preprocessing_and_hyperparameters(cid):
    family, hp = train.CANDIDATES[cid]
    pipe = train.build_pipeline(cid)
    assert isinstance(pipe.steps[0][1], StandardScaler) == (family in {"logistic_regression", "svm"})
    params = pipe.named_steps["model"].get_params()
    assert all(params[k] == v for k, v in hp.items()) and params["random_state"] == 42


def test_positive_class_probability_column(data):
    X, y, splits = data
    pipe = train.build_pipeline("LR-02").fit(X.iloc[splits["train"]], y.iloc[splits["train"]])
    Xv = X.iloc[splits["validation"]]
    assert list(pipe.classes_) == [0, 1]
    p_malignant = pipe.predict_proba(Xv)[:, 1]
    assert ((p_malignant >= 0.5).astype(int) == pipe.predict(Xv)).all()  # column 1 is the malignant class


def test_validation_metrics_on_known_example():
    y = np.array([0, 0, 1, 1])
    m = train.validation_metrics(y, np.array([0, 1, 1, 1]), np.array([0.1, 0.6, 0.4, 0.9]))
    assert m["val_accuracy"] == 0.75 and m["val_precision"] == pytest.approx(2 / 3) and m["val_recall"] == 1.0
    assert m["val_roc_auc"] == 0.75
    # Step-wise AP = sum (R_n - R_{n-1}) P_n: 0.5 * 1 (at 0.9) + 0 (at 0.6) + 0.5 * 2/3 (at 0.4)
    assert m["val_average_precision"] == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert m["val_log_loss"] > 0


def test_confusion_counts_and_specificity():
    c = train.confusion_counts([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], prefix="test_")
    assert (c["test_true_positives"], c["test_true_negatives"], c["test_false_positives"], c["test_false_negatives"]) == (2, 1, 1, 1)
    assert c["test_correct"] == 3 and c["test_incorrect"] == 2 and c["test_specificity"] == 0.5
    assert math.isnan(train.confusion_counts([1, 1], [1, 1])["specificity"])  # TN + FP = 0 handled safely


def test_champion_selection_order(monkeypatch):
    rows = [("SVM-02", 1.0, 0.95), ("LR-01", 1.0, 0.95), ("GB-01", 0.99, 0.99), ("SVM-03", 1.0, 0.98)]
    fake = pd.DataFrame({
        "tags.candidate_id": [r[0] for r in rows], "metrics.val_roc_auc": [r[1] for r in rows],
        "metrics.val_f1": [r[2] for r in rows], "tags.model_family": "x", "params.hyperparameters": "{}",
        "tags.logging_mode": "manual", "status": "FINISHED", "run_id": "r", "tags.model_uri": "models:/m",
        **{f"metrics.{k}": 0.5 for k in ["val_accuracy", "val_precision", "val_recall", "val_average_precision",
                                         "val_log_loss", "training_time_seconds"]}})
    monkeypatch.setattr(train.mlflow, "search_runs", lambda **kwargs: fake)
    # ROC-AUC desc, then F1 desc, then candidate_id asc (LR-01 beats SVM-02 on the final tie-break)
    assert list(train.fetch_batch_runs("exp", "batch").candidate_id) == ["SVM-03", "LR-01", "SVM-02", "GB-01"]


def test_request_payload_uses_model_feature_order(data):
    X, _, _ = data
    assert predict.FEATURES == list(X.columns)
    record = dict(reversed(list(X.iloc[0].to_dict().items())))  # keys deliberately out of order
    payload = predict.build_payload([record])["dataframe_split"]
    assert payload["columns"] == list(X.columns) and payload["data"][0] == X.iloc[0].tolist()


@pytest.mark.parametrize("change", ["missing", "extra", "string", "nan", "bool"])
def test_malformed_records_are_rejected(data, change):
    record = data[0].iloc[0].to_dict()
    if change == "missing":
        record.pop("mean radius")
    elif change == "extra":
        record["patient name"] = 1.0
    else:
        record["mean radius"] = {"string": "14.1", "nan": float("nan"), "bool": True}[change]
    with pytest.raises(ValueError):
        predict.build_payload([record])
    with pytest.raises(ValueError):
        predict.build_payload([])


def test_response_parsing_and_http_errors(monkeypatch, data):
    assert predict.parse_response({"predictions": [0, 1, 1]}) == [0, 1, 1]
    with pytest.raises(ValueError):
        predict.parse_response({"predictions": [2]})

    class FakeResponse:
        ok, status_code, text = False, 400, '{"error_code": "INVALID_PARAMETER_VALUE"}'

    monkeypatch.setattr(predict, "post", lambda *a, **k: FakeResponse())
    with pytest.raises(RuntimeError, match="HTTP 400"):
        predict.predict([data[0].iloc[0].to_dict()])
