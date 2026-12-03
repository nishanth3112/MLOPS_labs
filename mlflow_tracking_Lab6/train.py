"""Shared Lab 6 code: data, splits, candidate pipelines, MLflow runs and run comparison.

Imported by MLflow_Experiment_Tracking.ipynb. Positive class everywhere: 1 = malignant.
Academic benchmark only, not a clinical diagnostic system.
"""
import hashlib
import importlib.metadata as md
import json
import subprocess
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Model output is int class labels that never contain NaN, so MLflow's integer-schema hint doesn't apply.
warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")

SEED = 42
VALIDATION_SIZE, TEST_SIZE = 0.15, 0.15
LABELS = {0: "benign", 1: "malignant"}
# Written by smoke_test.py; this run exists only in this lab's tracking database, so finding it
# identifies the Lab 6 server (a health check alone cannot tell two MLflow servers apart).
SMOKE_TEST_RUN_ID = json.loads((Path(__file__).parent / "results" / "smoke_test_run.json").read_text())["run_id"]

# family -> (estimator class, fixed params shared by the family, needs StandardScaler)
FAMILIES = {
    "logistic_regression": (LogisticRegression, {"max_iter": 5000, "random_state": SEED}, True),
    "random_forest": (RandomForestClassifier, {"random_state": SEED}, False),
    "gradient_boosting": (GradientBoostingClassifier, {"random_state": SEED}, False),
    "svm": (SVC, {"random_state": SEED}, True),
}
CANDIDATES = {
    "LR-01": ("logistic_regression", {"C": 0.01}),
    "LR-02": ("logistic_regression", {"C": 1.0}),
    "LR-03": ("logistic_regression", {"C": 10.0}),
    "RF-01": ("random_forest", {"n_estimators": 50, "max_depth": 3}),
    "RF-02": ("random_forest", {"n_estimators": 100, "max_depth": 5}),
    "RF-03": ("random_forest", {"n_estimators": 200, "max_depth": None}),
    "GB-01": ("gradient_boosting", {"n_estimators": 50, "learning_rate": 0.1}),
    "GB-02": ("gradient_boosting", {"n_estimators": 100, "learning_rate": 0.1}),
    "GB-03": ("gradient_boosting", {"n_estimators": 200, "learning_rate": 0.05}),
    "SVM-01": ("svm", {"C": 0.1, "kernel": "rbf", "probability": True}),
    "SVM-02": ("svm", {"C": 1.0, "kernel": "rbf", "probability": True}),
    "SVM-03": ("svm", {"C": 10.0, "kernel": "rbf", "probability": True}),
}
# Alternate modes so every family has both manually logged and autologged runs (6 + 6).
LOGGING_MODES = {cid: ("manual" if i % 2 == 0 else "autolog") for i, cid in enumerate(CANDIDATES)}

# Explicit pins skip MLflow's slow per-model dependency inference (skops = MLflow 3.18's default sklearn format).
PIP_REQUIREMENTS = [f"{p}=={md.version(p)}" for p in
                    ["mlflow", "scikit-learn", "numpy", "pandas", "scipy", "skops"]]
# skops refuses tree node storage unless trusted; safe here because we serialize models we just trained.
SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


# ---------- data ----------
def load_data():
    """Features X and remapped target y (0 = benign, 1 = malignant)."""
    ds = load_breast_cancer(as_frame=True)
    assert list(ds.target_names) == ["malignant", "benign"]  # sklearn: 0 = malignant, 1 = benign
    return ds.data, (1 - ds.target).rename("target")


def split_indices(y, seed=SEED):
    """Stratified ~70/15/15 split of row positions; sorted so fingerprints are order-independent."""
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=seed)
    train, val = train_test_split(rest, test_size=VALIDATION_SIZE / (1 - TEST_SIZE),
                                  stratify=y.iloc[rest], random_state=seed)
    return {"train": np.sort(train), "validation": np.sort(val), "test": np.sort(test)}


def fingerprints(X, y, splits):
    data = hashlib.sha256(json.dumps(list(X.columns)).encode()
                          + np.ascontiguousarray(X.to_numpy(np.float64)).tobytes()
                          + y.to_numpy(np.int64).tobytes()).hexdigest()
    split = hashlib.sha256(json.dumps({k: v.tolist() for k, v in splits.items()}, sort_keys=True)
                           .encode()).hexdigest()
    return {"dataset_sha256": data, "split_sha256": split}


def build_metadata(X, y, splits):
    return {
        "dataset": "wisconsin_breast_cancer (sklearn.datasets.load_breast_cancer)",
        "n_samples": int(len(y)), "n_features": int(X.shape[1]), "feature_names": list(X.columns),
        "label_mapping": {str(k): v for k, v in LABELS.items()}, "positive_class": "1 = malignant",
        "original_sklearn_mapping": {"0": "malignant", "1": "benign"},
        "split_seed": SEED, "split_fractions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "split_counts": {k: int(len(v)) for k, v in splits.items()},
        "class_counts": {k: {LABELS[c]: int(n) for c, n in y.iloc[v].value_counts().sort_index().items()}
                         for k, v in {"all": np.arange(len(y)), **splits}.items()},
        "fingerprints": fingerprints(X, y, splits),
    }


# ---------- models ----------
def build_pipeline(candidate_id):
    family, hp = CANDIDATES[candidate_id]
    cls, fixed, scale = FAMILIES[family]
    return Pipeline(([("scaler", StandardScaler())] if scale else []) + [("model", cls(**hp, **fixed))])


def validation_metrics(y_true, y_pred, p_malignant):
    return {
        "val_accuracy": accuracy_score(y_true, y_pred),
        "val_precision": precision_score(y_true, y_pred, zero_division=0),
        "val_recall": recall_score(y_true, y_pred),
        "val_f1": f1_score(y_true, y_pred),
        "val_roc_auc": roc_auc_score(y_true, p_malignant),
        # Step-wise AP = sum_n (R_n - R_{n-1}) * P_n, not the trapezoidal PR-curve area.
        "val_average_precision": average_precision_score(y_true, p_malignant),
        "val_log_loss": log_loss(y_true, p_malignant, labels=[0, 1]),
    }


def confusion_counts(y_true, y_pred, prefix=""):
    """Confusion-matrix counts and specificity = TN / (TN + FP) for positive class 1 (malignant)."""
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    out = {"true_positives": tp, "true_negatives": tn, "false_positives": fp, "false_negatives": fn,
           "correct": tp + tn, "incorrect": fp + fn, "specificity": tn / (tn + fp) if tn + fp else float("nan")}
    return {prefix + k: v for k, v in out.items()}


def git_sha():
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=Path(__file__).parent)
    return out.stdout.strip() or "unavailable"


# ---------- MLflow ----------
def run_candidate(candidate_id, X_train, y_train, X_val, y_val, metadata, batch_id):
    """Fit on train only, score on validation only, log everything to one MLflow run."""
    family, hp = CANDIDATES[candidate_id]
    mode = LOGGING_MODES[candidate_id]
    pipe = build_pipeline(candidate_id)
    # Autolog adds estimator params/tags + training metrics to OUR run; the model, datasets and
    # validation metrics are logged manually in both modes so no duplicate runs/models appear.
    mlflow.sklearn.autolog(disable=(mode != "autolog"), log_models=False, log_datasets=False,
                           log_post_training_metrics=False, silent=True)
    with mlflow.start_run(run_name=f"{candidate_id}-{family}") as run:
        mlflow.set_tags({"lab": "6", "task": "classification", "dataset": "wisconsin_breast_cancer",
                         "model_family": family, "candidate_id": candidate_id, "logging_mode": mode,
                         "experiment_batch_id": batch_id, "git_commit": git_sha(),
                         "positive_class": "malignant"})
        mlflow.log_params({"candidate_id": candidate_id, "model_family": family,
                           "hyperparameters": json.dumps(hp), **hp, "random_seed": SEED,
                           "n_train": len(y_train), "n_validation": len(y_val), "n_features": X_train.shape[1],
                           "preprocessing": "StandardScaler" if FAMILIES[family][2] else "none",
                           "dataset_fingerprint": metadata["fingerprints"]["dataset_sha256"],
                           "split_fingerprint": metadata["fingerprints"]["split_sha256"]})
        for ctx, Xp, yp in [("training", X_train, y_train), ("validation", X_val, y_val)]:
            ds = mlflow.data.from_pandas(Xp.assign(target=yp), name=f"wbc-{ctx}", targets="target")
            mlflow.log_input(ds, context=ctx)
        mlflow.log_dict(metadata, "data/dataset_metadata.json")

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        assert list(pipe.classes_) == [0, 1], pipe.classes_
        t0 = time.perf_counter()
        y_pred = pipe.predict(X_val)
        p_mal = pipe.predict_proba(X_val)[:, 1]  # column 1 == class 1 == malignant (checked above)
        pred_time = time.perf_counter() - t0

        metrics = validation_metrics(y_val, y_pred, p_mal)
        metrics.update(training_time_seconds=train_time, validation_prediction_time_seconds=pred_time)
        mlflow.log_metrics(metrics)

        fig, ax = plt.subplots(figsize=(4, 3.5))
        ConfusionMatrixDisplay.from_predictions(y_val, y_pred, display_labels=list(LABELS.values()),
                                                ax=ax, colorbar=False)
        ax.set_title(f"{candidate_id} validation confusion matrix")
        mlflow.log_figure(fig, "plots/confusion_matrix.png")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        RocCurveDisplay.from_predictions(y_val, p_mal, ax=ax, name=candidate_id)
        ax.set_title(f"{candidate_id} validation ROC (positive = malignant)")
        mlflow.log_figure(fig, "plots/roc_curve.png")
        plt.close(fig)
        mlflow.log_dict(classification_report(y_val, y_pred, target_names=list(LABELS.values()),
                                              output_dict=True), "reports/classification_report.json")

        info = mlflow.sklearn.log_model(pipe, name="model", input_example=X_train.head(3),
                                        signature=infer_signature(X_train, pipe.predict(X_train)),
                                        pip_requirements=PIP_REQUIREMENTS,
                                        skops_trusted_types=SKOPS_TRUSTED_TYPES)
        mlflow.set_tag("model_uri", info.model_uri)
    mlflow.sklearn.autolog(disable=True)
    return {"candidate_id": candidate_id, "run_id": run.info.run_id, "model_uri": info.model_uri,
            "logging_mode": mode, "y_pred": y_pred, "p_malignant": p_mal, **metrics}


def fetch_batch_runs(experiment_name, batch_id):
    """Comparison table built from the tracking server, sorted by the Phase 3 selection criteria."""
    runs = mlflow.search_runs(experiment_names=[experiment_name],
                              filter_string=f"tags.experiment_batch_id = '{batch_id}'")
    metric_cols = ["val_accuracy", "val_precision", "val_recall", "val_f1", "val_roc_auc",
                   "val_average_precision", "val_log_loss", "training_time_seconds"]
    df = pd.DataFrame({
        "candidate_id": runs["tags.candidate_id"], "model_family": runs["tags.model_family"],
        "hyperparameters": runs["params.hyperparameters"], "logging_mode": runs["tags.logging_mode"],
        **{c: runs[f"metrics.{c}"] for c in metric_cols},
        "status": runs["status"], "run_id": runs["run_id"], "model_uri": runs["tags.model_uri"],
    })
    return df.sort_values(["val_roc_auc", "val_f1", "candidate_id"], ascending=[False, False, True],
                          ignore_index=True)
