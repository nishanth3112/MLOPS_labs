# MLOps Lab 6 — MLflow Experiment Tracking and Model Registry

## Overview

This lab uses MLflow to manage the full life of a classification model on one local machine:

- **Experiment tracking:** 12 candidate models, each logged as an MLflow run with parameters, metrics, tags, dataset lineage, plots and the serialized model.
- **Manual logging vs autologging:** 6 runs log everything explicitly; 6 runs use `mlflow.sklearn.autolog()`. All 12 log the same standard validation metrics and model artifact.
- **Artifact management:** every model is a logged MLflow model with a signature, an input example and pinned dependencies, stored through the tracking server's artifact proxy.
- **Model selection:** a predefined, validation-only rule picks the champion; the held-out test set is used once, afterwards.
- **Model Registry and aliases:** the selected model is registered as `Lab6BreastCancerClassifier`, version 1, with the alias `champion`.
- **Local REST serving:** `mlflow models serve` serves `models:/Lab6BreastCancerClassifier@champion`, called by a small Python client.
- **Reproducibility and testing:** deterministic splits with SHA-256 fingerprints, 53 executable notebook checks and 32 pytest tests.

The [Wisconsin Breast Cancer dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) is used as an **academic classification benchmark**. The model is not a clinically validated diagnostic system and must not be used for medical decisions.

## Instructor Reference and Modifications

Reference: [raminmohammadi/MLOps — Experiment_Tracking_Labs/Mlflow_Labs/Lab1](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Experiment_Tracking_Labs/Mlflow_Labs/Lab1).

The original lab has three examples:
- **Diabetes:** `RandomForestRegressor` trained with `mlflow.autolog()` (`starter.ipynb`, `serving.ipynb`).
- **Wine Quality:** `ElasticNet` regression with manual `log_param` / `log_metric` calls, model signatures and `registered_model_name` when a database-backed store is used (`linear_regression.py` / `.ipynb`).
- **Iris:** XGBoost, showing how `pip_requirements` / `extra_pip_requirements` control a logged model's dependencies (`serving.py`).

It tracks to the local `mlruns/` file store and serves a model from its run path with `mlflow models serve`.

| Area | Instructor's Lab 1 | This lab |
|---|---|---|
| Data | Diabetes and Wine Quality regression; Iris packaging example | Wisconsin Breast Cancer binary classification (malignant = positive class) |
| Models | RandomForestRegressor, ElasticNet, XGBoost | 4 families (Logistic Regression, Random Forest, Gradient Boosting, SVM) as scikit-learn pipelines |
| Experiment design | Single runs and parameter variations | 12 predefined candidate configurations in one batch, isolated by a batch tag |
| Data handling | Train/test split | Stratified 70/15/15 train/validation/test split, seed 42, SHA-256 dataset and split fingerprints |
| Logging | Autologging and manual logging in separate examples | Both on the same task: 6 manual + 6 autolog runs with identical standard metrics, for direct comparison |
| Metrics | RMSE, MAE, R² | Accuracy, precision, recall, F1, ROC-AUC, average precision, log loss, specificity, timing |
| Tracking backend | Local `mlruns/` file store | Tracking server with SQLite metadata (`mlflow.db`) and a proxied local artifact store (`mlartifacts/`) |
| Model selection | None | Validation-only rule (ROC-AUC → F1 → candidate ID), saved before the test set is touched |
| Test evaluation | Metrics on the test split for each run | One held-out evaluation of the selected model, logged as a separate run |
| Registry | `registered_model_name` at logging time | Registration of the selected logged model, with descriptions, lineage tags and the `champion` alias |
| Serving | `mlflow models serve` on a run path | `mlflow models serve` on the alias URI, plus a validating REST client (`predict.py`) |
| Evidence and testing | Notebooks, scripts, course notes and two PNG images; no test files | Real screenshots of this lab's MLflow UI, saved result files, 27 unit + 5 integration pytest tests, 53 notebook checks |

## Architecture

```mermaid
flowchart LR
    D[load_breast_cancer<br/>569 x 30] --> S[Deterministic stratified split<br/>+ SHA-256 fingerprints]
    S --> P[12 scikit-learn pipelines]
    P --> T
    subgraph T[MLflow tracking server 127.0.0.1:5002]
        DB[(SQLite<br/>mlflow.db)]
        AR[(Artifact store<br/>mlartifacts/)]
    end
    T --> SEL[Validation-based selection]
    SEL --> E[Held-out test evaluation]
    E --> R[Model Registry<br/>Lab6BreastCancerClassifier v1]
    R --> A[Alias: champion]
    A --> SV[mlflow models serve<br/>127.0.0.1:5003]
    SV --> C[predict.py REST client]
```

| Component | Where | Notes |
|---|---|---|
| Tracking server + UI | `http://127.0.0.1:5002` (`start_mlflow.sh`) | Binds to localhost only |
| Metadata store | `mlflow.db` (SQLite) | Runs, params, metrics, tags, registry |
| Artifact store | `mlartifacts/` | Served through the tracking server (`--serve-artifacts`) |
| Model serving | `http://127.0.0.1:5003` (`serve_model.sh`) | Binds to localhost only |

Port 5002 is used because 5001 is taken by an unrelated MLflow container on the development machine.

## Dataset and Preprocessing

- **Shape:** 569 samples, 30 numeric (float64) features.
- **Classes:** 357 benign, 212 malignant.
- **Missing values:** none.
- **Seed:** 42.

scikit-learn encodes 0 = malignant and 1 = benign. This lab remaps it so that **1 = malignant** (the positive class) and **0 = benign**.

| Partition | Samples | Benign | Malignant |
|---|---|---|---|
| Training | 397 | 249 | 148 |
| Validation | 86 | 54 | 32 |
| Test | 86 | 54 | 32 |

- **Fingerprints:** SHA-256 hashes of the data (`c9dc7a59…82ee`) and of the split indices (`ea2e867e…9263`) are logged as parameters on every run and saved in [`results/dataset_metadata.json`](results/dataset_metadata.json). Every later step checks them.
- **No leakage between partitions:** the three partitions share no rows, and every candidate gets the identical split.
- **Leakage-safe preprocessing:** `StandardScaler` lives inside each pipeline, so it is fitted on training data only and travels with the model.

![Class distribution](results/class_distribution.png)

## Experiment Tracking

| ID | Model | Hyperparameters | Logging |
|---|---|---|---|
| LR-01 | Logistic Regression | C=0.01 | manual |
| LR-02 | Logistic Regression | C=1.0 | autolog |
| LR-03 | Logistic Regression | C=10.0 | manual |
| RF-01 | Random Forest | n_estimators=50, max_depth=3 | autolog |
| RF-02 | Random Forest | n_estimators=100, max_depth=5 | manual |
| RF-03 | Random Forest | n_estimators=200, max_depth=None | autolog |
| GB-01 | Gradient Boosting | n_estimators=50, learning_rate=0.1 | manual |
| GB-02 | Gradient Boosting | n_estimators=100, learning_rate=0.1 | autolog |
| GB-03 | Gradient Boosting | n_estimators=200, learning_rate=0.05 | manual |
| SVM-01 | SVC (RBF, probability=True) | C=0.1 | autolog |
| SVM-02 | SVC (RBF, probability=True) | C=1.0 | manual |
| SVM-03 | SVC (RBF, probability=True) | C=10.0 | autolog |

- **Pipelines:** Logistic Regression and SVM are `StandardScaler → classifier`; Random Forest and Gradient Boosting are not scaled. All use `random_state=42` (Logistic Regression also `max_iter=5000`).
- **Manual vs autolog:** modes alternate, so every family has both. Autologging is configured with `log_models=False, log_datasets=False, log_post_training_metrics=False`. It adds every estimator parameter, `training_*` metrics, training plots and `estimator.html` to the run we already started. The model, datasets and standard `val_*` metrics are logged the same way in both modes, so there are exactly 12 runs and 12 models.
- **Lineage:** each run links its training and validation datasets (`mlflow.log_input`) and stores `dataset_metadata.json`.
- **Tags:** lab, task, dataset, model family, candidate ID, logging mode, batch ID, git commit and positive class.
- **Models:** logged with a signature, an input example and pinned requirements.
- **Batch:** `batch-20261202T231353Z-557ceb`. Four earlier runs from a failed first attempt (batch `…231219Z-dca563`) are kept for history. Filtering on the batch tag keeps them out of every comparison.
- **skops fix:** that first attempt failed because MLflow 3.18 saves scikit-learn models with **skops**, which refuses tree models unless `sklearn.tree._tree.Tree` is trusted. The fix trusts exactly that one type (safe, since the models were just trained in-process) and pins `skops` in the model requirements. No security setting was disabled.

## Experiment Results and Model Selection

Validation results from [`results/experiment_comparison.csv`](results/experiment_comparison.csv), in selection order:

| Rank | ID | Configuration | Logging | Val accuracy | Val F1 | Val ROC-AUC |
|---|---|---|---|---|---|---|
| 1 | **SVM-03** | SVC C=10 | autolog | **0.9884** | **0.9841** | **1.0000** |
| 2 | SVM-02 | SVC C=1 | manual | 0.9767 | 0.9677 | 1.0000 |
| 3 | LR-01 | LogReg C=0.01 | manual | 0.9535 | 0.9333 | 1.0000 |
| 4 | LR-02 | LogReg C=1 | autolog | 0.9767 | 0.9688 | 0.9988 |
| 5 | SVM-01 | SVC C=0.1 | autolog | 0.9651 | 0.9508 | 0.9983 |
| 6 | GB-03 | GB 200 trees, lr 0.05 | manual | 0.9651 | 0.9524 | 0.9965 |
| 7 | GB-02 | GB 100 trees, lr 0.1 | autolog | 0.9651 | 0.9524 | 0.9965 |
| 8 | RF-02 | RF 100 trees, depth 5 | manual | 0.9535 | 0.9355 | 0.9954 |
| 9 | RF-03 | RF 200 trees, no depth limit | autolog | 0.9535 | 0.9355 | 0.9954 |
| 10 | GB-01 | GB 50 trees, lr 0.1 | manual | 0.9535 | 0.9355 | 0.9948 |
| 11 | LR-03 | LogReg C=10 | manual | 0.9535 | 0.9355 | 0.9948 |
| 12 | RF-01 | RF 50 trees, depth 3 | autolog | 0.9535 | 0.9355 | 0.9913 |

**Selection rule:** chosen in advance and applied to full-precision values from the tracking server:
1. highest validation ROC-AUC;
2. then highest validation F1;
3. then candidate ID ascending.

Three candidates reach ROC-AUC exactly 1.0 (SVM-03, SVM-02, LR-01). **SVM-03 wins on F1** (0.9841 vs 0.9677 vs 0.9333). With only 32 malignant validation cases, one sample moves recall by about 0.03, so small gaps are within noise.

![Model comparison](results/model_comparison.png)

**Timing caveat:** training time is not comparable between modes. The timer wraps `fit()`, and under autologging that includes autolog's own work (for example LR-01, manual, 0.022 s vs LR-02, autolog, 0.323 s).

## Champion Model and Test Evaluation

**Champion:** SVM-03, a `StandardScaler → SVC(C=10, kernel="rbf", probability=True, random_state=42)` pipeline.
- **Source run:** `3d84feb80b8e421f90936b07f37d3370`
- **Logged model:** `models:/m-4a44a766412b4d71870c3200f49e1b1f`

The selection was saved to [`results/best_model.json`](results/best_model.json) **before** test features were built. The test set (86 samples) was then used once, for this model only.

| Metric | Validation | Test |
|---|---|---|
| Accuracy | 0.9884 | 0.9884 |
| Precision | 1.0000 | 1.0000 |
| Recall | 0.9688 | 0.9688 |
| Specificity | 1.0000 | 1.0000 |
| F1 | 0.9841 | 0.9841 |
| ROC-AUC | 1.0000 | 0.9988 |
| Average precision | 1.0000 | 0.9982 |
| Log loss | 0.0627 | 0.0713 |

**Test confusion counts:** 54 true negatives, 0 false positives, 1 false negative, 31 true positives, so **85 of 86 correct**. Source: [`results/test_metrics.json`](results/test_metrics.json).

<p>
  <img src="results/confusion_matrix.png" width="360" alt="Test confusion matrix">
  <img src="results/roc_curve.png" width="360" alt="Test ROC curve">
</p>

These results come from one small, single-source public dataset and one split. They do not establish clinical reliability or performance on other patients, sites or equipment.

## MLflow Dashboard and Model Registry

| Item | Value (from [`results/model_registry.json`](results/model_registry.json)) |
|---|---|
| Registered model | `Lab6BreastCancerClassifier` |
| Version / status | 1 / READY |
| Alias | `champion` → `models:/Lab6BreastCancerClassifier@champion` |
| Source model | `models:/m-4a44a766412b4d71870c3200f49e1b1f` (logged in training run `3d84feb80b8e421f90936b07f37d3370`) |
| Final evaluation run | `5724c7d91d444a92a676813406e0008f` (`run_type=final_evaluation`, test metrics linked to the logged model) |

- **Lineage:** model version tags record the candidate, batch ID, training run, evaluation run and both fingerprints.
- **Reload check:** loading through the alias URI and through `models:/Lab6BreastCancerClassifier/1` gives the same test labels and probabilities as the original logged model.
- **Stages:** the deprecated registry stages are not used.

The run IDs and version number are evidence from the recorded execution. A new reproduction creates new run IDs and may create a new registered model version.

**Experiment dashboard:** training runs filtered to the successful batch, showing 12 matching runs with their datasets and models. SVM-03 links to the registered model.
![Experiment dashboard](screenshots/experiment_dashboard.png)

**SVM-03 run:** metrics (`val_*` and autolog `training_*`), parameters, tags, datasets, and the registered model v1.
![Run details](screenshots/run_details.png)

**Logged model artifacts:** `MLmodel`, `model.skops`, `requirements.txt`, `python_env.yaml`, `conda.yaml` and the input examples.
![Model artifacts](screenshots/model_artifacts.png)

**Registry:** version 1 with the `@champion` alias, its description, lineage tags and the 30-input schema.
![Model registry](screenshots/model_registry.png)

## Model Serving

`serve_model.sh` serves the registered champion, including its `StandardScaler`, with `mlflow models serve --env-manager local`. It reuses this lab's `.venv` and binds to 127.0.0.1:5003.

| Endpoint | Purpose |
|---|---|
| `GET /ping` | Health check |
| `POST /invocations` | Predictions; JSON `dataframe_split` with the 30 named features, as defined by the model signature |

The response is `{"predictions": [...]}` with class IDs: **0 = benign, 1 = malignant**.

```bash
./serve_model.sh                       # needs the tracking server and a registered champion
curl -X POST http://127.0.0.1:5003/invocations \
  -H "Content-Type: application/json" \
  --data-binary @results/sample_request.json
# -> {"predictions": [1]}
.venv/bin/python predict.py --demo     # one benign and one malignant validation row
```

Recorded results ([`results/serving_validation.json`](results/serving_validation.json), validation rows only):
- **Single request:** HTTP 200, `[1]`.
- **Batch of 10:** HTTP 200, `[0,0,0,0,0,1,1,1,1,1]`.
- **Agreement:** both responses are identical to predictions from the model loaded directly through the alias.
- **Invalid request** (missing `mean radius`): `predict.py` rejects it before sending. Sent raw, the server returns **HTTP 400** `INVALID_PARAMETER_VALUE`: "Model is missing inputs ['mean radius']."

`serve_model.sh` puts `.venv/bin` first on `PATH`. MLflow starts the scoring server as a bare `uvicorn` command, which can otherwise resolve to another Python install (for example Anaconda) that has no MLflow.

## Automated Testing

| Kind | What | Result |
|---|---|---|
| pytest unit tests | `tests/test_pipeline.py`: data shape and labels, fingerprints, disjoint splits, 12 configs, pipelines, probability column, metrics, confusion counts/specificity, selection order (mocked), request building, malformed input, response parsing, HTTP errors. No server or network needed. | 27 passed |
| pytest integration tests | `tests/test_serving.py`: server identity, alias resolution, model schema, single/batch API vs direct predictions, HTTP 400 on missing feature. These **fail** rather than skip if a server is down. | 5 passed |
| Notebook checks | Executable checks in Sections 15, 22 and 26 | 20 + 21 + 12 = 53 passed |

Recorded pytest run ([`results/pytest_summary.json`](results/pytest_summary.json)): **32 passed, 0 failed, 0 skipped**.

```bash
.venv/bin/python -m pytest tests/test_pipeline.py   # unit tests, no services needed
.venv/bin/python -m pytest tests/test_serving.py    # needs ./start_mlflow.sh and ./serve_model.sh running
```

## Repository Structure

```
mlflow_tracking_Lab6/
├── MLflow_Experiment_Tracking.ipynb   # executed notebook, Sections 1–26
├── train.py                           # data, splits, pipelines, metrics, MLflow runs, run comparison
├── predict.py                         # REST client (python predict.py --demo)
├── smoke_test.py                      # tracking-server smoke test, writes results/smoke_test_run.json
├── start_mlflow.sh                    # tracking server: SQLite + local artifacts, 127.0.0.1:5002
├── serve_model.sh                     # serves models:/Lab6BreastCancerClassifier@champion on 127.0.0.1:5003
├── requirements.txt                   # pinned direct dependencies
├── tests/
│   ├── test_pipeline.py               # 27 unit tests
│   └── test_serving.py                # 5 integration tests
├── results/                           # figures, metrics, selection, registry and serving evidence (JSON/CSV/PNG)
└── screenshots/                       # 4 MLflow UI screenshots
```

`.venv/`, `mlflow.db`, `mlartifacts/` and `mlruns/` are created locally and excluded by `.gitignore`.

## Reproduction

A fresh clone has no tracking database, no trained models and no registered champion. Follow this order: tracking server, then training and registration, then serving.

```bash
git clone https://github.com/nishanth3112/MLOPS_labs.git
cd MLOPS_labs/mlflow_tracking_Lab6
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name mlops-lab6 --display-name "Python (MLOps Lab 6)"

./start_mlflow.sh                # terminal 1: tracking server + UI on http://127.0.0.1:5002 (keep running)
.venv/bin/python smoke_test.py   # terminal 2, once: checks the server and records results/smoke_test_run.json
```

1. Open `MLflow_Experiment_Tracking.ipynb` with the **Python (MLOps Lab 6)** kernel and run **Sections 1–22**. This trains the 12 candidates, selects, evaluates and registers the champion.
2. Start serving in terminal 3 with `./serve_model.sh`. It needs the registered champion, so it can't run before step 1.
3. Run **Sections 23–26** (REST demo, screenshot section, tests and checks).
4. Run the tests separately if you want: `.venv/bin/python -m pytest tests/test_pipeline.py` (no services needed) and `.venv/bin/python -m pytest tests/test_serving.py` (both services running).
5. Open the dashboard at `http://127.0.0.1:5002`.

**Notes:**
- **Smoke test first:** the notebook identifies the Lab 6 server by the run in `results/smoke_test_run.json`, so it must be written by your own server.
- **Restart serving after a new champion:** if a Lab 6 serving process was already running when a new champion version was registered, stop it (Ctrl+C) and run `./serve_model.sh` again so it loads the current champion.
- **New IDs each run:** every full run creates a new batch of 12 runs, a new evaluation run and, for a new source model, a new registered version that the alias moves to. The IDs in `results/` and this README are evidence from the recorded execution, not portable artifacts.
- **Screenshots aren't regenerated:** the four images in `screenshots/` are the recorded captures; re-running the notebook doesn't replace them.

**Overrides (environment variables):**

| Variable | Used by | Default |
|---|---|---|
| `MLFLOW_PORT` | `start_mlflow.sh` | `5002` |
| `MLFLOW_TRACKING_URI` | `smoke_test.py`, notebook, `serve_model.sh`, integration tests | `http://127.0.0.1:5002` |
| `SERVING_PORT` | `serve_model.sh` | `5003` |
| `SERVING_URL` | `predict.py`, notebook, integration tests | `http://127.0.0.1:5003` |

## Key Findings

**Infrastructure** (these items are checked by tests and notebook checks):
- All 12 candidates were tracked with the same metrics, lineage and model artifacts.
- Manual logging and autologging were compared on the same task without duplicate runs or models.
- The champion was registered, aliased, reloaded through the registry and served over REST.
- Every tested REST prediction matched the directly loaded model.

**Benchmark** (a single small dataset):
- SVM-03 reached 98.84% held-out test accuracy (F1 0.9841, ROC-AUC 0.9988), missing 1 of 32 malignant cases.

**MLflow's value:** it connected each result to its data fingerprint, code commit, parameters, artifacts, registry version and served endpoint.

## Limitations

- **Small dataset:** 569 samples, 86-sample test set.
- **Narrow search:** a single split and seed, and a deliberately small 12-configuration hyperparameter search.
- **No clinical validation:** no external or clinical validation; not a diagnostic tool.
- **Local only:** no authentication, TLS or production deployment configuration.
- **Timing:** training time includes logging overhead, so manual and autolog timings aren't comparable.
- **Deprecation:** `SVC(probability=True)` raises a FutureWarning in scikit-learn 1.9 (removal planned for 1.11).

## References

- Instructor lab: [MLOps / Experiment_Tracking_Labs / Mlflow_Labs / Lab1](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Experiment_Tracking_Labs/Mlflow_Labs/Lab1)
- [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)
- [MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)
- [MLflow model serving](https://mlflow.org/docs/latest/ml/deployment/deploy-model-locally/)
- [scikit-learn `load_breast_cancer`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)
