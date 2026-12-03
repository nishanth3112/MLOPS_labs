# MLOps Labs

Lab submissions for **IE 7374 / DADS 7305 – MLOps** at Northeastern University.

Each lab is based on a lab from the [course repository](https://github.com/raminmohammadi/MLOps) and modified with my own changes, as the assignment requires.

## Labs

| # | Lab | What it covers | Folder |
|---|---|---|---|
| 1 | GitHub Lab 1 | Unit testing with pytest and unittest, run automatically by GitHub Actions. Tests a machine learning metrics and data-drift module instead of the original calculator. | [`github_lab1/`](github_lab1/) |
| 2 | Cloud Run Lab (Beginner) | An ML model monitoring REST API built with Flask. `POST /evaluate` checks supplied accuracy and drift (PSI) values against thresholds and returns `pass` or `review`. Includes input validation, 40 pytest tests, a Docker image, and a verified deployment on Google Cloud Run. Replaces the original Hello World app. | [`github_Lab2/`](github_Lab2/) ([README](github_Lab2/README.md)) |
| 3 | DVC Lab | Data versioning with DVC and a Google Cloud Storage remote. Tracks two versions of the scikit-learn Wine dataset (V1: 178 × 14; V2: 178 × 15 with an engineered `alcohol_band` feature) that can be restored from Git history, with 8 pytest data tests. Replaces the original credit card dataset. | [`dvc_Lab3/`](dvc_Lab3/) ([README](dvc_Lab3/README.md)) |
| 4 | Terraform GCP Lab (Beginner) | Infrastructure as code with Terraform on Google Cloud. Creates, modifies (through variables only) and destroys a Compute Engine VM and a hardened Cloud Storage bucket with shared labels, validated variables and outputs. Uses Application Default Credentials instead of a service account key, keeps state out of Git, and has 5 offline `terraform test` runs. | [`terraform_GCP_Lab4/`](terraform_GCP_Lab4/) ([README](terraform_GCP_Lab4/README.md)) |
| 5 | Knowledge Distillation Lab | Teacher-student knowledge distillation on Fashion-MNIST in one executed Jupyter notebook. A 897,802-parameter teacher CNN is distilled into a 6,186-parameter student (145× fewer parameters) with a custom Keras 3 `Distiller`, followed by a ten-configuration temperature/alpha study with validation-based selection, a one-time held-out test evaluation with a paired bootstrap CI, and model-size and CPU latency/throughput benchmarks. Replaces the original Cats vs Dogs dataset. | [`knowledge_distillation_Lab5/`](knowledge_distillation_Lab5/) ([README](knowledge_distillation_Lab5/README.md)) |
| 6 | MLflow Experiment Tracking Lab | Experiment tracking and model lifecycle with MLflow on Wisconsin Breast Cancer classification. Twelve candidate models (Logistic Regression, Random Forest, Gradient Boosting, SVM) are tracked on a local MLflow server with a SQLite backend, six with manual logging and six with autologging. The champion is chosen by validation metrics, evaluated once on a held-out test set, registered in the MLflow Model Registry with a `champion` alias, and served as a local REST API. Includes a prediction client, 32 pytest tests and MLflow UI screenshots. Replaces the original diabetes and wine-quality regression examples. | [`mlflow_tracking_Lab6/`](mlflow_tracking_Lab6/) ([README](mlflow_tracking_Lab6/README.md)) |

## Tools used

- **Python** 3.12+
- **uv** for environments and dependencies
- **GitHub Actions** for automated testing (Lab 1)
- **Flask** and **Gunicorn** for the REST API (Lab 2)
- **Docker** and **Google Cloud Run** for containerized deployment (Lab 2)
- **DVC** with **Google Cloud Storage** for data versioning (Lab 3)
- **pandas** and **scikit-learn** for dataset generation (Lab 3)
- **Terraform** with the Google provider, **Compute Engine** and **Cloud Storage** for infrastructure as code (Lab 4)
- **TensorFlow 2.19** / **Keras 3**, **scikit-learn**, **Matplotlib** and **seaborn** in **Jupyter** for knowledge distillation (Lab 5)
- **MLflow 3** (tracking server, Model Registry, model serving) with **SQLite**, **scikit-learn**, **requests** and **pytest** for experiment tracking (Lab 6)

## Running a lab

```bash
git clone https://github.com/nishanth3112/MLOPS_labs.git
cd MLOPS_labs/<lab-folder>
uv sync
uv run pytest
```

Labs 1 and 3 use `uv`; Lab 2 uses `pip` and a `requirements.txt` (see [`github_Lab2/README.md`](github_Lab2/README.md)). Lab 3 needs `uv run dvc pull` before the tests, to download the dataset from GCS (see [`dvc_Lab3/README.md`](dvc_Lab3/README.md)). Lab 4 uses Terraform instead of Python: run `terraform init` and `terraform test` in its folder (see [`terraform_GCP_Lab4/README.md`](terraform_GCP_Lab4/README.md)). Lab 5 is a Jupyter notebook that uses `pip` and a `requirements.txt`: create a Python 3.12 virtual environment, install the requirements and run the notebook (see [`knowledge_distillation_Lab5/README.md`](knowledge_distillation_Lab5/README.md)). Lab 6 uses `pip` and a `requirements.txt`: start the local MLflow server with `./start_mlflow.sh`, run the smoke test and the notebook, then start model serving with `./serve_model.sh` (see [`mlflow_tracking_Lab6/README.md`](mlflow_tracking_Lab6/README.md)).

Each lab folder has its own README with full details:

- [Lab 1: `github_lab1/README.md`](github_lab1/README.md)
- [Lab 2: `github_Lab2/README.md`](github_Lab2/README.md)
- [Lab 3: `dvc_Lab3/README.md`](dvc_Lab3/README.md)
- [Lab 4: `terraform_GCP_Lab4/README.md`](terraform_GCP_Lab4/README.md)
- [Lab 5: `knowledge_distillation_Lab5/README.md`](knowledge_distillation_Lab5/README.md)
- [Lab 6: `mlflow_tracking_Lab6/README.md`](mlflow_tracking_Lab6/README.md)
