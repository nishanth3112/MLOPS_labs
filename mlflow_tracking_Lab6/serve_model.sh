#!/usr/bin/env bash
# Serves the registered champion model as a local REST API (foreground, Ctrl+C to stop).
# Prerequisite: the tracking server is running (./start_mlflow.sh).
# Usage: ./serve_model.sh                 -> http://127.0.0.1:5003/invocations
# Override: SERVING_PORT=5004 ./serve_model.sh   MLFLOW_TRACKING_URI=http://127.0.0.1:<port> ./serve_model.sh
set -euo pipefail
cd "$(dirname "$0")"

export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5002}"
export MLFLOW_DISABLE_AGENT_HINT=1
# MLflow launches the scoring server as a bare `uvicorn` command; without this, PATH can resolve
# to another Python's uvicorn (e.g. Anaconda base) that has no mlflow installed.
export PATH="$PWD/.venv/bin:$PATH"
PORT="${SERVING_PORT:-5003}"
MODEL_NAME="Lab6BreastCancerClassifier"
MODEL_URI="models:/${MODEL_NAME}@champion"

[[ -x .venv/bin/mlflow ]] || { echo "ERROR: .venv/bin/mlflow not found. Create .venv and pip install -r requirements.txt"; exit 1; }
curl -sf -m 5 "$MLFLOW_TRACKING_URI/health" >/dev/null \
  || { echo "ERROR: tracking server not reachable at $MLFLOW_TRACKING_URI. Run ./start_mlflow.sh first."; exit 1; }
VERSION=$(.venv/bin/python -c "from mlflow import MlflowClient; print(MlflowClient().get_model_version_by_alias('$MODEL_NAME', 'champion').version)" 2>/dev/null) \
  || { echo "ERROR: $MODEL_URI not found on $MLFLOW_TRACKING_URI. Run the notebook through Section 20 first."; exit 1; }
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "ERROR: port $PORT is already in use:"; lsof -nP -iTCP:"$PORT" -sTCP:LISTEN
  echo "Stop that process yourself, or run: SERVING_PORT=<free port> $0"; exit 1
fi

echo "Serving $MODEL_URI (version $VERSION) from $MLFLOW_TRACKING_URI"
echo "Endpoints: http://127.0.0.1:$PORT/ping  http://127.0.0.1:$PORT/invocations   (Ctrl+C to stop)"
# --env-manager local reuses this .venv instead of building a new environment.
exec .venv/bin/mlflow models serve -m "$MODEL_URI" --host 127.0.0.1 --port "$PORT" --env-manager local
