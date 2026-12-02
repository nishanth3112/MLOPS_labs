#!/usr/bin/env bash
# Starts the Lab 6 MLflow tracking server (SQLite metadata + local artifacts) in the foreground.
# Usage: ./start_mlflow.sh          then open http://127.0.0.1:5002   (Ctrl+C to stop)
# 5002, not 5001: another local project's MLflow container owns 5001. Override: MLFLOW_PORT=<port> ./start_mlflow.sh
set -euo pipefail
cd "$(dirname "$0")"

PORT="${MLFLOW_PORT:-5002}"
MLFLOW=".venv/bin/mlflow"

[[ -x "$MLFLOW" ]] || { echo "ERROR: $MLFLOW not found. Create .venv and pip install -r requirements.txt"; exit 1; }
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "ERROR: port $PORT is already in use:"; lsof -nP -iTCP:"$PORT" -sTCP:LISTEN
  echo "Stop that process yourself, or run: MLFLOW_PORT=<free port> $0"; exit 1
fi

echo "MLflow UI / tracking URI: http://127.0.0.1:$PORT"
echo "Backend: sqlite:///mlflow.db   Artifacts: ./mlartifacts   (Ctrl+C to stop)"
exec "$MLFLOW" server \
  --backend-store-uri sqlite:///mlflow.db \
  --artifacts-destination ./mlartifacts \
  --serve-artifacts \
  --host 127.0.0.1 \
  --port "$PORT"
