#!/usr/bin/env bash
set -euxo pipefail
SHARDS=$(curl -sf -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/attributes/shards)
WORKER_NAME=$(hostname -s)
BUCKET="gs://claudetests-482301-human-eval-bar/v2"
exec > >(tee "/var/log/${WORKER_NAME}.log") 2>&1
trap 'gcloud storage cp "/var/log/${WORKER_NAME}.log" "${BUCKET}/logs/${WORKER_NAME}.log" || true; shutdown -h now || true' EXIT

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:$PATH"

mkdir -p /opt/heb /tmp/bin
cd /opt/heb
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python python-chess pandas pyarrow numpy

gcloud storage cp "${BUCKET}/bin/stockfish19" /tmp/bin/stockfish19
chmod +x /tmp/bin/stockfish19
gcloud storage cp "${BUCKET}/code/features_core.py" "${BUCKET}/code/cpu_worker.py" /opt/heb/

WORKERS=$(( $(nproc) - 2 ))
if [ "$WORKERS" -lt 1 ]; then WORKERS=1; fi

PYTHONPATH=/opt/heb .venv/bin/python -u /opt/heb/cpu_worker.py \
  --gcs-prefix "${BUCKET}" \
  --sf-path /tmp/bin/stockfish19 \
  --work-dir /tmp/cpu_work \
  --shards "${SHARDS//_/,}" \
  --workers "${WORKERS}" \
  --deep-nodes 250000 \
  --cand-nodes 60000
