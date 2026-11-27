#!/usr/bin/env bash
set -euxo pipefail
SHARDS=$(curl -sf -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/attributes/shards)
WORKER_NAME=$(hostname -s)
BUCKET="gs://claudetests-482301-human-eval-bar/v2"
exec > >(tee "/var/log/${WORKER_NAME}.log") 2>&1
trap 'gcloud storage cp "/var/log/${WORKER_NAME}.log" "${BUCKET}/logs/${WORKER_NAME}.log" || true; shutdown -h now || true' EXIT

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y python3-venv libprotobuf-dev git

mkdir -p /tmp/bin /opt/heb
python3 -m venv --system-site-packages /opt/heb/.venv
PY=/opt/heb/.venv/bin/python
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.get_device_name(0))"

$PY -m pip install --quiet --no-cache-dir --ignore-installed python-chess pandas pyarrow safetensors
$PY -m pip install --quiet --no-cache-dir --no-deps "git+https://github.com/ChessDS/chessds-dsc.git@v0.1.0"

gcloud storage cp \
  "${BUCKET}/bin/lc0-cuda" \
  "${BUCKET}/bin/lc0_net.pb.gz" \
  "${BUCKET}/bin/dsc-150m-v1.safetensors" \
  "${BUCKET}/bin/dsc-150m-v1.json" \
  /tmp/bin/
chmod +x /tmp/bin/lc0-cuda
gcloud storage cp "${BUCKET}/code/gpu_worker.py" /opt/heb/gpu_worker.py

$PY -u /opt/heb/gpu_worker.py \
  --gcs-prefix "${BUCKET}" \
  --bin-dir /tmp/bin \
  --work-dir /tmp/gpu_work \
  --shards "${SHARDS//_/,}" \
  --dsc-batch 128 \
  --lc0-nodes 200 \
  --lc0-engines 4
