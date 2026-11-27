#!/usr/bin/env bash
set -euxo pipefail
WORKER_NAME=$(hostname -s)
BUCKET="gs://claudetests-482301-human-eval-bar/v2"
exec > >(tee "/var/log/${WORKER_NAME}.log") 2>&1
trap 'gcloud storage cp "/var/log/${WORKER_NAME}.log" "${BUCKET}/logs/${WORKER_NAME}.log" || true; shutdown -h now || true' EXIT

export DEBIAN_FRONTEND=noninteractive
apt-get update -y && apt-get install -y --no-install-recommends python3-venv git
mkdir -p /opt/heb /tmp/shards /tmp/nov /tmp/bin /tmp/out
python3 -m venv --system-site-packages /opt/heb/.venv
PY=/opt/heb/.venv/bin/python
$PY -m pip install --quiet --no-cache-dir --ignore-installed pandas pyarrow python-chess safetensors
$PY -m pip install --quiet --no-cache-dir --no-deps "git+https://github.com/ChessDS/chessds-dsc.git@v0.1.0"

gcloud storage cp "${BUCKET}/code/mp_stage1_dsc.py" /opt/heb/
gcloud storage cp "${BUCKET}/full_causal/shard_*.parquet" /tmp/shards/
gcloud storage cp "${BUCKET}/audit/nov2026_causal.parquet" /tmp/nov/nov2026_causal.parquet
gcloud storage cp "${BUCKET}/bin/dsc-150m-v1.safetensors" "${BUCKET}/bin/dsc-150m-v1.json" /tmp/bin/

$PY -u /opt/heb/mp_stage1_dsc.py \
  --shards-dir /tmp/shards \
  --nov-parquet /tmp/nov/nov2026_causal.parquet \
  --bin-dir /tmp/bin \
  --out-dir /tmp/out \
  --train-n 80000 \
  --n-out-shards 4

gcloud storage cp /tmp/out/mp_shard_*.parquet "${BUCKET}/move_policy/in/"
echo "MP_STAGE1_DONE" > /tmp/out/stage1_done.txt
gcloud storage cp /tmp/out/stage1_done.txt "${BUCKET}/move_policy/in/stage1_done.txt"
