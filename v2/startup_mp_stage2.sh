#!/usr/bin/env bash
set -euxo pipefail
WORKER_NAME=$(hostname -s)
BUCKET="gs://claudetests-482301-human-eval-bar/v2"
SHARD_IDX=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/attributes/shard_idx)
exec > >(tee "/var/log/${WORKER_NAME}.log") 2>&1
trap 'gcloud storage cp "/var/log/${WORKER_NAME}.log" "${BUCKET}/logs/${WORKER_NAME}.log" || true; shutdown -h now || true' EXIT

apt-get update -y && apt-get install -y --no-install-recommends python3-venv python3-pip
mkdir -p /opt/heb /tmp/in /tmp/out /tmp/bin
python3 -m venv /opt/heb/.venv
PY=/opt/heb/.venv/bin/python
$PY -m pip install --quiet --no-cache-dir pandas pyarrow python-chess numpy

gcloud storage cp "${BUCKET}/code/mp_stage2_sf.py" /opt/heb/
gcloud storage cp "${BUCKET}/bin/stockfish19" /tmp/bin/stockfish19
chmod +x /tmp/bin/stockfish19
gcloud storage cp "${BUCKET}/move_policy/in/mp_shard_${SHARD_IDX}.parquet" "/tmp/in/mp_shard_${SHARD_IDX}.parquet"

NJOBS=$(( $(nproc) - 2 ))
$PY -u /opt/heb/mp_stage2_sf.py \
  --in-parquet "/tmp/in/mp_shard_${SHARD_IDX}.parquet" \
  --out-parquet "/tmp/out/mp_done_${SHARD_IDX}.parquet" \
  --sf-path /tmp/bin/stockfish19 \
  --workers "$NJOBS" \
  --cand-nodes 35000

gcloud storage cp "/tmp/out/mp_done_${SHARD_IDX}.parquet" "${BUCKET}/move_policy/done/mp_done_${SHARD_IDX}.parquet"
echo "DONE_${SHARD_IDX}" > "/tmp/out/done_${SHARD_IDX}.txt"
gcloud storage cp "/tmp/out/done_${SHARD_IDX}.txt" "${BUCKET}/move_policy/done/done_${SHARD_IDX}.txt"
