#!/usr/bin/env bash
set -euxo pipefail
WORKER_NAME=$(hostname -s)
BUCKET="gs://claudetests-482301-human-eval-bar/v2"
exec > >(tee "/var/log/${WORKER_NAME}.log") 2>&1
trap 'gcloud storage cp "/var/log/${WORKER_NAME}.log" "${BUCKET}/logs/${WORKER_NAME}.log" || true; shutdown -h now || true' EXIT

apt-get update -y && apt-get install -y --no-install-recommends python3-venv python3-pip
mkdir -p /opt/heb /tmp/shards_in /tmp/shards_out /tmp/nov_in /tmp/nov_out /tmp/causal_work
python3 -m venv /opt/heb/.venv
PY=/opt/heb/.venv/bin/python
$PY -m pip install --quiet --no-cache-dir python-chess pandas pyarrow requests zstandard numpy

gcloud storage cp \
  "${BUCKET}/code/clock_utils.py" \
  "${BUCKET}/code/build_v2_dataset.py" \
  "${BUCKET}/code/fix_causal_clocks.py" \
  /opt/heb/

gcloud storage cp "${BUCKET}/full_done/shard_*.parquet" /tmp/shards_in/
gcloud storage cp "${BUCKET}/audit/prospective_nov2026_features.parquet" /tmp/nov_in/prospective_nov2026_features.parquet

PYTHONPATH=/opt/heb $PY -u /opt/heb/fix_causal_clocks.py \
  --shards-in /tmp/shards_in \
  --nov-in /tmp/nov_in/prospective_nov2026_features.parquet \
  --work-dir /tmp/causal_work \
  --shards-out /tmp/shards_out \
  --nov-out /tmp/nov_out/nov2026_causal.parquet \
  --workers 30

gcloud storage cp /tmp/shards_out/shard_*.parquet "${BUCKET}/full_causal/"
gcloud storage cp /tmp/shards_out/causal_patch_summary.json "${BUCKET}/full_causal/causal_patch_summary.json"
gcloud storage cp /tmp/nov_out/nov2026_causal.parquet "${BUCKET}/audit/nov2026_causal.parquet"
echo "FIX_CLOCKS_DONE" > /tmp/shards_out/done.txt
gcloud storage cp /tmp/shards_out/done.txt "${BUCKET}/full_causal/done.txt"
