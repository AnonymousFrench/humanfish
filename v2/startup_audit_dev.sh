#!/usr/bin/env bash
set -euxo pipefail
WORKER_NAME=$(hostname -s)
BUCKET="gs://claudetests-482301-human-eval-bar/v2"
exec > >(tee "/var/log/${WORKER_NAME}.log") 2>&1
trap 'gcloud storage cp "/var/log/${WORKER_NAME}.log" "${BUCKET}/logs/${WORKER_NAME}.log" || true; shutdown -h now || true' EXIT

apt-get update -y && apt-get install -y --no-install-recommends libgomp1
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:$PATH"

mkdir -p /opt/heb /tmp/shards /tmp/models /tmp/out
cd /opt/heb
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python lightgbm catboost scikit-learn scipy pandas pyarrow joblib

gcloud storage cp \
  "${BUCKET}/code/train_v2.py" \
  "${BUCKET}/code/audit_ablations.py" \
  /opt/heb/
gcloud storage cp "${BUCKET}/full_done/shard_*.parquet" /tmp/shards/
gcloud storage cp \
  "${BUCKET}/models/supergm_v2_full_bundle.joblib" \
  "${BUCKET}/models/catboost_full.cbm" \
  "${BUCKET}/models/catboost_board_only.cbm" \
  /tmp/models/

PYTHONPATH=/opt/heb .venv/bin/python -u /opt/heb/audit_ablations.py \
  --shards-dir /tmp/shards \
  --models-dir /tmp/models \
  --out-dir /tmp/out \
  --n-jobs 30

gcloud storage cp /tmp/out/audit_report_dev.json "${BUCKET}/audit/audit_report_dev.json"
gcloud storage cp /tmp/out/baseline_models.joblib "${BUCKET}/audit/baseline_models.joblib"
echo "AUDIT_DEV_DONE" > /tmp/out/dev_done.txt
gcloud storage cp /tmp/out/dev_done.txt "${BUCKET}/audit/dev_done.txt"
