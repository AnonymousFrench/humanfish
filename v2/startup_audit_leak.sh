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
  "${BUCKET}/code/audit_stacking_and_arrows.py" \
  /opt/heb/
gcloud storage cp "${BUCKET}/full_done/shard_*.parquet" /tmp/shards/
gcloud storage cp "${BUCKET}/audit/prospective_nov2026_features.parquet" /tmp/nov2026.parquet
gcloud storage cp \
  "${BUCKET}/models/supergm_v2_full_bundle.joblib" \
  "${BUCKET}/models/catboost_full.cbm" \
  "${BUCKET}/models/catboost_board_only.cbm" \
  /tmp/models/

PYTHONPATH=/opt/heb .venv/bin/python -u /opt/heb/audit_stacking_and_arrows.py \
  --shards-dir /tmp/shards \
  --nov-parquet /tmp/nov2026.parquet \
  --models-dir /tmp/models \
  --out /tmp/out/audit_extra.json

gcloud storage cp /tmp/out/audit_extra.json "${BUCKET}/audit/audit_extra.json"
echo "AUDIT_EXTRA_DONE" > /tmp/out/extra_done.txt
gcloud storage cp /tmp/out/extra_done.txt "${BUCKET}/audit/extra_done.txt"
