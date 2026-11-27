#!/usr/bin/env bash
set -euxo pipefail
WORKER_NAME=$(hostname -s)
BUCKET="gs://claudetests-482301-human-eval-bar/v2"
exec > >(tee "/var/log/${WORKER_NAME}.log") 2>&1
trap 'gcloud storage cp "/var/log/${WORKER_NAME}.log" "${BUCKET}/logs/${WORKER_NAME}.log" || true; shutdown -h now || true' EXIT

apt-get update -y && apt-get install -y --no-install-recommends libgomp1 python3-venv python3-pip
mkdir -p /opt/heb /tmp/shards /tmp/nov /tmp/models /tmp/audit_out
python3 -m venv /opt/heb/.venv
PY=/opt/heb/.venv/bin/python
$PY -m pip install --quiet --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
$PY -m pip install --quiet --no-cache-dir lightgbm catboost scikit-learn scipy pandas pyarrow joblib python-chess requests

gcloud storage cp \
  "${BUCKET}/code/clock_utils.py" \
  "${BUCKET}/code/features_core.py" \
  "${BUCKET}/code/cpu_worker.py" \
  "${BUCKET}/code/gpu_worker.py" \
  "${BUCKET}/code/train_v2.py" \
  "${BUCKET}/code/audit_ablations.py" \
  "${BUCKET}/code/audit_stacking_and_arrows.py" \
  "${BUCKET}/code/prospective_nov2026.py" \
  /opt/heb/

gcloud storage cp "${BUCKET}/full_causal/shard_*.parquet" /tmp/shards/
gcloud storage cp "${BUCKET}/audit/nov2026_causal.parquet" /tmp/nov/nov2026_causal.parquet
gcloud storage cp \
  "${BUCKET}/models_causal/supergm_v2_full_bundle.joblib" \
  "${BUCKET}/models_causal/catboost_full.cbm" \
  "${BUCKET}/models_causal/catboost_board_only.cbm" \
  /tmp/models/

NJOBS=$(nproc)
PYTHONPATH=/opt/heb $PY -u /opt/heb/audit_ablations.py \
  --shards-dir /tmp/shards \
  --models-dir /tmp/models \
  --out-dir /tmp/audit_out \
  --n-jobs "$NJOBS"

gcloud storage cp /tmp/audit_out/audit_report_dev.json "${BUCKET}/audit_causal/audit_report_dev.json"
gcloud storage cp /tmp/audit_out/baseline_models.joblib "${BUCKET}/audit_causal/baseline_models.joblib"

PYTHONPATH=/opt/heb $PY -u /opt/heb/prospective_nov2026.py \
  --models-dir /tmp/models \
  --baselines-path /tmp/audit_out/baseline_models.joblib \
  --features-parquet /tmp/nov/nov2026_causal.parquet \
  --out-dir /tmp/audit_out

gcloud storage cp /tmp/audit_out/prospective_nov2026_report.json "${BUCKET}/audit_causal/prospective_nov2026_report.json"

PYTHONPATH=/opt/heb $PY -u /opt/heb/audit_stacking_and_arrows.py \
  --shards-dir /tmp/shards \
  --nov-parquet /tmp/nov/nov2026_causal.parquet \
  --models-dir /tmp/models \
  --out /tmp/audit_out/audit_extra.json \
  --n-jobs "$NJOBS"

gcloud storage cp /tmp/audit_out/audit_extra.json "${BUCKET}/audit_causal/audit_extra.json"
echo "AUDIT_CAUSAL_DONE" > /tmp/audit_out/audit_done.txt
gcloud storage cp /tmp/audit_out/audit_done.txt "${BUCKET}/audit_causal/audit_done.txt"
