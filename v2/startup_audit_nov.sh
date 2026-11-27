#!/usr/bin/env bash
set -euxo pipefail
WORKER_NAME=$(hostname -s)
BUCKET="gs://claudetests-482301-human-eval-bar/v2"
exec > >(tee "/var/log/${WORKER_NAME}.log") 2>&1
trap 'gcloud storage cp "/var/log/${WORKER_NAME}.log" "${BUCKET}/logs/${WORKER_NAME}.log" || true; shutdown -h now || true' EXIT

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y python3-venv libprotobuf-dev git

mkdir -p /opt/heb /tmp/bin /tmp/models /tmp/nov_out
python3 -m venv --system-site-packages /opt/heb/.venv
PY=/opt/heb/.venv/bin/python
$PY -m pip install --quiet --no-cache-dir --ignore-installed lightgbm catboost scikit-learn scipy pandas pyarrow joblib python-chess safetensors requests
$PY -m pip install --quiet --no-cache-dir --no-deps "git+https://github.com/ChessDS/chessds-dsc.git@v0.1.0"

gcloud storage cp \
  "${BUCKET}/code/clock_utils.py" \
  "${BUCKET}/code/features_core.py" \
  "${BUCKET}/code/gpu_worker.py" \
  "${BUCKET}/code/cpu_worker.py" \
  "${BUCKET}/code/train_v2.py" \
  "${BUCKET}/code/audit_ablations.py" \
  "${BUCKET}/code/prospective_nov2026.py" \
  /opt/heb/

gcloud storage cp \
  "${BUCKET}/bin/lc0-cuda" \
  "${BUCKET}/bin/lc0_net.pb.gz" \
  "${BUCKET}/bin/stockfish19" \
  "${BUCKET}/bin/dsc-150m-v1.safetensors" \
  "${BUCKET}/bin/dsc-150m-v1.json" \
  /tmp/bin/
chmod +x /tmp/bin/lc0-cuda /tmp/bin/stockfish19

gcloud storage cp \
  "${BUCKET}/models/supergm_v2_full_bundle.joblib" \
  "${BUCKET}/models/catboost_full.cbm" \
  "${BUCKET}/models/catboost_board_only.cbm" \
  /tmp/models/

PYTHONPATH=/opt/heb $PY -u /opt/heb/prospective_nov2026.py \
  --bin-dir /tmp/bin \
  --models-dir /tmp/models \
  --gcs-prefix "${BUCKET}" \
  --out-dir /tmp/nov_out \
  --max-games 450

gcloud storage cp /tmp/nov_out/prospective_nov2026_report.json "${BUCKET}/audit/prospective_nov2026_report.json"
gcloud storage cp /tmp/nov_out/prospective_nov2026_features.parquet "${BUCKET}/audit/prospective_nov2026_features.parquet"
echo "AUDIT_NOV_DONE" > /tmp/nov_out/nov_done.txt
gcloud storage cp /tmp/nov_out/nov_done.txt "${BUCKET}/audit/nov_done.txt"
