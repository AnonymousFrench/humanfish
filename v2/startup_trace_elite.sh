#!/usr/bin/env bash
set -euxo pipefail
WORKER_NAME=$(hostname -s)
BUCKET="gs://claudetests-482301-human-eval-bar/v2"
exec > >(tee "/var/log/${WORKER_NAME}.log") 2>&1
trap 'gcloud storage cp "/var/log/${WORKER_NAME}.log" "${BUCKET}/logs/${WORKER_NAME}.log" || true; shutdown -h now || true' EXIT

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y python3-venv libprotobuf-dev git

mkdir -p /opt/heb /tmp/bin /tmp/models /tmp/out
python3 -m venv --system-site-packages /opt/heb/.venv
PY=/opt/heb/.venv/bin/python
$PY -m pip install --quiet --no-cache-dir --ignore-installed lightgbm catboost scikit-learn scipy pandas pyarrow joblib python-chess safetensors
$PY -m pip install --quiet --no-cache-dir --no-deps "git+https://github.com/ChessDS/chessds-dsc.git@v0.1.0"

gcloud storage cp \
  "${BUCKET}/code/clock_utils.py" \
  "${BUCKET}/code/features_core.py" \
  "${BUCKET}/code/cpu_worker.py" \
  "${BUCKET}/code/train_v2.py" \
  "${BUCKET}/code/trace_candidates.py" \
  "${BUCKET}/code/candidate_elite_games.json" \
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

PYTHONPATH=/opt/heb $PY -u /opt/heb/trace_candidates.py \
  --models-dir /tmp/models \
  --bin-dir /tmp/bin \
  --games-json /opt/heb/candidate_elite_games.json \
  --out /tmp/out/candidate_elite_traces_v2.json

gcloud storage cp /tmp/out/candidate_elite_traces_v2.json "${BUCKET}/models/candidate_elite_traces_v2.json"
echo "ELITE_TRACES_DONE" > /tmp/out/elite_done.txt
gcloud storage cp /tmp/out/elite_done.txt "${BUCKET}/models/elite_done.txt"
