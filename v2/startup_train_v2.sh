#!/usr/bin/env bash
set -euxo pipefail
WORKER_NAME=$(hostname -s)
BUCKET="gs://claudetests-482301-human-eval-bar/v2"
exec > >(tee "/var/log/${WORKER_NAME}.log") 2>&1
trap 'gcloud storage cp "/var/log/${WORKER_NAME}.log" "${BUCKET}/logs/${WORKER_NAME}.log" || true; shutdown -h now || true' EXIT

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y python3-venv libprotobuf-dev git

mkdir -p /opt/heb /tmp/shards /tmp/out /tmp/bin
python3 -m venv --system-site-packages /opt/heb/.venv
PY=/opt/heb/.venv/bin/python
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.get_device_name(0))"

$PY -m pip install --quiet --no-cache-dir --ignore-installed lightgbm catboost scikit-learn scipy pandas pyarrow joblib python-chess safetensors zstandard
$PY -m pip install --quiet --no-cache-dir --no-deps "git+https://github.com/ChessDS/chessds-dsc.git@v0.1.0"

gcloud storage cp \
  "${BUCKET}/code/train_v2.py" \
  "${BUCKET}/code/trace_v2_games.py" \
  "${BUCKET}/code/clock_utils.py" \
  "${BUCKET}/code/features_core.py" \
  "${BUCKET}/code/cpu_worker.py" \
  /opt/heb/
gcloud storage cp "${BUCKET}/full_done/shard_*.parquet" /tmp/shards/

PYTHONPATH=/opt/heb $PY -u /opt/heb/train_v2.py \
  --shards-dir /tmp/shards \
  --out-dir /tmp/out \
  --n-jobs 16

gcloud storage cp -r /tmp/out/* "${BUCKET}/models/"

# Generate Super-GM v2 game traces on GPU with full Lc0 + DSC-150M + SF19 250k + Ensemble!
gcloud storage cp \
  "${BUCKET}/bin/lc0-cuda" \
  "${BUCKET}/bin/lc0_net.pb.gz" \
  "${BUCKET}/bin/stockfish19" \
  "${BUCKET}/bin/dsc-150m-v1.safetensors" \
  "${BUCKET}/bin/dsc-150m-v1.json" \
  /tmp/bin/
chmod +x /tmp/bin/lc0-cuda /tmp/bin/stockfish19
gcloud storage cp "${BUCKET}/code/broadcast_2026-10.pgn.zst" /tmp/broadcast_2026-10.pgn.zst

PYTHONPATH=/opt/heb $PY -u /opt/heb/trace_v2_games.py \
  --models-dir /tmp/out \
  --bin-dir /tmp/bin \
  --pgn-zst /tmp/broadcast_2026-10.pgn.zst \
  --out /tmp/out/sample_supergm_traces_v2.json \
  --n-games 4

gcloud storage cp /tmp/out/sample_supergm_traces_v2.json "${BUCKET}/models/sample_supergm_traces_v2.json"
echo "TRAIN_V2_ALL_DONE" > /tmp/out/done.txt
gcloud storage cp /tmp/out/done.txt "${BUCKET}/models/done.txt"
