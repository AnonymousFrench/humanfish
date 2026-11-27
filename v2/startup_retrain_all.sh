#!/usr/bin/env bash
set -euxo pipefail
WORKER_NAME=$(hostname -s)
BUCKET="gs://claudetests-482301-human-eval-bar/v2"
exec > >(tee "/var/log/${WORKER_NAME}.log") 2>&1
trap 'gcloud storage cp "/var/log/${WORKER_NAME}.log" "${BUCKET}/logs/${WORKER_NAME}.log" || true; shutdown -h now || true' EXIT

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y --no-install-recommends python3-venv libprotobuf-dev libgomp1 git

mkdir -p /opt/heb /tmp/shards /tmp/nov /tmp/models_out /tmp/audit_out /tmp/bin
python3 -m venv --system-site-packages /opt/heb/.venv
PY=/opt/heb/.venv/bin/python
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.get_device_name(0))"

$PY -m pip install --quiet --no-cache-dir --ignore-installed lightgbm catboost scikit-learn scipy pandas pyarrow joblib python-chess safetensors zstandard requests
$PY -m pip install --quiet --no-cache-dir --no-deps "git+https://github.com/ChessDS/chessds-dsc.git@v0.1.0"

gcloud storage cp \
  "${BUCKET}/code/clock_utils.py" \
  "${BUCKET}/code/features_core.py" \
  "${BUCKET}/code/cpu_worker.py" \
  "${BUCKET}/code/gpu_worker.py" \
  "${BUCKET}/code/train_v2.py" \
  "${BUCKET}/code/audit_ablations.py" \
  "${BUCKET}/code/audit_stacking_and_arrows.py" \
  "${BUCKET}/code/prospective_nov2026.py" \
  "${BUCKET}/code/enrich_explanations.py" \
  "${BUCKET}/code/enriched_supergm_traces_v2.json" \
  /opt/heb/

gcloud storage cp "${BUCKET}/full_causal/shard_*.parquet" /tmp/shards/
gcloud storage cp "${BUCKET}/audit/nov2026_causal.parquet" /tmp/nov/nov2026_causal.parquet

# 1. Retrain Super-GM v2 Full Ensemble (With Time & Board Only) + CPU bundle on strictly causal clocks
PYTHONPATH=/opt/heb $PY -u /opt/heb/train_v2.py \
  --shards-dir /tmp/shards \
  --out-dir /tmp/models_out \
  --n-jobs 14

gcloud storage cp -r /tmp/models_out/* "${BUCKET}/models_causal/"

# 2. Hermetically clean same-learner ablations + event/player CIs + phase slices + per-class tail calibration
PYTHONPATH=/opt/heb $PY -u /opt/heb/audit_ablations.py \
  --shards-dir /tmp/shards \
  --models-dir /tmp/models_out \
  --out-dir /tmp/audit_out \
  --n-jobs 14

gcloud storage cp /tmp/audit_out/audit_report_dev.json "${BUCKET}/audit_causal/audit_report_dev.json"
gcloud storage cp /tmp/audit_out/baseline_models.joblib "${BUCKET}/audit_causal/baseline_models.joblib"

# 3. Score frozen retrained models ONCE on strictly causal November 2026 prospective holdout
PYTHONPATH=/opt/heb $PY -u /opt/heb/prospective_nov2026.py \
  --models-dir /tmp/models_out \
  --baselines-path /tmp/audit_out/baseline_models.joblib \
  --features-parquet /tmp/nov/nov2026_causal.parquet \
  --out-dir /tmp/audit_out

gcloud storage cp /tmp/audit_out/prospective_nov2026_report.json "${BUCKET}/audit_causal/prospective_nov2026_report.json"

# 4. Re-run stacking leakage & move arrow validation + TC mix
PYTHONPATH=/opt/heb $PY -u /opt/heb/audit_stacking_and_arrows.py \
  --shards-dir /tmp/shards \
  --nov-parquet /tmp/nov/nov2026_causal.parquet \
  --models-dir /tmp/models_out \
  --out /tmp/audit_out/audit_extra.json \
  --n-jobs 14

gcloud storage cp /tmp/audit_out/audit_extra.json "${BUCKET}/audit_causal/audit_extra.json"

# 5. Re-score & enrich all 11 curated viewer games with retrained models, causal clocks, exact DSC-150M arrow probs, and 2-ordering Shapley waterfalls
gcloud storage cp \
  "${BUCKET}/bin/lc0-cuda" \
  "${BUCKET}/bin/lc0_net.pb.gz" \
  "${BUCKET}/bin/stockfish19" \
  "${BUCKET}/bin/dsc-150m-v1.safetensors" \
  "${BUCKET}/bin/dsc-150m-v1.json" \
  /tmp/bin/
chmod +x /tmp/bin/lc0-cuda /tmp/bin/stockfish19

PYTHONPATH=/opt/heb $PY -u /opt/heb/enrich_explanations.py \
  --models-dir /tmp/models_out \
  --bin-dir /tmp/bin \
  --traces-in /opt/heb/enriched_supergm_traces_v2.json \
  --out /tmp/models_out/enriched_supergm_traces_v2.json

gcloud storage cp /tmp/models_out/enriched_supergm_traces_v2.json "${BUCKET}/models_causal/enriched_supergm_traces_v2.json"

echo "RETRAIN_ALL_DONE" > /tmp/audit_out/all_done.txt
gcloud storage cp /tmp/audit_out/all_done.txt "${BUCKET}/audit_causal/all_done.txt"
