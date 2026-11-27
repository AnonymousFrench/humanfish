#!/usr/bin/env bash
set -euo pipefail
NAME="$1"
SHARDS="$2"
PREF_IDX="${3:-0}"

CANDS=(
  "us-west1-c g2-standard-4 nvidia-l4"
  "us-west1-a g2-standard-4 nvidia-l4"
  "us-east1-b g2-standard-4 nvidia-l4"
  "us-east1-c g2-standard-4 nvidia-l4"
  "us-east1-d g2-standard-4 nvidia-l4"
  "us-east4-a g2-standard-4 nvidia-l4"
  "us-east4-b g2-standard-4 nvidia-l4"
  "us-east4-c g2-standard-4 nvidia-l4"
  "us-central1-c g2-standard-4 nvidia-l4"
  "us-central1-a g2-standard-4 nvidia-l4"
  "us-west1-b g2-standard-4 nvidia-l4"
  "us-west1-c g2-standard-4 nvidia-l4"
)
N=${#CANDS[@]}
for ((i=0; i<N; i++)); do
  idx=$(( (PREF_IDX + i) % N ))
  read -r ZONE MTYPE ACCEL <<< "${CANDS[$idx]}"
  if gcloud compute instances create "$NAME" \
    --zone="$ZONE" \
    --machine-type="$MTYPE" \
    --accelerator="type=${ACCEL},count=1" \
    --maintenance-policy=TERMINATE \
    --provisioning-model=SPOT \
    --instance-termination-action=DELETE \
    --image-family=pytorch-2-9-cu129-ubuntu-2404-nvidia-580 \
    --image-project=deeplearning-platform-release \
    --boot-disk-size=100GB \
    --boot-disk-type=pd-ssd \
    --scopes=storage-full \
    --labels="project=human-eval-bar,role=gpu" \
    --metadata="shards=${SHARDS}" \
    --metadata-from-file=startup-script=/home/pmux/human-eval-bar/v2/startup_gpu_worker.sh >/tmp/create_${NAME}.out 2>&1; then
    echo "CREATED ${NAME} in ${ZONE} (L4) shards=${SHARDS}"
    exit 0
  fi
done
echo "FAILED to create ${NAME} on L4!"
exit 1
