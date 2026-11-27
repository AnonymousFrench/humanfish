#!/usr/bin/env bash
set -euxo pipefail

BUCKET="gs://claudetests-482301-human-eval-bar/v2"
mkdir -p /tmp/build && cd /tmp/build

echo "=== 1. System build deps for lc0 CUDA ==="
sudo apt-get update -y
sudo apt-get install -y meson ninja-build protobuf-compiler libprotobuf-dev libgtest-dev git curl pkg-config zlib1g-dev

echo "=== 2. Clone and build lc0 v0.32.1 with CUDA ==="
git clone --depth 1 --branch v0.32.1 --recurse-submodules https://github.com/LeelaChessZero/lc0.git
cd lc0
# Ensure nvcc is in PATH
export PATH="/usr/local/cuda/bin:$PATH"
which nvcc
nvcc --version
meson setup build/release --buildtype=release -Dplain_cuda=true -Dopencl=false -Dblas=false -Ddnnl=false -Donednn=false -Dopenblas=false -Dcudnn=false -Dgtest=false -Dnative_arch=false
ninja -C build/release -j"$(nproc)"
./build/release/lc0 --version

echo "=== 3. Download t3-512x15x16h-distill2 Lc0 network ==="
cd /tmp/build
curl -sL "https://storage.lczero.org/files/networks-contrib/big-transformers/t3-512x15x16h-distill2-swa-03477500.pb.gz" -o lc0_net.pb.gz
ls -lh lc0_net.pb.gz

echo "=== 4. Quick benchmark lc0 on L4 GPU ==="
printf "uci\nsetoption name WeightsFile value /tmp/build/lc0_net.pb.gz\nsetoption name UCI_ShowWDL value true\nsetoption name Backend value cuda-fp16\nsetoption name Threads value 2\nisready\nposition startpos moves e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6\ngo nodes 200\nquit\n" | /tmp/build/lc0/build/release/lc0 || true

echo "=== 5. Cache DSC-150M from HuggingFace ==="
curl -sL "https://huggingface.co/ChessDS/DSC-150M/resolve/main/dsc-150m-v1.safetensors" -o dsc-150m-v1.safetensors
curl -sL "https://huggingface.co/ChessDS/DSC-150M/resolve/main/dsc-150m-v1.json" -o dsc-150m-v1.json
ls -lh dsc-150m-v1.*

echo "=== 6. Upload Stockfish 19 binary too ==="
curl -sL "https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz" -o sf19.tar.gz
tar -xzf sf19.tar.gz
cp stockfish/stockfish-linux-x86-64-universal /tmp/build/stockfish19

echo "=== 7. Upload all prebuilt binaries & weights to GCS ==="
gcloud storage cp /tmp/build/lc0/build/release/lc0 "${BUCKET}/bin/lc0-cuda"
gcloud storage cp /tmp/build/lc0_net.pb.gz "${BUCKET}/bin/lc0_net.pb.gz"
gcloud storage cp /tmp/build/stockfish19 "${BUCKET}/bin/stockfish19"
gcloud storage cp /tmp/build/dsc-150m-v1.safetensors "${BUCKET}/bin/dsc-150m-v1.safetensors"
gcloud storage cp /tmp/build/dsc-150m-v1.json "${BUCKET}/bin/dsc-150m-v1.json"
echo "ALL_GPU_ASSETS_READY" > /tmp/build/assets_done.txt
gcloud storage cp /tmp/build/assets_done.txt "${BUCKET}/bin/assets_done.txt"
echo "=== DONE ==="
