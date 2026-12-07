#!/usr/bin/env bash
# Universal Docker launcher for DeepSeek-V4.1-Flash on 1 / 2 / 4 / 8 Ascend 910B NPUs
# Usage examples:
#   # 1-card (single Ascend 910B 32GB/64GB):
#   NPU_DEVICES=0 MODEL_DIR=/data/models/DeepSeek-V4.1-Flash ./scripts/start_docker.sh
#
#   # 2-card PP=2 (e.g. cards 2 & 3 on a shared 8-card host, reserving 4 cores/NUMA node):
#   NPU_DEVICES=2,3 RESERVE_CORES_PER_NODE=4 MODEL_DIR=/data/models/DeepSeek-V4.1-Flash ./scripts/start_docker.sh
#
#   # 4-card PP=4:
#   NPU_DEVICES=0,1,2,3 MODEL_DIR=/data/models/DeepSeek-V4.1-Flash ./scripts/start_docker.sh
#
#   # 8-card PP=8:
#   NPU_DEVICES=0,1,2,3,4,5,6,7 MODEL_DIR=/data/models/DeepSeek-V4.1-Flash ./scripts/start_docker.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE="${IMAGE:-docker.cnb.cool/shabbywhineyear/buddhahouse/vllm-ascend:v0.34.0rc1-qwen4moe}"
CONTAINER_NAME="${CONTAINER_NAME:-dsv41-ascend-server}"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR=/path/to/DeepSeek-V4.1-Flash}"
DATA_DIR="${DATA_DIR:-${REPO_DIR}/data}"
NPU_DEVICES="${NPU_DEVICES:-0,1}"
PORT="${PORT:-8009}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-131072}"
MAX_BATCH_SLOTS="${MAX_BATCH_SLOTS:-5}"
RESERVE_CORES_PER_NODE="${RESERVE_CORES_PER_NODE:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "${DATA_DIR}"

# Build --device flags & contiguous container-visible ASCEND_RT_VISIBLE_DEVICES=0,1,...,N-1
IFS=',' read -r -a DEV_ARR <<< "${NPU_DEVICES}"
NUM_NPUS="${#DEV_ARR[@]}"
DEVICE_FLAGS=(
  "--device=/dev/davinci_manager"
  "--device=/dev/devmm_svm"
  "--device=/dev/hisi_hdc"
)
VISIBLE_LIST=()
for idx in "${!DEV_ARR[@]}"; do
  phys_id="${DEV_ARR[$idx]// /}"
  DEVICE_FLAGS+=("--device=/dev/davinci${phys_id}")
  VISIBLE_LIST+=("${idx}")
done
VISIBLE_CSV="$(IFS=','; echo "${VISIBLE_LIST[*]}")"

echo "[LAUNCH] Container=${CONTAINER_NAME} | Physical NPUs=${NPU_DEVICES} (PP=${NUM_NPUS}) | Port=${PORT}"
echo "[LAUNCH] Model=${MODEL_DIR} | Data=${DATA_DIR} | ReserveCores/Node=${RESERVE_CORES_PER_NODE}"

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

# Note: Mount host Ascend driver libs read-only; adjust paths if your host uses custom Ascend driver locations.
DRIVER_MOUNTS=()
for p in \
  /usr/local/Ascend/driver/lib64 \
  /usr/local/Ascend/driver/version.info \
  /usr/local/sbin/npu-smi \
  /etc/ascend_install.info
do
  if [ -e "${p}" ]; then
    DRIVER_MOUNTS+=("-v" "${p}:${p}:ro")
  fi
done

exec docker run -d --name "${CONTAINER_NAME}" \
  --restart unless-stopped \
  --ipc=host --net=host \
  --cap-add=SYS_NICE \
  "${DEVICE_FLAGS[@]}" \
  "${DRIVER_MOUNTS[@]}" \
  -v "${REPO_DIR}:/workspace/dsv41-ascend-engine" \
  -v "${MODEL_DIR}:/models/DeepSeek-V4.1-Flash:ro" \
  -v "${DATA_DIR}:/data/dsv41_engine" \
  -e "ASCEND_RT_VISIBLE_DEVICES=${VISIBLE_CSV}" \
  -e "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True" \
  -e "TRITON_CACHE_DIR=/tmp/triton_cache" \
  -e "DSV41_RESERVE_CORES_PER_NODE=${RESERVE_CORES_PER_NODE}" \
  -e "PYTHONPATH=/workspace/dsv41-ascend-engine/src" \
  "${IMAGE}" \
  bash -c "
    set -euo pipefail
    cd /workspace/dsv41-ascend-engine
    if [ ! -f build/libdsv41_mxfp4.so ]; then
      make
    fi
    exec python3 -u -m dsv41_engine.server \
      --model-dir /models/DeepSeek-V4.1-Flash \
      --host 0.0.0.0 \
      --port ${PORT} \
      --num-npus ${NUM_NPUS} \
      --reserve-cores-per-node ${RESERVE_CORES_PER_NODE} \
      --max-seq-len ${MAX_SEQ_LEN} \
      --max-batch-slots ${MAX_BATCH_SLOTS} \
      --tier-plan /data/dsv41_engine/tier_plan.json \
      --dspark-tier-plan /data/dsv41_engine/tier_plan_dspark.json \
      --cold-store /data/dsv41_engine/cold_experts.bin \
      --kv-cache-dir /data/dsv41_engine/kv_sessions \
      ${EXTRA_ARGS}
  "
