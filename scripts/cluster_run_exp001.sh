#!/usr/bin/env bash
# cluster_run_exp001.sh — run E-001 inside ROCm Docker on MI300X node
#
# Usage (from the compute node, inside a screen session):
#   bash $WS_NUMBERS_DIR/scripts/cluster_run_exp001.sh
#
# Prereq: code + scripts already rsynced to $WS_NUMBERS_DIR/
# Docker image: rocm/pytorch:latest

set -euo pipefail

SHARED_DIR="$SHARED_DIR"
REPO_DIR="${SHARED_DIR}/ws_numbers"
RESULTS_DIR="${SHARED_DIR}/ws_numbers/results"
IMAGE="rocm/pytorch:latest"
JOB_NAME="ws-numbers-exp001-singularity"

echo "======================================================"
echo " ws_numbers | E-001 flat singularity baseline"
echo " Job name : ${JOB_NAME}"
echo " Image    : ${IMAGE}"
echo " Results  : ${RESULTS_DIR}"
echo "======================================================"

docker run --rm \
  --name "${JOB_NAME}" \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --ipc=host \
  --network=host \
  --privileged \
  -v "${SHARED_DIR}:${SHARED_DIR}" \
  -e PYTORCH_ROCM_ARCH="gfx942" \
  -e HSA_OVERRIDE_GFX_VERSION="9.4.2" \
  -e ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  "${IMAGE}" \
  bash -c "
    pip install -e ${REPO_DIR}[dev] -q --no-cache-dir && \
    python ${REPO_DIR}/scripts/entrypoint_exp001.py \
      --output-dir ${RESULTS_DIR} \
      --steps 50000
  "

echo "======================================================"
echo " E-001 complete. Check results in ${RESULTS_DIR}"
echo "======================================================"
