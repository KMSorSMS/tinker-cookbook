#!/usr/bin/env bash
set -euo pipefail

# Declarative 4-node (32xH20) Ray cluster helper with explicit trainer/sampler node labels.
#
# Usage:
#   # On head node (trainer-0, e.g. node171):
#   bash start_4node_ray.sh head <HEAD_IP> [trainer|sampler]
#
#   # On worker nodes (trainer-1 on node169; sampler-0/1 on node172/173):
#   bash start_4node_ray.sh worker <HEAD_IP> <trainer|sampler>
#
#   # Check cluster readiness (waits for EXPECTED_GPUS=32):
#   bash start_4node_ray.sh wait 32

MODE="${1:-}"
HEAD_IP="${2:-}"
ROLE="${3:-trainer}"
RAY_PORT="${RAY_PORT:-6379}"
NUM_GPUS="${NUM_GPUS:-8}"

export PATH="/opt/sglang/bin:${PATH}"
RL_ROOT="${RL_ROOT:-/mnt/devpod-home/yzwliam/rl-prj}"
export PYTHONPATH="${RL_ROOT}/miles:${RL_ROOT}/sglang/python:/root/Megatron-LM:${PYTHONPATH:-}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
NET_IF="${NET_IF:-$(ip -o -4 addr show | awk '$2 != "lo" && $4 !~ /^127\./ {print $2; exit}')}"
NET_IF="${NET_IF:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NET_IF}}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${NET_IF}}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-${NET_IF}}"
# Alibaba Cloud eRDMA (erdma_0/1) fails standard libibverbs ibv_create_qp (EINVAL) without liberdma;
# use high-speed eth0 TCP sockets for inter-node NCCL while keeping full NVLink intra-node.
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
# Multi-node Miles assigns MASTER_ADDR per distributed group; clear any single-node 127.0.0.1 default.
unset MASTER_ADDR

case "${MODE}" in
  head)
    if [ -z "${HEAD_IP}" ]; then
      HEAD_IP="$(hostname -I | awk '{print $1}')"
    fi
    echo "=== Starting Ray HEAD on ${HEAD_IP}:${RAY_PORT} (role=${ROLE}, gpus=${NUM_GPUS}, MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX}) ==="
    ray stop --force >/dev/null 2>&1 || true
    sleep 2
    ray start --head \
      --node-ip-address="${HEAD_IP}" \
      --port="${RAY_PORT}" \
      --num-gpus="${NUM_GPUS}" \
      --labels="miles_role=${ROLE}" \
      --disable-usage-stats
    ray status
    ;;
  worker)
    if [ -z "${HEAD_IP}" ]; then
      echo "Usage: $0 worker <HEAD_IP> <trainer|sampler>" >&2
      exit 1
    fi
    MY_IP="$(hostname -I | awk '{print $1}')"
    echo "=== Joining Ray WORKER ${MY_IP} -> ${HEAD_IP}:${RAY_PORT} (role=${ROLE}, gpus=${NUM_GPUS}, MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX}) ==="
    ray stop --force >/dev/null 2>&1 || true
    sleep 2
    ray start \
      --address="${HEAD_IP}:${RAY_PORT}" \
      --node-ip-address="${MY_IP}" \
      --num-gpus="${NUM_GPUS}" \
      --labels="miles_role=${ROLE}" \
      --disable-usage-stats
    ray status
    ;;
  wait)
    EXPECTED_GPUS="${HEAD_IP:-32}"
    TIMEOUT_S="${ROLE:-180}"
    echo "=== Waiting for Ray cluster to report >= ${EXPECTED_GPUS} GPUs (timeout ${TIMEOUT_S}s) ==="
    START_TS="$(date +%s)"
    while true; do
      GPUS="$(python -c 'import ray; ray.init(address="auto", ignore_reinit_error=True, log_to_driver=False); print(int(ray.cluster_resources().get("GPU", 0)))' 2>/dev/null || echo 0)"
      if [ "${GPUS}" -ge "${EXPECTED_GPUS}" ]; then
        echo "Ray cluster READY: ${GPUS} GPUs available."
        ray status
        exit 0
      fi
      NOW="$(date +%s)"
      if [ $((NOW - START_TS)) -ge "${TIMEOUT_S}" ]; then
        echo "ERROR: Timed out waiting for ${EXPECTED_GPUS} GPUs (currently ${GPUS})" >&2
        ray status || true
        exit 1
      fi
      sleep 3
    done
    ;;
  *)
    echo "Usage:" >&2
    echo "  $0 head [HEAD_IP] [trainer|sampler]" >&2
    echo "  $0 worker <HEAD_IP> <trainer|sampler>" >&2
    echo "  $0 wait [EXPECTED_GPUS=32] [TIMEOUT_S=180]" >&2
    exit 1
    ;;
esac
