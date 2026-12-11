#!/usr/bin/env bash
set -euo pipefail

# Official-aligned 4-node (32xH20 96GB) Miles Full-FT Tinker Server for SETA-Env.
#
# Topology (aligned with camel-ai/seta qwen3_8_27b_grpo):
#   - 2 trainer nodes (16xH20): TP=4 x PP=1 x CP=4 = DP=1, max_tokens_per_gpu=32768 -> 131072 seq len
#   - 2 rollout nodes (16xH20): 4 x TP4 SGLang engines (12.8 GB weights/GPU, Radix Cache + Overlap Schedule +
#     Custom NVLink AllReduce ON -> ~70-90 tok/s/req on H20, matching empirical seta128-lora-01 speed).
#   - Uses MILES_RAY_GPU_ROLE_LABEL=miles_role to bind trainer/sampler nodes deterministically.
#
# Prerequisites:
#   1. All 4 nodes launched from cloud template yzwliam-miles-h20-8gpu (editable miles + sglang).
#   2. /models/Qwen3.8-27B present identically on all 4 nodes.
#   3. 4-node Ray cluster running via start_4node_ray.sh (2 nodes labeled trainer, 2 labeled sampler).
#
# Usage (run on Ray head node, e.g. node171):
#   bash start_4node_seta_server.sh [EXP_NAME]

EXP_NAME="${1:-exp-qwen38-27b-fullft-seta-4node-01}"
RL_ROOT="${RL_ROOT:-/mnt/devpod-home/yzwliam/rl-prj}"
RUNS_DIR="${RUNS_DIR:-${RL_ROOT}/runs}"
MODEL_PATH="${MODEL_PATH:-/models/Qwen3.8-27B}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.8-27B}"
MODEL_TYPE="${MODEL_TYPE:-qwen3.8-27B}"
PORT="${PORT:-26917}"
LR="${LR:-1e-6}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-32768}"
SGLANG_CTX_LEN="${SGLANG_CTX_LEN:-163840}"
SGLANG_MAX_TOTAL_TOKENS="${SGLANG_MAX_TOTAL_TOKENS:-262144}"
EXPECTED_GPUS="${EXPECTED_GPUS:-32}"
TINKER_DETERMINISTIC="${TINKER_DETERMINISTIC:-0}"

RUN_DIR="${RUNS_DIR}/${EXP_NAME}"
CKPT_ROOT="${CKPT_ROOT:-/models/.ckpts-${EXP_NAME}}"
LOG_FILE="${RUN_DIR}/logs/trainer_server.log"

mkdir -p "${RUN_DIR}/logs" "${CKPT_ROOT}"

export PATH="/opt/sglang/bin:${PATH}"
export PYTHONPATH="${RL_ROOT}/miles:${RL_ROOT}/sglang/python:/root/Megatron-LM:${PYTHONPATH:-}"
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
export MILES_RAY_GPU_ROLE_LABEL="${MILES_RAY_GPU_ROLE_LABEL:-miles_role}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
NET_IF="${NET_IF:-$(ip -o -4 addr show | awk '$2 != "lo" && $4 !~ /^127\./ {print $2; exit}')}"
NET_IF="${NET_IF:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NET_IF}}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${NET_IF}}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-${NET_IF}}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
unset MASTER_ADDR
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HOME=/models/.hf-cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled
export NO_PROXY="*"
export no_proxy="*"

cd "${RL_ROOT}/miles"

# 1. Fail-fast code provenance check
python -c "
import miles.tinker.core.types as mt, miles_plugins as mp, sglang
exp_m = '${RL_ROOT}/miles/'
exp_s = '${RL_ROOT}/sglang/python/'
assert mt.__file__.startswith(exp_m), f'Wrong miles: {mt.__file__}'
assert mp.__file__.startswith(exp_m), f'Wrong miles_plugins: {mp.__file__}'
assert sglang.__file__.startswith(exp_s), f'Wrong sglang: {sglang.__file__}'
assert hasattr(mt.GatewayConfig, 'server_config'), 'miles missing /api/v1/server_config'
print(f'  MILES_PKG : {mt.__file__}')
print(f'  SGLANG_PKG: {sglang.__file__}')
"

# 2. Fail-fast Ray cluster & role label check across all 4 nodes (32 GPUs)
python -c "
import os, ray
ray.init(address=os.environ.get('RAY_ADDRESS', 'auto'), ignore_reinit_error=True, log_to_driver=False)
nodes = [n for n in ray.nodes() if n.get('Alive')]
total_gpus = int(ray.cluster_resources().get('GPU', 0))
role_key = os.environ['MILES_RAY_GPU_ROLE_LABEL']
role_gpus = {'trainer': 0, 'sampler': 0}
for n in nodes:
    g = int((n.get('Resources') or {}).get('GPU', 0))
    role = (n.get('Labels') or {}).get(role_key)
    if role in role_gpus:
        role_gpus[role] += g
print(f'  RAY_NODES : {len(nodes)} alive, total_gpus={total_gpus}, roles={role_gpus}')
assert total_gpus >= int('${EXPECTED_GPUS}'), f'Need >= ${EXPECTED_GPUS} GPUs in Ray, got {total_gpus}'
assert role_gpus['trainer'] >= 16, f'Need >= 16 trainer GPUs ({role_key}=trainer), got {role_gpus}'
assert role_gpus['sampler'] >= 16, f'Need >= 16 sampler GPUs ({role_key}=sampler), got {role_gpus}'

@ray.remote(num_cpus=0)
def _check_node_files(model_path, rl_root):
    import socket
    from pathlib import Path
    import miles.tinker.core.types as mt, sglang
    ok_model = (Path(model_path) / 'config.json').is_file()
    return {
        'host': socket.gethostname(),
        'model_ok': ok_model,
        'miles': mt.__file__,
        'sglang': sglang.__file__,
    }

checks = ray.get([
    _check_node_files.options(resources={f'node:{n[\"NodeManagerAddress\"]}': 0.001}).remote('${MODEL_PATH}', '${RL_ROOT}')
    for n in nodes
])
for c in checks:
    print('  NODE_CHECK:', c)
    assert c['model_ok'], f'Missing ${MODEL_PATH} on {c[\"host\"]}'
    assert c['miles'].startswith('${RL_ROOT}/miles/'), f'Wrong miles on {c[\"host\"]}: {c[\"miles\"]}'
    assert c['sglang'].startswith('${RL_ROOT}/sglang/python/'), f'Wrong sglang on {c[\"host\"]}: {c[\"sglang\"]}'
"

echo "=== Starting 4-Node (32xH20) Qwen3.8-27B Full-FT Tinker Server (131k ctx) ==="
echo "  EXP_NAME  : ${EXP_NAME}"
echo "  MODEL     : ${MODEL_PATH} (${BASE_MODEL}, type=${MODEL_TYPE})"
echo "  TOPOLOGY  : Actor=2x8 H20 (TP4 x PP1 x CP4, max_tokens_per_gpu=${MAX_TOKENS_PER_GPU} -> 131072)"
echo "              Rollout=2x8 H20 (4 x TP4 SGLang engines, ctx=${SGLANG_CTX_LEN}, deterministic=${TINKER_DETERMINISTIC}, balanced router)"
echo "  LR        : ${LR}, PORT=${PORT}"
echo "  CKPT_ROOT : ${CKPT_ROOT}"
echo "  LOG_FILE  : ${LOG_FILE}"

model_args_text=$(python "${RL_ROOT}/miles/miles/utils/external_utils/model_args_utils.py" "${MODEL_TYPE}")
read -r -a model_args <<< "${model_args_text}"

det_args=()
if [ "${TINKER_DETERMINISTIC}" = "1" ]; then
  det_args=(--tinker-deterministic)
fi

nohup python -u "${RL_ROOT}/miles/serve_tinker.py" \
  "${model_args[@]}" \
  --tinker-training-mode full_ft \
  --tinker-base-model "${BASE_MODEL}" \
  --tinker-server-host 127.0.0.1 \
  --tinker-server-port "${PORT}" \
  --tinker-checkpoint-root "${CKPT_ROOT}" \
  "${det_args[@]}" \
  --multi-lora-n-adapters 0 \
  --hf-checkpoint "${MODEL_PATH}" \
  --megatron-to-hf-mode raw \
  --num-gpus-per-node 8 \
  --actor-num-nodes 2 \
  --actor-num-gpus-per-node 8 \
  --rollout-num-gpus 16 \
  --rollout-num-gpus-per-engine 4 \
  --tensor-model-parallel-size 4 \
  --sequence-parallel \
  --pipeline-model-parallel-size 1 \
  --context-parallel-size 4 \
  --expert-model-parallel-size 1 \
  --expert-tensor-parallel-size 1 \
  --bf16 \
  --optimizer adam \
  --lr "${LR}" \
  --optimizer-cpu-offload \
  --overlap-cpu-optimizer-d2h-h2d \
  --use-precision-aware-optimizer \
  --use-dynamic-batch-size \
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}" \
  --recompute-granularity full \
  --recompute-method uniform \
  --recompute-num-layers 1 \
  --qkv-format thd \
  --log-probs-chunk-size 256 \
  --no-gradient-accumulation-fusion \
  --accumulate-allreduce-grads-in-fp32 \
  --attention-dropout 0.0 \
  --hidden-dropout 0.0 \
  --attention-softmax-in-fp32 \
  --attention-backend flash \
  --pause-generation-mode retract \
  --sglang-tokenizer-path "${MODEL_PATH}" \
  --sglang-context-length "${SGLANG_CTX_LEN}" \
  --sglang-max-total-tokens "${SGLANG_MAX_TOTAL_TOKENS}" \
  --sglang-mem-fraction-static 0.78 \
  --sglang-max-running-requests 64 \
  --sglang-cuda-graph-backend-prefill disabled \
  --router-balance-abs-threshold 4 \
  --router-balance-rel-threshold 1.2 \
  --deploy-component all > "${LOG_FILE}" 2>&1 &

SRV_PID=$!
echo "${SRV_PID}" > "${RUN_DIR}/server.pid"
echo "Server PID=${SRV_PID}, waiting for healthz on :${PORT} (typically 3~6 min across 4 nodes)..."

for i in $(seq 1 180); do
  if ! kill -0 "${SRV_PID}" 2>/dev/null; then
    echo "ERROR: Server exited early! Last 60 lines of ${LOG_FILE}:"
    tail -n 60 "${LOG_FILE}"
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/api/v1/healthz" >/dev/null 2>&1; then
    echo "SERVER READY after $((i * 5))s! (PID=${SRV_PID}, http://127.0.0.1:${PORT})"
    exit 0
  fi
  sleep 5
done

echo "ERROR: Timed out waiting for healthz! Tail of ${LOG_FILE}:"
tail -n 60 "${LOG_FILE}"
exit 1
