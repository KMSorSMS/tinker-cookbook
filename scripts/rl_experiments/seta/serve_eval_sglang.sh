#!/usr/bin/env bash
set -euo pipefail

# Declarative SGLang OpenAI-compatible evaluation server (runs on a GPU pod, e.g. 8xH20).
#
# Serves either Base Qwen3-8B (/models/Qwen3-8B) or any exported Full-FT HF checkpoint
# (/models/hf-exports/exp-qwen3-8b-fullft-seta-4node-01-step000010) with Qwen3 thinking
# reasoning parser enabled so run_tb2_eval.sh can evaluate Base vs RL Checkpoints identically.
#
# Usage:
#   # Base Qwen3-8B on 8xH20 (TP=2 x DP=4 = 4 parallel replicas for fast 89-task TB2 eval)
#   bash serve_eval_sglang.sh /models/Qwen3-8B
#
#   # Exported RL Step 10 on 2 GPUs (TP=2, DP=1) on custom port
#   TP=2 DP=1 CUDA_VISIBLE_DEVICES=0,1 PORT=8000 bash serve_eval_sglang.sh \
#     /models/hf-exports/exp-qwen3-8b-fullft-seta-4node-01-step000010

MODEL_PATH="${1:-/models/Qwen3-8B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen3-8B}"
RL_ROOT="${RL_ROOT:-/mnt/devpod-home/yzwliam/rl-prj}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
TP="${TP:-2}"
DP="${DP:-4}"
CTX_LEN="${CTX_LEN:-40960}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"
REASONING_PARSER="${REASONING_PARSER:-qwen3}"

if [ ! -f "${MODEL_PATH}/config.json" ]; then
  echo "ERROR: HF model config.json not found under ${MODEL_PATH}" >&2
  exit 1
fi

export PATH="/opt/sglang/bin:${PATH}"
export PYTHONPATH="${RL_ROOT}/sglang/python:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_PROXY="*"
export no_proxy="*"

# Fail-fast provenance check: must use NFS editable sglang
python -c "
import sglang
exp = '${RL_ROOT}/sglang/python/'
assert sglang.__file__.startswith(exp), f'Wrong sglang: {sglang.__file__}'
print('  SGLANG_PKG :', sglang.__file__)
"

echo "=== Starting SGLang Eval Server ==="
echo "  MODEL_PATH : ${MODEL_PATH}"
echo "  SERVED_AS  : ${SERVED_MODEL_NAME}"
echo "  ENDPOINT   : http://${HOST}:${PORT}/v1"
echo "  TOPOLOGY   : TP=${TP}, DP=${DP}, CTX=${CTX_LEN}, MEM=${MEM_FRACTION}, PARSER=${REASONING_PARSER}"

EXTRA_ARGS=()
if [ "${DP}" -gt 1 ]; then
  EXTRA_ARGS+=(--dp-size "${DP}")
fi
if [ -n "${REASONING_PARSER}" ]; then
  EXTRA_ARGS+=(--reasoning-parser "${REASONING_PARSER}")
fi

exec python -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tp-size "${TP}" \
  --context-length "${CTX_LEN}" \
  --mem-fraction-static "${MEM_FRACTION}" \
  --trust-remote-code \
  "${EXTRA_ARGS[@]}"
