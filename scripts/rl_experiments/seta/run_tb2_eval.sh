#!/usr/bin/env bash
set -euo pipefail

# Declarative Terminal-Bench 2.0 (89 tasks) evaluator via vf-run + verifiers-agentenv + sap3.
# Runs on yzwliam-rl-cpu against any OpenAI-compatible SGLang server (Base Qwen3-8B or RL Step N).
#
# Usage:
#   # Dry-run config validation (does not require live SGLang or sap3 sandboxes)
#   DRY_RUN=1 bash run_tb2_eval.sh tb2-qwen3-8b-base
#
#   # Quick 2-task smoke test
#   LIMIT=2 bash run_tb2_eval.sh tb2-qwen3-8b-smoke
#
#   # Full 89-task Terminal-Bench 2.0 benchmark (pass@1 or avg@k via NUM_ROLLOUTS)
#   BASE_URL=http://127.0.0.1:8000/v1 bash run_tb2_eval.sh tb2-qwen3-8b-base
#   BASE_URL=http://127.0.0.1:8000/v1 bash run_tb2_eval.sh tb2-qwen3-8b-step000010

RUN_NAME="${1:-tb2-qwen3-8b-eval}"
RL_ROOT="${RL_ROOT:-/mnt/devpod-home/yzwliam/rl-prj}"
SEC="/mnt/devpod-home/yzwliam/.secrets-sap3"
TB2_CONFIG="${TB2_CONFIG:-${RL_ROOT}/seta-tasks/alidev1-tb2-qwen3-8b.toml}"
EVAL_OUT_DIR="${EVAL_OUT_DIR:-${RL_ROOT}/evals/terminal-bench-2}"
VF_RUN_BIN="${VF_RUN_BIN:-/opt/venvs/tinker/bin/vf-run}"
AENV_BIN="${AENV_BIN:-${RL_ROOT}/tools/agentenv/aenv}"

BASE_URL="${BASE_URL:-http://127.0.0.1:8000/v1}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-8B}"
NUM_ROLLOUTS="${NUM_ROLLOUTS:-1}"
MAX_CONCURRENT="${MAX_CONCURRENT:-32}"
LIMIT="${LIMIT:-}"
DRY_RUN="${DRY_RUN:-0}"
TUNNEL_URL="${TUNNEL_URL:-http://192.168.200.15:28303}"
TUNNEL_PORT="${TUNNEL_PORT:-28301}"
TUNNEL_REMOTE_PORT="${TUNNEL_REMOTE_PORT:-28303}"

export EVAL_API_KEY="${EVAL_API_KEY:-dummy-local-sglang}"
export E2B_API_KEY="$(cat "${SEC}/aenv-key")"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ ! -x "${VF_RUN_BIN}" ]; then
  echo "ERROR: vf-run not executable at ${VF_RUN_BIN}" >&2
  exit 1
fi
if [ ! -x "${AENV_BIN}" ]; then
  echo "ERROR: aenv not executable at ${AENV_BIN}" >&2
  exit 1
fi
if [ ! -f "${TB2_CONFIG}" ]; then
  echo "ERROR: Terminal-Bench 2.0 config not found at ${TB2_CONFIG}. Run prepare_tb2_eval.py first." >&2
  exit 1
fi

mkdir -p "${EVAL_OUT_DIR}"

EXTRA_ARGS=(
  --run.name "${RUN_NAME}"
  --run.dir "${RUN_NAME}"
  --output-dir "${EVAL_OUT_DIR}"
  --model "${MODEL_NAME}"
  --client.base-url "${BASE_URL}"
  --num-rollouts "${NUM_ROLLOUTS}"
  --max-concurrent "${MAX_CONCURRENT}"
  --env.interception.tunnel.url "${TUNNEL_URL}"
  --env.interception.tunnel.port "${TUNNEL_PORT}"
)

if [ -n "${LIMIT}" ]; then
  EXTRA_ARGS+=(--select.limit "${LIMIT}")
fi

if [ "${DRY_RUN}" = "1" ]; then
  echo "=== Dry-Run Validating Terminal-Bench 2.0 vf-run Config ==="
  exec "${VF_RUN_BIN}" @ "${TB2_CONFIG}" "${EXTRA_ARGS[@]}" --dry-run True
fi

# 1. Ensure sap3 forward (28300->18300) + reverse (TUNNEL_REMOTE_PORT->TUNNEL_PORT) SSH tunnel is alive
if ! curl -sf -m 3 http://127.0.0.1:28300/health >/dev/null 2>&1; then
  echo "Starting sap3 AgentENV SSH tunnel (28300->18300, ${TUNNEL_REMOTE_PORT}->${TUNNEL_PORT})..."
  nohup ssh -F /dev/null -NT \
    -o ExitOnForwardFailure=yes \
    -o IdentitiesOnly=yes \
    -o ServerAliveInterval=20 \
    -o ServerAliveCountMax=3 \
    -o UserKnownHostsFile="${SEC}/known_hosts" \
    -i "${SEC}/agentenv_sap3_ed25519" \
    -p 15013 \
    -L 127.0.0.1:28300:127.0.0.1:18300 \
    -R "192.168.200.15:${TUNNEL_REMOTE_PORT}:127.0.0.1:${TUNNEL_PORT}" \
    yzw@117.74.64.224 </dev/null >/tmp/sap3_eval_tunnel.log 2>&1 &
  sleep 2
fi

curl -sf -m 5 http://127.0.0.1:28300/health >/dev/null || { echo "ERROR: sap3 AgentENV 28300 unreachable" >&2; exit 1; }
curl -sf -m 5 "${BASE_URL}/models" >/dev/null || { echo "ERROR: Eval SGLang endpoint ${BASE_URL}/models unreachable" >&2; exit 1; }

echo "=== Starting Terminal-Bench 2.0 Evaluation ==="
echo "  RUN_NAME       : ${RUN_NAME}"
echo "  TB2_CONFIG     : ${TB2_CONFIG}"
echo "  BASE_URL       : ${BASE_URL} (model=${MODEL_NAME})"
echo "  ROLLOUTS/CONC  : r=${NUM_ROLLOUTS}, max_concurrent=${MAX_CONCURRENT}, limit=${LIMIT:-all(89)}"
echo "  OUTPUT_DIR     : ${EVAL_OUT_DIR}/${RUN_NAME}"

set +e
"${VF_RUN_BIN}" @ "${TB2_CONFIG}" "${EXTRA_ARGS[@]}"
RC=$?
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRACES_FILE="${EVAL_OUT_DIR}/${RUN_NAME}/traces.jsonl"
if [ -f "${TRACES_FILE}" ]; then
  /usr/local/bin/py-tinker "${SCRIPT_DIR}/summarize_tb2_eval.py" "${TRACES_FILE}"
fi

exit "${RC}"
