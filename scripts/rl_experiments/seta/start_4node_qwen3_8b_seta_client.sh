#!/usr/bin/env bash
set -euo pipefail

# Official-aligned Qwen3-8B Full-FT SETA-Env RL Client (runs on yzwliam-rl-cpu).
#
# Reproduces CAMEL-AI SETA (arXiv:2607.10891) Qwen3-8B-SETA-Env-RL on full 4,561-task SETA-Env:
#   - Full-FT (lora_rank=0) on Qwen/Qwen3-8B (native 40,960 context)
#   - Dataset: full audited SETA-Env (SETA_Synth + SETA_Evolve, 4,561 CPU tasks)
#   - Batch: 16 groups x 8 trials = 128 episodes/step
#   - LR=1e-6, kl_penalty_coef=0.0, grad_clip_norm=1.0, temperature=1.0
#   - Max per-turn response tokens: 16384; Terminus-2 context limit 36864 (summarize at 28000)
#   - Checkpoints every 10 steps (save_every=10) for Terminal-Bench 2.0 comparison vs Base Qwen3-8B
#
# Usage (on yzwliam-rl-cpu co-located with Ray head node):
#   bash start_4node_qwen3_8b_seta_client.sh [EXP_NAME]

EXP_NAME="${1:-exp-qwen3-8b-fullft-seta-4node-01}"
RL_ROOT="${RL_ROOT:-/mnt/devpod-home/yzwliam/rl-prj}"
RUNS_DIR="${RUNS_DIR:-${RL_ROOT}/runs}"
SEC="/mnt/devpod-home/yzwliam/.secrets-sap3"
VF_CONFIG="${VF_CONFIG:-${RL_ROOT}/seta-tasks/alidev1-qwen3-8b-seta-full-36k.json}"
AENV_BIN="${AENV_BIN:-${RL_ROOT}/tools/agentenv/aenv}"

export TINKER_BASE_URL="${TINKER_BASE_URL:-http://127.0.0.1:26917}"
export TINKER_API_KEY="${TINKER_API_KEY:-tml-alidev1-seta-full}"
export E2B_API_KEY="$(cat "${SEC}/aenv-key")"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

LR="${LR:-1e-6}"
MAX_STEPS="${MAX_STEPS:-300}"
NUM_EPOCHS="${NUM_EPOCHS:-2}"
MAX_TOKENS="${MAX_TOKENS:-16384}"
GROUPS_PER_BATCH="${GROUPS_PER_BATCH:-16}"
GROUP_SIZE="${GROUP_SIZE:-8}"
MAX_CONCURRENT_ROLLOUTS="${MAX_CONCURRENT_ROLLOUTS:-64}"
SAVE_EVERY="${SAVE_EVERY:-10}"
SEED="${SEED:-42}"

RUN_DIR="${RUNS_DIR}/${EXP_NAME}"
mkdir -p "${RUN_DIR}/logs"

# 1. Preflight checks
if [ ! -x "${AENV_BIN}" ]; then
  echo "ERROR: AgentENV CLI not executable at ${AENV_BIN}" >&2
  exit 1
fi
if [ ! -f "${VF_CONFIG}" ]; then
  echo "ERROR: Audited SETA 36k config not found at ${VF_CONFIG}. Run prepare_seta_env.py first." >&2
  exit 1
fi

# 2. Ensure sap3 forward (28300->18300) + reverse (28303->28301) SSH tunnel is alive
if ! curl -sf -m 3 http://127.0.0.1:28300/health >/dev/null 2>&1; then
  echo "Starting sap3 AgentENV SSH tunnel (28300->18300, 28303->28301)..."
  pkill -f "[a]gentenv_sap3_ed25519" 2>/dev/null || true
  nohup ssh -F /dev/null -NT \
    -o ExitOnForwardFailure=yes \
    -o IdentitiesOnly=yes \
    -o ServerAliveInterval=20 \
    -o ServerAliveCountMax=3 \
    -o UserKnownHostsFile="${SEC}/known_hosts" \
    -i "${SEC}/agentenv_sap3_ed25519" \
    -p 15013 \
    -L 127.0.0.1:28300:127.0.0.1:18300 \
    -R 192.168.200.15:28303:127.0.0.1:28301 \
    yzw@117.74.64.224 </dev/null >/tmp/sap3_tunnel.log 2>&1 &
  sleep 2
fi

curl -sf -m 5 "${TINKER_BASE_URL}/api/v1/healthz" >/dev/null || { echo "ERROR: Miles gateway ${TINKER_BASE_URL} unreachable" >&2; exit 1; }
curl -sf -m 5 http://127.0.0.1:28300/health >/dev/null || { echo "ERROR: sap3 AgentENV 28300 unreachable" >&2; exit 1; }

# Verify Miles server is actually in Full-FT mode serving Qwen/Qwen3-8B
/usr/local/bin/py-tinker -c "
import json, urllib.request
data = json.loads(urllib.request.urlopen('${TINKER_BASE_URL}/api/v1/server_config', timeout=5).read())
t = data.get('tinker', {})
topo = data.get('topology', {})
print('  SERVER_MODE :', t.get('training_mode'), '| base_model:', t.get('base_model'), '| max_tokens_per_sample:', t.get('max_tokens_per_sample'))
print('  TOPOLOGY    :', topo)
assert t.get('training_mode') == 'full_ft', f'Expected full_ft server, got {t.get(\"training_mode\")}'
assert t.get('base_model') == 'Qwen/Qwen3-8B', f'Expected Qwen/Qwen3-8B server, got {t.get(\"base_model\")}'
"

echo "=== Starting 4-Node Qwen3-8B Full-FT SETA-Env RL Client ==="
echo "  EXP_NAME   : ${EXP_NAME}"
echo "  VF_CONFIG  : ${VF_CONFIG}"
echo "  AENV_BIN   : ${AENV_BIN} ($(${AENV_BIN} --version 2>/dev/null || echo unknown))"
echo "  LR         : ${LR}, KL=0.0, GRAD_CLIP=1.0, LORA_RANK=0 (Full-FT)"
echo "  BATCH      : ${GROUPS_PER_BATCH} groups x ${GROUP_SIZE} = $((GROUPS_PER_BATCH * GROUP_SIZE)) episodes/step (max_concurrent=${MAX_CONCURRENT_ROLLOUTS})"
echo "  RUN_DIR    : ${RUN_DIR}"

cd "${RL_ROOT}/tinker-cookbook"

exec /usr/local/bin/py-tinker -u -m tinker_cookbook.recipes.verifiers_rl.train \
  model_name=Qwen/Qwen3-8B \
  tokenizer_path=/models/Qwen3-8B \
  renderer_name=qwen3 \
  chat_template_kwargs='{"enable_thinking":true}' \
  temperature=1.0 \
  max_tokens="${MAX_TOKENS}" \
  vf_env_id=verifiers-agentenv \
  vf_env_args="@${VF_CONFIG}" \
  dataset_n=-1 \
  dataset_seed="${SEED}" \
  num_epochs="${NUM_EPOCHS}" \
  groups_per_batch="${GROUPS_PER_BATCH}" \
  group_size="${GROUP_SIZE}" \
  max_concurrent_rollouts="${MAX_CONCURRENT_ROLLOUTS}" \
  lora_rank=0 \
  loss_fn=ppo \
  kl_penalty_coef=0.0 \
  grad_clip_norm=1.0 \
  learning_rate="${LR}" \
  max_steps="${MAX_STEPS}" \
  eval_every=0 \
  save_every="${SAVE_EVERY}" \
  seed="${SEED}" \
  deterministic=True \
  save_run_fingerprint=True \
  behavior_if_log_dir_exists=resume \
  log_path="${RUN_DIR}"
