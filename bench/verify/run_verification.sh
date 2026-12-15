#!/usr/bin/env bash
# Reproducible one-command independent verification suite for ruby-gfx900.
# Runs community-trusted & official tools against a live g9-server instance:
#   1. Hardware / ROCm / ReBAR / AVFS / thermal snapshot
#   2. llama-benchy (r/LocalLLaMA community OpenAI API benchmarker + coherence test)
#   3. Official openai + anthropic Python SDK client-side wall-clock verifier
#      (cold greedy code, sampled code, reasoning, Claude Code Read->Write edit,
#       plain file edit, and 16K deep-context prefill + decode)
#
# Usage:
#   BASE_URL=http://127.0.0.1:8080 MODEL=qwen4-35b-a3b-q4 ./bench/verify/run_verification.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8080}"
MODEL="${MODEL:-qwen4-35b-a3b-q4}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/bench/verification}"
VENV="${VENV:-/tmp/ruby-verify-venv}"

mkdir -p "${OUT_DIR}"

if [ ! -x "${VENV}/bin/llama-benchy" ]; then
  echo "[1/4] Creating clean venv at ${VENV} with llama-benchy, openai, anthropic..."
  python3 -m venv "${VENV}"
  "${VENV}/bin/pip" install -q --upgrade pip
  "${VENV}/bin/pip" install -q llama-benchy openai anthropic
fi

echo "[2/4] Capturing hardware, ROCm, ReBAR, AVFS, and server state..."
bash "${SCRIPT_DIR}/capture_hw_proof.sh" | tee "${OUT_DIR}/hardware_proof.txt"

echo "[3/4] Running official openai + anthropic SDK client-side verifier..."
"${VENV}/bin/python3" "${SCRIPT_DIR}/verify_official_sdks.py" \
  --base-url "${BASE_URL}" \
  --model "${MODEL}" \
  --runs 3 \
  --repo-dir "${REPO_ROOT}" \
  --wait-cap-watts "${WAIT_CAP_WATTS:-0}" \
  --wait-hbm-c "${WAIT_HBM_C:-0}" \
  --out "${OUT_DIR}/sdk_verify.json" \
  2>&1 | tee "${OUT_DIR}/sdk_verify.log"

echo "[4/4] Running llama-benchy (depth=0 + deep context, --no-cache)..."
"${VENV}/bin/llama-benchy" \
  --base-url "${BASE_URL}/v1" \
  --model "${MODEL}" \
  --latency-mode generation \
  --no-cache \
  --pp 512 2048 4096 \
  --tg 128 256 \
  --depth 0 \
  --runs 3 \
  --extra-body '{"temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}' \
  --format json \
  --save-result "${OUT_DIR}/llama-benchy-depth0.json" \
  2>&1 | tee "${OUT_DIR}/llama-benchy-depth0.log"

"${VENV}/bin/llama-benchy" \
  --base-url "${BASE_URL}/v1" \
  --model "${MODEL}" \
  --latency-mode generation \
  --no-cache \
  --pp 512 \
  --tg 256 \
  --depth 4096 16384 \
  --runs 2 \
  --extra-body '{"temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}' \
  --format json \
  --save-result "${OUT_DIR}/llama-benchy-deep.json" \
  2>&1 | tee "${OUT_DIR}/llama-benchy-deep.log"

echo ""
echo "Verification complete. Raw artifacts saved under ${OUT_DIR}/"
