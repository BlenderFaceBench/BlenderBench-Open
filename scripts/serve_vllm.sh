#!/usr/bin/env bash
# Serve a model with vLLM on this host for the gateway.
#
#   MODEL=qwen3-vl-8b bash scripts/serve_vllm.sh start     # default preset, 1 GPU
#   MODEL=qwen38-27b GPUS=0,1,2,3,4,5,6,7 bash scripts/serve_vllm.sh start
#   bash scripts/serve_vllm.sh status|stop|logs
#
# The server listens on PORT (default 8000) and requires an API key that only the gateway
# holds (.secrets/vllm_api_key, created on first use), so agent containers cannot bypass
# the gateway even when they can reach this host. vLLM itself is not part of the pinned
# toolchain: put it on PATH or set VLLM=/path/to/bin/vllm. Weights are read from (or
# downloaded into) the Hugging Face cache, HF_HOME.
#
# Presets (MODEL): the served name is the Hugging Face repo id; MODEL_PATH overrides the
# weights location (e.g. a local snapshot) without changing the served name.
#   qwen3-vl-8b         Qwen/Qwen3-VL-8B-Instruct              TP 1
#   qwen38-27b          Qwen/Qwen3.8-27B                       TP 8   (paper)
#   glm53-flash         zai-org/GLM-5.3-Flash                  TP 8   (paper)
#   deepseek-v41-flash  deepseek-ai/DeepSeek-V4.1-Flash-1017   TP 8   (paper)
# TP defaults to the number of GPUS. MAX_MODEL_LEN defaults to 131072 (the paper's context).
# EXTRA_ARGS is appended to `vllm serve`.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

MODEL="${MODEL:-qwen3-vl-8b}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
VLLM="${VLLM:-vllm}"
READY_TIMEOUT="${READY_TIMEOUT:-3600}"
KEY_FILE="${BFB_SECRETS}/vllm_api_key"
RUN_DIR="${BFB_ROOT}/jobs/vllm"
LOG="${RUN_DIR}/vllm-${PORT}.log"
PID_FILE="${RUN_DIR}/vllm-${PORT}.pid"
# vLLM rejects a request whose images exceed this; the gateway forwards at most 6.
IMAGE_LIMIT="${IMAGE_LIMIT:-16}"

case "${MODEL}" in
    qwen3-vl-8b)
        SERVED=Qwen/Qwen3-VL-8B-Instruct; DEFAULT_GPUS=0
        MODEL_ARGS=(--enable-auto-tool-choice --tool-call-parser hermes) ;;
    qwen38-27b)
        SERVED=Qwen/Qwen3.8-27B; DEFAULT_GPUS=0,1,2,3,4,5,6,7
        MODEL_ARGS=(--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
                    --mm-encoder-tp-mode data) ;;
    glm53-flash)
        SERVED=zai-org/GLM-5.3-Flash; DEFAULT_GPUS=0,1,2,3,4,5,6,7
        MODEL_ARGS=(--enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47) ;;
    deepseek-v41-flash)
        SERVED=deepseek-ai/DeepSeek-V4.1-Flash-1017; DEFAULT_GPUS=0,1,2,3,4,5,6,7
        MODEL_ARGS=(--enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41) ;;
    *) echo "unknown MODEL=${MODEL}; see the presets at the top of $0" >&2; exit 2 ;;
esac
GPUS="${GPUS:-${DEFAULT_GPUS}}"
TP="${TP:-$(awk -F, '{print NF}' <<<"${GPUS}")}"
MODEL_PATH="${MODEL_PATH:-${SERVED}}"

log() { echo "[serve_vllm] $*"; }

api_key() {
    if [[ ! -s "${KEY_FILE}" ]]; then
        mkdir -p "$(dirname "${KEY_FILE}")"
        (umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > "${KEY_FILE}")
    fi
    cat "${KEY_FILE}"
}

served() {  # the model id the server on PORT reports, or nothing
    curl -fsS --max-time 5 --noproxy '*' -H "Authorization: Bearer $(api_key)" "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null \
        | python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true
}

running() { [[ -s "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; }

case "${1:-status}" in
    start)
        if [[ "$(served)" == "${SERVED}" ]]; then log "already serving ${SERVED} on :${PORT}"; exit 0; fi
        running && { log "a server on :${PORT} is still starting (pid $(cat "${PID_FILE}")); see ${LOG}"; exit 1; }
        command -v "${VLLM}" >/dev/null || { echo "vllm not found; put it on PATH or set VLLM=" >&2; exit 1; }
        mkdir -p "${RUN_DIR}"
        log "starting ${SERVED} (${MODEL_PATH}) on :${PORT}, GPUs ${GPUS}, TP ${TP}, context ${MAX_MODEL_LEN}"
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES="${GPUS}" VLLM_API_KEY="$(api_key)" VLLM_ENGINE_READY_TIMEOUT_S="${READY_TIMEOUT}" \
            setsid nohup "${VLLM}" serve "${MODEL_PATH}" \
                --served-model-name "${SERVED}" --host 0.0.0.0 --port "${PORT}" \
                --tensor-parallel-size "${TP}" --max-model-len "${MAX_MODEL_LEN}" \
                --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}" \
                --limit-mm-per-prompt "{\"image\":${IMAGE_LIMIT}}" \
                "${MODEL_ARGS[@]}" ${EXTRA_ARGS:-} > "${LOG}" 2>&1 < /dev/null &
        echo $! > "${PID_FILE}"
        deadline=$((SECONDS + READY_TIMEOUT))
        until [[ "$(served)" == "${SERVED}" ]]; do
            running || { log "vLLM exited; see ${LOG}"; tail -n 20 "${LOG}" >&2; exit 1; }
            ((SECONDS < deadline)) || { log "not ready after ${READY_TIMEOUT} s; see ${LOG}"; exit 1; }
            sleep 10
        done
        log "ready: ${SERVED} on http://127.0.0.1:${PORT}/v1 (log ${LOG})"
        ;;
    stop)
        if running; then
            pid="$(cat "${PID_FILE}")"
            kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
            for _ in $(seq 1 30); do kill -0 "${pid}" 2>/dev/null || break; sleep 1; done
            kill -KILL -- "-${pid}" 2>/dev/null || true
        fi
        rm -f "${PID_FILE}"
        log "stopped :${PORT}"
        ;;
    status)
        current="$(served)"
        if [[ -n "${current}" ]]; then echo "serving ${current} on :${PORT}"; else echo "not serving on :${PORT}"; exit 1; fi
        ;;
    logs)
        tail -n "${LINES:-50}" "${LOG}"
        ;;
    *)
        echo "usage: MODEL=<preset> $0 start|stop|status|logs" >&2
        exit 2
        ;;
esac
