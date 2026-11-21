#!/usr/bin/env bash
# One evaluation run: every agent in AGENTS on the tasks of DATASET, then the score tables.
#
#   RUN=qwen3vl8b-easy DATASET=datasets/blenderfacebench-v1.2-easy bash scripts/run_eval.sh
#   RUN=qwen3vl8b-easy AGENTS="codex opencode hermes" TASKS="ict_002 ict_005" bash scripts/run_eval.sh
#
# Expects the model server and the gateway to be up (scripts/serve_vllm.sh, scripts/gateway.sh).
# Each agent is its own Harbor job, jobs/<RUN>-<agent>, with CONCURRENCY trials at once; all
# agents run in parallel. Trials that never reached the verifier (infrastructure errors) are
# rerun once in jobs/<RUN>-<agent>-retry. Running it again with the same RUN resumes.
# Tables: results/<RUN>/ (scripts/aggregate.py). PROFILE, MAX_MODEL_LEN and
# AGENT_TIMEOUT_MULTIPLIER pass through to scripts/run_agents.sh.
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

RUN="${RUN:?set RUN=<name>}"
AGENTS="${AGENTS:-terminus-2-vision}"
CONCURRENCY="${CONCURRENCY:-8}"
DATASET="${DATASET:-datasets/blenderfacebench-v1.2-easy}"
TASKS="${TASKS:-}"
LOG_DIR="${BFB_ROOT}/jobs/${RUN}-logs"
SCRIPTS="${BFB_ROOT}/scripts"

log() { echo "[$(date '+%F %T')] $*"; }
mkdir -p "${LOG_DIR}"
cd "${BFB_ROOT}"
bash "${SCRIPTS}/gateway.sh" status >/dev/null 2>&1 || { log "the gateway is not running (scripts/gateway.sh start)"; exit 1; }

run_pass() {  # job-name suffix; the retry pass takes each agent's missing tasks
    local suffix="$1" agent tasks pids=()
    for agent in ${AGENTS}; do
        if [[ -z "${suffix}" ]]; then
            tasks="${TASKS}"
        else
            tasks="$(python "${SCRIPTS}/aggregate.py" jobs/"${RUN}-${agent}"* --dataset "${DATASET}" --missing "${agent}")"
            if [[ -n "${TASKS}" ]]; then
                tasks="$(comm -12 <(tr ' ' '\n' <<<"${tasks}" | sort) <(tr ' ' '\n' <<<"${TASKS}" | sort) | xargs)"
            fi
            [[ -z "${tasks}" ]] && { log "${agent}: nothing to retry"; continue; }
            log "${agent}: retrying $(wc -w <<<"${tasks}") tasks"
        fi
        JOB_NAME="${RUN}-${agent}${suffix}" AGENTS="${agent}" TASKS="${tasks}" DATASET="${DATASET}" \
            CONCURRENCY="${CONCURRENCY}" bash "${SCRIPTS}/run_agents.sh" > "${LOG_DIR}/${agent}${suffix}.log" 2>&1 &
        pids+=($!)
        log "${agent}${suffix}: job jobs/${RUN}-${agent}${suffix}, pid $!"
        sleep 30  # stagger the Harbor imports and the first container builds
    done
    for pid in "${pids[@]}"; do wait "${pid}" || log "pid ${pid} exited $?"; done
}

log "run ${RUN}: agents ${AGENTS}, ${CONCURRENCY} trials each, dataset ${DATASET}"
run_pass ""
run_pass "-retry"

python "${SCRIPTS}/aggregate.py" jobs/"${RUN}"-* --dataset "${DATASET}" --out "${BFB_ROOT}/results/${RUN}" \
    | tee "${LOG_DIR}/summary.md"
log "done"
