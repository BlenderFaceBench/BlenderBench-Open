#!/usr/bin/env bash
# The experiment design of the paper for one model, all four groups at once:
#
#   group    tasks                                  split    agents                   sessions
#   main     100 ICT                                easy     terminus-2-vision        16
#   xdomain  30 FaceScape / FLAME / MPFB            easy     terminus-2-vision         4
#   default  ICT20 (configs/ict20.txt)              default  terminus-2-vision         3
#   harness  ICT20                                  easy     codex, opencode, hermes   3 each
#
# = 32 concurrent sessions, one trial per task, 60 min wall clock, 128k context. The
# terminus-2-vision row of the harness comparison is the ICT20 slice of `main`.
#
#   MODEL=qwen3-vl-8b bash scripts/serve_vllm.sh start
#   MODEL=qwen3-vl-8b bash scripts/gateway.sh start
#   MODEL=qwen3-vl-8b TAG=v12 nohup bash scripts/run_paper.sh > jobs/paper.log 2>&1 &
#
# Needs both splits built (README: "Data and tasks"). Results: results/<MODEL>-<TAG>-<group>/.
# Running it again with the same MODEL and TAG resumes. ICT100, ICT20 and XDOMAIN override
# the task lists, e.g. for a quick end-to-end check:
#   ICT100="ict_000" ICT20="ict_002" XDOMAIN="fs_pub_122" TAG=check bash scripts/run_paper.sh
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

MODEL="${MODEL:-qwen3-vl-8b}"
TAG="${TAG:-v12}"
EASY="${EASY:-datasets/blenderfacebench-v1.2-easy}"
DEFAULT="${DEFAULT:-datasets/blenderfacebench-v1.2}"
ICT100="${ICT100:-$(printf 'ict_%03d ' $(seq 0 99))}"
ICT20="${ICT20:-$(grep -v '^#' "${BFB_ROOT}/configs/ict20.txt" | xargs)}"
XDOMAIN="${XDOMAIN:-$(ls "${BFB_ROOT}/${EASY}" | grep -E '^(fs_pub|flame|mpfb)_' | xargs)}"

log() { echo "[$(date '+%F %T')] $*"; }
cd "${BFB_ROOT}"
for d in "${EASY}" "${DEFAULT}"; do [[ -f "${d}/dataset.json" ]] || { log "missing ${d}; build the tasks first"; exit 1; }; done

pids=()
launch() {  # GROUP AGENTS DATASET TASKS CONCURRENCY
    env RUN="${MODEL}-${TAG}-$1" AGENTS="$2" DATASET="$3" TASKS="$4" CONCURRENCY="$5" PROFILE="${MODEL}" \
        bash scripts/run_eval.sh > "jobs/${MODEL}-${TAG}-$1.log" 2>&1 &
    pids+=($!)
    log "started $1: ${2} x $(wc -w <<<"$4") tasks, concurrency $5 (pid $!)"
    sleep 20
}
mkdir -p jobs
launch main    terminus-2-vision       "${EASY}"    "${ICT100}"  16
launch xdomain terminus-2-vision       "${EASY}"    "${XDOMAIN}" 4
launch default terminus-2-vision       "${DEFAULT}" "${ICT20}"   3
launch harness "codex opencode hermes" "${EASY}"    "${ICT20}"   3
for p in "${pids[@]}"; do wait "${p}" || log "pid ${p} exited $?"; done
log "all groups done; tables in results/${MODEL}-${TAG}-*/summary.md"
