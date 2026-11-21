#!/usr/bin/env bash
# Run Harbor tasks with agents that reach the model only through the LLM gateway.
#
#   MODEL=qwen3-vl-8b bash scripts/serve_vllm.sh start && bash scripts/gateway.sh start
#   bash scripts/run_agents.sh                                     # smoke tasks, terminus-2-vision
#   AGENTS="terminus-2-vision codex opencode hermes" bash scripts/run_agents.sh
#   DATASET=datasets/blenderfacebench-v1.2-easy TASKS="ict_000 ict_001" bash scripts/run_agents.sh
#
# Settings (environment):
#   PROFILE       gateway profile (default: MODEL, default qwen3-vl-8b)
#   AGENTS        terminus-2-vision (default), codex, opencode, hermes, oracle
#   DATASET       a directory of Harbor tasks (default smoke/)
#   TASKS         task names to run; empty runs every task of DATASET
#   CONCURRENCY   trials at once (default 4)
#   JOB_NAME      job directory under jobs/ (default: a timestamp); the same name resumes
#   GATEWAY_URL   how containers reach the gateway (default http://<this host's IP>:4000/v1)
#   MAX_MODEL_LEN the served context (default 131072); opencode and Codex size their window from it
#   AGENT_TIMEOUT_MULTIPLIER  scales every task's agent timeout (3600 s for benchmark tasks)
#
# Every trial gets its own gateway key (blenderfacebench.agents), so budgets and request logs
# are per trial (jobs/gateway/<profile>/<trial>/). During the agent phase a container may
# reach only the gateway host. The rendered job config is written to jobs/configs/.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

host_ip() { hostname -I 2>/dev/null | awk '{print $1}'; }
GATEWAY_URL="${GATEWAY_URL:-http://$(host_ip):${BFB_GATEWAY_PORT:-4000}/v1}"
PROFILE="${PROFILE:-${MODEL:-qwen3-vl-8b}}"
AGENTS="${AGENTS:-terminus-2-vision}"
DATASET="${DATASET:-smoke}"
TASKS="${TASKS-smoke-hello smoke-vision}"
CONCURRENCY="${CONCURRENCY:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
AGENT_TIMEOUT_MULTIPLIER="${AGENT_TIMEOUT_MULTIPLIER:-1}"
# Codex checks this after a turn, and its compaction request must still fit the window with
# a full output (32768) after a turn that may add ~30k: 131072 -> 64000.
CODEX_COMPACT_LIMIT="${CODEX_COMPACT_LIMIT:-$((MAX_MODEL_LEN - 67072))}"
JOB_NAME="${JOB_NAME:-}"

export BFB_GATEWAY_SECRET_FILE="${BFB_SECRETS}/gateway_secret"
export BFB_GATEWAY_PROFILE="${PROFILE}"
export BFB_GATEWAY_URL="${GATEWAY_URL}"
# Harbor's Hermes agent forwards OPENAI_BASE_URL only from the host environment.
export OPENAI_BASE_URL="${GATEWAY_URL}"
host="$(python -c 'import sys, urllib.parse; print(urllib.parse.urlsplit(sys.argv[1]).hostname)' "${GATEWAY_URL}")"
# terminus-2 calls the gateway from this process; keep it off any HTTP proxy.
export no_proxy="${no_proxy:+${no_proxy},}${host}" NO_PROXY="${NO_PROXY:+${NO_PROXY},}${host}"
# terminus-2's client wants a key at import time; each call carries the trial key.
export OPENAI_API_KEY="${OPENAI_API_KEY:-per-trial}"

probe_key="$(bash "${BFB_ROOT}/scripts/gateway.sh" key "${PROFILE}" probe)"
MODEL_ID="$(curl -fsS --max-time 10 --noproxy '*' -H "Authorization: Bearer ${probe_key}" "${GATEWAY_URL}/models" \
    | python -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')" \
    || { echo "gateway at ${GATEWAY_URL} not reachable or profile ${PROFILE} unknown" >&2; exit 1; }

bash "${BFB_ROOT}/scripts/podman-service.sh" start >/dev/null

config="${BFB_ROOT}/jobs/configs/${JOB_NAME:-agents}-$(date +%Y%m%d-%H%M%S).yaml"
mkdir -p "$(dirname "${config}")"
GATEWAY_URL="${GATEWAY_URL}" MODEL_ID="${MODEL_ID}" HOST="${host}" AGENTS="${AGENTS}" TASKS="${TASKS}" DATASET="${DATASET}" \
CONCURRENCY="${CONCURRENCY}" JOB_NAME="${JOB_NAME}" MAX_MODEL_LEN="${MAX_MODEL_LEN}" \
AGENT_TIMEOUT_MULTIPLIER="${AGENT_TIMEOUT_MULTIPLIER}" CODEX_COMPACT_LIMIT="${CODEX_COMPACT_LIMIT}" python - "${config}" <<'PY'
import json, os, sys
url, model, host = os.environ["GATEWAY_URL"], os.environ["MODEL_ID"], os.environ["HOST"]
context = int(os.environ["MAX_MODEL_LEN"])
agents = {
    # terminus-2 (Harbor's own agent: the loop and the model calls run in this process, the
    # commands run in the container through tmux) plus a `view_image PATH` command whose
    # images reach the model with the next terminal output. The main harness of the paper.
    "terminus-2-vision": {
        "import_path": "blenderfacebench.agents:Terminus2Vision",
        "model_name": f"openai/{model}",
        "kwargs": {
            "api_base": url,
            "record_terminal_session": False,     # no asciinema in the image, no network to install it
            "model_info": {"max_tokens": context, "max_input_tokens": context - 32768, "max_output_tokens": 32768,
                           "input_cost_per_token": 0.0, "output_cost_per_token": 0.0},
        },
    },
    # Installed agents baked into the image: they run inside the container, so the gateway
    # host is the only one their agent phase may reach. The key is replaced per trial.
    "opencode": {
        "import_path": "blenderfacebench.agents:PrebuiltOpenCode",
        "model_name": f"bfb/{model}",
        "extra_allowed_hosts": [host],
        "kwargs": {"opencode_config": {"provider": {"bfb": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "BlenderFaceBench gateway",
            "options": {"baseURL": url, "apiKey": "set-per-trial"},
            "models": {model: {
                "name": model.split("/")[-1], "attachment": True, "tool_call": True, "reasoning": True,
                "modalities": {"input": ["text", "image"], "output": ["text"]},
                "limit": {"context": context, "output": 32768},
            }},
        }}}},
    },
    # Codex sends only the last path segment of the model name; the gateway aliases it. A
    # provider of its own, so it compacts long contexts locally, with the window it is told.
    "codex": {
        "import_path": "blenderfacebench.agents:PrebuiltCodex",
        "model_name": f"openai/{model.split('/')[-1]}",
        "extra_allowed_hosts": [host],
        "env": {"OPENAI_BASE_URL": url},
        "kwargs": {"web_search": "disabled",
                   "config": {"model_context_window": context,
                              "model_auto_compact_token_limit": int(os.environ["CODEX_COMPACT_LIMIT"]),
                              "model_provider": "bfb",
                              "model_providers": {"bfb": {"name": "BlenderFaceBench gateway", "base_url": url,
                                                          "env_key": "OPENAI_API_KEY", "wire_api": "responses"}}}},
    },
    "hermes": {
        "import_path": "blenderfacebench.agents:PrebuiltHermes",
        "model_name": f"openai/{model}",
        "extra_allowed_hosts": [host],
        "env": {"OPENAI_BASE_URL": url},
    },
    # Harbor's oracle: copies the task's solution/ (for benchmark tasks, the ground-truth
    # mesh as a bpy script); checks the grading chain, scores 1.0. No model involved.
    "oracle": {"name": "oracle"},
}
config = {
    "jobs_dir": "jobs",
    "n_attempts": 1,
    "orchestrator": {"type": "local", "n_concurrent_trials": int(os.environ["CONCURRENCY"])},
    "environment": {"type": "podman", "delete": True},
    "agents": [agents[name] for name in os.environ["AGENTS"].split()],
    "datasets": [{"path": os.environ["DATASET"],
                  **({"task_names": os.environ["TASKS"].split()} if os.environ["TASKS"].strip() else {})}],
    **({"job_name": os.environ["JOB_NAME"]} if os.environ["JOB_NAME"] else {}),
    **({"agent_timeout_multiplier": float(os.environ["AGENT_TIMEOUT_MULTIPLIER"])}
       if float(os.environ["AGENT_TIMEOUT_MULTIPLIER"]) != 1 else {}),
}
open(sys.argv[1], "w").write(json.dumps(config, indent=2) + "\n")
PY
echo "config: ${config}"
cd "${BFB_ROOT}"
exec harbor run -c "${config}"
