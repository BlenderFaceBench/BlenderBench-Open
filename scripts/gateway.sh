#!/usr/bin/env bash
# Start/stop the LLM gateway (blenderfacebench.gateway) on this host.
#
#   bash scripts/gateway.sh start [CONFIG]      # default configs/gateway/${MODEL:-qwen3-vl-8b}.toml
#   bash scripts/gateway.sh stop|status
#   bash scripts/gateway.sh key PROFILE TRIAL   # print a trial key (for manual tests)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

CONFIG="${2:-${BFB_ROOT}/configs/gateway/${MODEL:-qwen3-vl-8b}.toml}"
SECRET="${BFB_SECRETS}/gateway_secret"
LOG="${BFB_GATEWAY_LOG:-/tmp/bfb-gateway.log}"
PORT="${BFB_GATEWAY_PORT:-4000}"

secret() {
    if [[ ! -s "${SECRET}" ]]; then
        mkdir -p "$(dirname "${SECRET}")"
        (umask 077; python -c 'import secrets; print(secrets.token_hex(32))' > "${SECRET}")
    fi
}

alive() { curl -fsS --max-time 3 --noproxy '*' "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; }

case "${1:-status}" in
    start)
        if alive; then echo "gateway already running on :${PORT}"; exit 0; fi
        secret
        cd "${BFB_ROOT}"
        setsid nohup python -m blenderfacebench.gateway --config "${CONFIG}" --root "${BFB_ROOT}" >"${LOG}" 2>&1 </dev/null &
        for _ in $(seq 1 120); do alive && break; sleep 1; done
        alive || { echo "gateway did not start; see ${LOG}" >&2; exit 1; }
        echo "gateway on :${PORT} (config ${CONFIG}, log ${LOG})"
        ;;
    stop)
        pkill -f "python -m blenderfacebench.gateway" 2>/dev/null || true
        echo "gateway stopped"
        ;;
    status)
        if alive; then curl -fsS --noproxy '*' "http://127.0.0.1:${PORT}/health"; echo; else echo "not running"; exit 1; fi
        ;;
    key)
        secret
        python -c 'import sys; from pathlib import Path; from blenderfacebench.gateway import trial_key
print(trial_key(Path(sys.argv[1]).read_bytes().strip(), sys.argv[2], sys.argv[3]))' "${SECRET}" "$2" "$3"
        ;;
    *)
        echo "usage: $0 start [CONFIG] | stop | status | key PROFILE TRIAL" >&2
        exit 2
        ;;
esac
