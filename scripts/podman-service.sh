#!/usr/bin/env bash
# Manage the rootful Podman API socket that Harbor's Compose provider talks to.
#
#   bash scripts/podman-service.sh start|stop|status
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

LOG="${BFB_PODMAN_SERVICE_LOG:-/tmp/bfb-podman-service.log}"
PATTERN="podman system service --time=0 unix://${BFB_PODMAN_SOCKET}"

alive() {
    [[ -S "${BFB_PODMAN_SOCKET}" ]] &&
        curl -fsS --max-time 3 --unix-socket "${BFB_PODMAN_SOCKET}" http://d/_ping >/dev/null 2>&1
}

case "${1:-status}" in
    start)
        if alive; then echo "podman API already serving at ${BFB_PODMAN_SOCKET}"; exit 0; fi
        mkdir -p "$(dirname "${BFB_PODMAN_SOCKET}")"
        rm -f "${BFB_PODMAN_SOCKET}"
        setsid nohup podman system service --time=0 "unix://${BFB_PODMAN_SOCKET}" >"${LOG}" 2>&1 </dev/null &
        for _ in $(seq 1 50); do alive && break; sleep 0.2; done
        alive || { echo "podman API did not come up; see ${LOG}" >&2; exit 1; }
        echo "podman API serving at ${BFB_PODMAN_SOCKET} (log ${LOG})"
        ;;
    stop)
        pkill -f "${PATTERN}" 2>/dev/null || true
        rm -f "${BFB_PODMAN_SOCKET}"
        echo "podman API stopped"
        ;;
    status)
        if alive; then echo "running: ${BFB_PODMAN_SOCKET}"; else echo "not running"; exit 1; fi
        ;;
    *)
        echo "usage: $0 start|stop|status" >&2
        exit 2
        ;;
esac
