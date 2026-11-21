# Source this file in every shell that runs the benchmark:  source env.sh
# Paths are derived from this file, so it works from any working directory.

_bfb_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export BFB_ROOT="${_bfb_root}"
export BFB_VENV="${BFB_VENV:-${BFB_ROOT}/.venv}"
export BFB_SECRETS="${BFB_SECRETS:-${BFB_ROOT}/.secrets}"
unset _bfb_root

# Optional overrides (HF_HOME, HF_TOKEN, CUDA_VISIBLE_DEVICES, proxies, ...).
if [[ -f "${BFB_ROOT}/.env" ]]; then
    set -a; source "${BFB_ROOT}/.env"; set +a
fi

# Rootful Podman API socket started by scripts/podman-service.sh.
export BFB_PODMAN_SOCKET="${BFB_PODMAN_SOCKET:-/run/podman/podman.sock}"
export DOCKER_HOST="unix://${BFB_PODMAN_SOCKET}"

# Harbor drives Podman through `podman compose`, which delegates to a Compose V2
# provider (podman-compose lacks `compose ls`, which Harbor's preflight calls).
export PODMAN_COMPOSE_PROVIDER="${BFB_VENV}/bin/docker-compose"
export PODMAN_COMPOSE_WARNING_LOGS=false
export CONTAINERS_CONF_OVERRIDE="${BFB_ROOT}/configs/containers.conf"

# Job configs load our agents (blenderfacebench.agents) by import path.
case ":${PYTHONPATH:-}:" in
    *":${BFB_ROOT}:"*) ;;
    *) export PYTHONPATH="${BFB_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" ;;
esac

case ":${PATH}:" in
    *":${BFB_VENV}/bin:"*) ;;
    *) export PATH="${BFB_VENV}/bin:${PATH}" ;;
esac
