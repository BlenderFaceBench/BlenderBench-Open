#!/usr/bin/env bash
# From-zero setup on a Linux x86_64 host with root and Podman:
#
#   bash scripts/setup.sh
#
# Creates .venv/ with the pinned toolchain (Harbor 0.24.0 and its locked dependencies),
# adds a checksummed Compose V2 binary, starts the Podman API socket and builds the
# container images. Safe to re-run.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

PYTHON_VERSION="${BFB_PYTHON_VERSION:-3.12}"
COMPOSE_VERSION="v2.40.3"
COMPOSE_SHA256="dba9d98e1ba5bfe11d88c99b9bd32fc4a0624a30fafe68eea34d61a3e42fd372"

log() { echo "[setup] $*"; }

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo "Linux x86_64 only" >&2; exit 1; }
command -v podman >/dev/null || {
    echo "Podman is required (RHEL-like: dnf install -y podman fuse-overlayfs slirp4netns;" \
         "Debian/Ubuntu: apt-get install -y podman)" >&2
    exit 1
}

# uv provides the interpreter and the locked install.
UV="$(command -v uv || true)"
if [[ -z "${UV}" ]]; then
    log "installing uv to ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
    UV="${HOME}/.local/bin/uv"
fi
log "uv: $("${UV}" --version)"

if [[ ! -x "${BFB_VENV}/bin/python" ]]; then
    log "creating ${BFB_VENV} (Python ${PYTHON_VERSION})"
    "${UV}" venv --quiet --python "${PYTHON_VERSION}" "${BFB_VENV}"
fi
log "syncing requirements.lock"
VIRTUAL_ENV="${BFB_VENV}" "${UV}" pip sync --quiet --require-hashes "${BFB_ROOT}/requirements.lock"

compose="${BFB_VENV}/bin/docker-compose"
if [[ ! -x "${compose}" ]] || ! echo "${COMPOSE_SHA256}  ${compose}" | sha256sum -c --quiet - 2>/dev/null; then
    log "downloading docker-compose ${COMPOSE_VERSION}"
    tmp="$(mktemp)"
    curl -fsSL -o "${tmp}" \
        "https://github.com/docker/compose/releases/download/${COMPOSE_VERSION}/docker-compose-linux-x86_64"
    echo "${COMPOSE_SHA256}  ${tmp}" | sha256sum -c --quiet -
    install -m 0755 "${tmp}" "${compose}"
    rm -f "${tmp}"
fi

bash "${BFB_ROOT}/scripts/podman-service.sh" start
podman compose version >/dev/null 2>&1 || { echo "podman compose cannot reach ${PODMAN_COMPOSE_PROVIDER}" >&2; exit 1; }

bash "${BFB_ROOT}/scripts/build-images.sh"

log "harbor $(harbor --version), $(podman --version), compose $("${compose}" version --short)"
log "done; run 'source env.sh' in new shells"
