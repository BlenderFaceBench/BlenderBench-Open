#!/usr/bin/env bash
# Pre-pull the images Harbor needs at runtime and build the task images locally:
#   localhost/blenderfacebench/base:1.2       Ubuntu + tmux + Node + opencode + Codex CLI
#   localhost/blenderfacebench/agents:1.2     + Hermes Agent (podman run + commit)
#   localhost/blenderfacebench/blender:1.2    + Blender 5.2.1 (CPU) + bench-preview/bench-check
#   localhost/blenderfacebench/verifier:1.2   + numpy/scipy + blenderfacebench + grade.py
#
#   bash scripts/build-images.sh                  # all of them
#   bash scripts/build-images.sh blender verifier # only some
#
# Builds go through `podman build` with the host proxy passed as build args, because
# RUN steps started through the Compose provider do not inherit the host proxy.
# Registry downloads through a proxy can drop connections now and then, so pulls retry.
# Blender is the official 5.2.1 tarball (checksummed), downloaded once into .venv/cache;
# BFB_BLENDER_RUNTIME may point at a directory that already holds blender-5.2.1-linux-x64/.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"

BASE_TAG="${BFB_BASE_IMAGE:-localhost/blenderfacebench/base:1.2}"
AGENTS_TAG="${BFB_AGENTS_IMAGE:-localhost/blenderfacebench/agents:1.2}"
HERMES_VERSION="v0.21.6"
BLENDER_TAG="${BFB_BLENDER_IMAGE:-localhost/blenderfacebench/blender:1.2}"
VERIFIER_TAG="${BFB_VERIFIER_IMAGE:-localhost/blenderfacebench/verifier:1.2}"
BLENDER_DIR="blender-5.2.1-linux-x64"
BLENDER_URL="https://download.blender.org/release/Blender5.2/${BLENDER_DIR}.tar.xz"
BLENDER_SHA256="a31f524fa99a527d3d52b7f5aaa68c34e1a19d5a1c9473f79c5cc610fd5b10e9"
IMAGES="${*:-base blender verifier}"

pull() {
    local ref="$1"
    if podman image exists "${ref}"; then echo "present: ${ref}"; return 0; fi
    for attempt in 1 2 3 4 5 6; do
        if podman pull -q "${ref}" >/dev/null; then echo "pulled: ${ref}"; return 0; fi
        echo "pull failed (${attempt}/6): ${ref}" >&2
        sleep $((attempt * 3))
    done
    echo "giving up on ${ref}" >&2
    return 1
}

build() {  # tag, Containerfile directory, extra podman build args...
    local tag="$1" dir="$2"
    shift 2
    # Some installers open one file per host CPU at once; raise the build container's limit.
    podman build -q -t "${tag}" --ulimit nofile=65536:65536 \
        --build-arg "http_proxy=${http_proxy:-}" \
        --build-arg "https_proxy=${https_proxy:-}" \
        --build-arg "no_proxy=${no_proxy:-}" \
        "$@" -f "${dir}/Containerfile" "${dir}" >/dev/null
    echo "built: ${tag}"
}

blender_runtime() {  # prints a directory that contains ${BLENDER_DIR}/
    local local_dir="${BFB_BLENDER_RUNTIME:-}"
    if [[ -n "${local_dir}" && -x "${local_dir}/${BLENDER_DIR}/blender" ]]; then echo "${local_dir}"; return; fi
    local cache="${BFB_VENV}/cache/blender"
    if [[ ! -x "${cache}/${BLENDER_DIR}/blender" ]]; then
        mkdir -p "${cache}"
        echo "downloading ${BLENDER_URL}" >&2
        curl -fsSL -o "${cache}/blender.tar.xz" "${BLENDER_URL}"
        echo "${BLENDER_SHA256}  ${cache}/blender.tar.xz" | sha256sum -c --quiet -
        tar -xJf "${cache}/blender.tar.xz" -C "${cache}"
        rm -f "${cache}/blender.tar.xz"
    fi
    echo "${cache}"
}

if [[ " ${IMAGES} " == *" base "* ]]; then
    # Images Harbor's Podman backend pulls on its own: the nftables kernel probe and the
    # base of the egress-control sidecar. Read them from the installed Harbor so they
    # follow the pinned version.
    mapfile -t harbor_images < <(python - <<'PY'
from pathlib import Path
import re
import harbor.environments.docker.docker as docker
print(docker.DockerEnvironment._EGRESS_CONTROL_KERNEL_PROBE_IMAGE)
dockerfile = Path(docker.__file__).with_name("harbor-docker-egress-control-sidecar") / "Dockerfile"
print(re.search(r"^FROM\s+(\S+)", dockerfile.read_text(), re.M).group(1))
PY
)
    for ref in "${harbor_images[@]}"; do
        case "${ref}" in */*) pull "docker.io/${ref}" ;; *) pull "docker.io/library/${ref}" ;; esac
    done
    pull "$(awk '/^FROM/{print $2; exit}' "${BFB_ROOT}/images/base/Containerfile")"
    build "${BASE_TAG}" "${BFB_ROOT}/images/base"
fi

if [[ " ${IMAGES} " == *" agents "* || " ${IMAGES} " == *" base "* ]]; then
    # Hermes's installer (the one Harbor's Hermes agent runs, from the release tag) fails
    # inside `podman build` but succeeds in a running container, so install it there and
    # commit. --http-proxy=false: podman otherwise injects the host proxy variables into
    # the container and commit bakes them into the image, sending every trial's model
    # traffic to the proxy, which the agent-phase allowlist blocks. The proxy is exported
    # inside the command only. The browser and computer-use tools are skipped: the agent phase
    # has no network and no display, and Harbor runs Hermes with the hermes-cli toolset.
    base_id="$(podman image inspect --format '{{.Id}}' "${BASE_TAG}")"
    built_on="$(podman image inspect --format '{{index .Labels "bfb.base"}}' "${AGENTS_TAG}" 2>/dev/null || true)"
    if [[ "${built_on}" == "${base_id}" && -z "${BFB_REBUILD_AGENTS:-}" ]]; then
        echo "present: ${AGENTS_TAG} (built on the current base; BFB_REBUILD_AGENTS=1 forces a rebuild)"
    else
        container="bfb-hermes-build-$$"
        # --cpuset-cpus: uv sizes its bytecode-compile pool by the CPUs it sees; on a large host
        # hundreds of workers can outlive a timed-out uv and hang the install.
        podman run --name "${container}" --http-proxy=false --ulimit nofile=65536:65536 \
            --cpuset-cpus "0-$(( $(nproc) < 16 ? $(nproc) - 1 : 15 ))" "${BASE_TAG}" bash -c "
            export http_proxy='${http_proxy:-}' https_proxy='${https_proxy:-}' no_proxy='${no_proxy:-}'
            export UV_HTTP_TIMEOUT=300
            curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/${HERMES_VERSION}/scripts/install.sh \
                | bash -s -- --skip-setup --skip-browser --skip-computer-use --branch ${HERMES_VERSION} > /tmp/hermes-install.log 2>&1 \
                || { tail -40 /tmp/hermes-install.log; exit 1; }
            rm -f /tmp/hermes-install.log
            # Harbor runs Hermes with HERMES_HOME=/tmp/hermes. A data root other than the
            # install's makes Hermes download its dependencies first, which the offline
            # agent phase cannot; make both the same directory.
            ln -s /root/.hermes /tmp/hermes
            git -C /root/.hermes/hermes-agent describe --tags"
        podman commit -q --change 'CMD ["bash"]' --change 'WORKDIR /app' --change "LABEL bfb.base=${base_id}" \
            "${container}" "${AGENTS_TAG}" >/dev/null
        podman rm "${container}" >/dev/null
        echo "built: ${AGENTS_TAG} (Hermes ${HERMES_VERSION})"
    fi
fi

if [[ " ${IMAGES} " == *" blender "* ]]; then
    build "${BLENDER_TAG}" "${BFB_ROOT}/images/blender" \
        --build-arg "BASE_IMAGE=${AGENTS_TAG}" \
        --build-context "runtime=$(blender_runtime)" \
        --build-context "pkg=${BFB_ROOT}/blenderfacebench"
fi

if [[ " ${IMAGES} " == *" verifier "* ]]; then
    build "${VERIFIER_TAG}" "${BFB_ROOT}/images/verifier" \
        --build-arg "BLENDER_IMAGE=${BLENDER_TAG}" \
        --build-context "pkg=${BFB_ROOT}/blenderfacebench"
fi
