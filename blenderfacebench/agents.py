"""Harbor agents adapted to this benchmark.

terminus-2-vision: Harbor's terminus-2 plus a `view_image PATH` command, so the model can
look at the reference and at its own renders (the main harness of the paper).

Installed agents whose CLI is baked into the task image (opencode, Codex CLI, Hermes
Agent): Harbor's installed agents download and install their CLI in every trial's setup
phase. Our task image ships pinned versions instead (images/base/Containerfile), so setup
only checks that the CLI is present; nothing is downloaded and every trial runs the same
build.

Gateway keys: when BFB_GATEWAY_SECRET_FILE and BFB_GATEWAY_PROFILE are set in the
Harbor process, each trial gets its own key for the LLM gateway
(blenderfacebench.gateway), derived from the trial name. The secret stays on the host; a
container only ever sees its own trial's key, so budgets and logs are per trial.

Use with e.g. `import_path: blenderfacebench.agents:Terminus2Vision` in a job config;
env.sh puts the repository root on PYTHONPATH.
"""
from pathlib import Path
from types import SimpleNamespace
import base64
import copy
import json
import os
import shlex
import zlib

import yaml

from harbor.agents.installed.codex import Codex
from harbor.agents.installed.hermes import Hermes
from harbor.agents.installed.opencode import OpenCode
from harbor.agents.terminus_2 import Terminus2
from harbor.agents.terminus_2.terminus_2 import Terminus2Options
from harbor.environments.base import BaseEnvironment

from .gateway import trial_key


def gateway_key(logs_dir) -> str | None:
    """This trial's gateway key, or None when no gateway is configured.

    Harbor gives every agent `<job>/<trial>/agent` as logs_dir.
    """
    secret_file, profile = os.environ.get("BFB_GATEWAY_SECRET_FILE"), os.environ.get("BFB_GATEWAY_PROFILE")
    if not (secret_file and profile):
        return None
    return trial_key(Path(secret_file).read_bytes().strip(), profile, Path(logs_dir).parent.name)


class _Prebuilt:
    async def install(self, environment: BaseEnvironment) -> None:
        result = await environment.exec(command=self.get_version_command(), timeout_sec=60)
        if result.return_code != 0:
            raise RuntimeError(
                f"{self.name()} is not baked into the task image "
                f"(exit {result.return_code}): {(result.stdout or '')[-500:]}{(result.stderr or '')[-500:]}"
            )


class PrebuiltOpenCode(_Prebuilt, OpenCode):
    """opencode from the image; with a gateway, every configured provider gets the trial key."""

    def __init__(self, logs_dir, *args, **kwargs):
        super().__init__(logs_dir, *args, **kwargs)
        key = gateway_key(logs_dir)
        if key:
            # Harbor hands every trial the same kwargs dict from the job config.
            self._opencode_config = copy.deepcopy(self._opencode_config)
            for provider in (self._opencode_config.get("provider") or {}).values():
                provider.setdefault("options", {})["apiKey"] = key


class _GatewayEnvKey:
    """Agents that take their endpoint from OPENAI_API_KEY / OPENAI_BASE_URL (the variable
    names the Codex and Hermes CLIs read): the trial key and the gateway URL
    (BFB_GATEWAY_URL) go into the agent's extra_env, which Harbor resolves before the host
    environment. Hermes forwards only what it resolves this way."""

    def __init__(self, logs_dir, *args, extra_env=None, **kwargs):
        key = gateway_key(logs_dir)
        if key:
            extra_env = {**(extra_env or {}), "OPENAI_API_KEY": key}
            if os.environ.get("BFB_GATEWAY_URL"):
                extra_env["OPENAI_BASE_URL"] = os.environ["BFB_GATEWAY_URL"]
        super().__init__(logs_dir, *args, extra_env=extra_env, **kwargs)


class PrebuiltCodex(_Prebuilt, _GatewayEnvKey, Codex):
    """Codex CLI from the image (Responses API through the gateway)."""


class PrebuiltHermes(_Prebuilt, _GatewayEnvKey, Hermes):
    """Hermes Agent from the image (`openai-api` provider through the gateway).

    Harbor checks `hermes version`, which v0.21.6 no longer has; read the tag instead.

    Hermes registers `vision_analyze` only for models it knows can see. A self-served model
    is usually not in its catalog, so without the override below it routes images as text and
    hides the tool: the model never sees a picture. The config's provider must match the
    `--provider openai-api` Harbor passes, or the override is looked up under `auto`.
    """

    PROVIDER = "openai-api"

    def get_version_command(self) -> str | None:
        return 'export PATH="$HOME/.local/bin:$PATH"; command -v hermes >/dev/null && git -C ~/.hermes/hermes-agent describe --tags'

    @staticmethod
    def _build_config_yaml(model: str, max_turns: int | None = None) -> str:
        config = yaml.safe_load(Hermes._build_config_yaml(model, max_turns))
        config["provider"] = PrebuiltHermes.PROVIDER
        config.setdefault("providers", {}).setdefault(PrebuiltHermes.PROVIDER, {}).setdefault(
            "models", {})[model] = {"supports_vision": True}
        return yaml.dump(config, default_flow_style=False)


class GatewayTerminus2(Terminus2):
    """terminus-2 whose host-side LLM calls carry the trial's gateway key.

    An exhausted budget ends the session like a timeout does: Harbor only grades after
    a timeout or a non-zero exit, and would otherwise drop the trial unscored.
    """

    def __init__(self, logs_dir, *args, llm_call_kwargs=None, **kwargs):
        key = gateway_key(logs_dir)
        if key:
            llm_call_kwargs = {**(llm_call_kwargs or {}), "api_key": key}
        super().__init__(logs_dir, *args, llm_call_kwargs=llm_call_kwargs, **kwargs)

    async def run(self, *args, **kwargs):
        try:
            return await super().run(*args, **kwargs)
        except Exception as exc:
            if "benchmark budget exhausted" not in str(exc):
                raise
            self.logger.warning("gateway budget exhausted; ending the session so it is graded")


# ---------------------------------------------------------------- terminus-2 with images

VIEW_IMAGE_DIR = "/tmp/.bfb-view"
VIEW_IMAGE_BIN = "/usr/local/bin/view_image"
# Runs in the container. It only copies the file into a numbered queue; the harness, on the
# host, picks the queue up after each batch of commands.
VIEW_IMAGE_SCRIPT = f"""#!/bin/sh
# terminus-2-vision: queue images for the agent's next observation.
dir={VIEW_IMAGE_DIR}
if [ $# -eq 0 ]; then echo "usage: view_image IMAGE [IMAGE ...]" >&2; exit 2; fi
mkdir -p "$dir" || exit 1
status=0
for f in "$@"; do
    if [ ! -f "$f" ]; then echo "view_image: no such file: $f" >&2; status=1; continue; fi
    n=$(( $(ls "$dir" | grep -c '\\.img$') + 1 ))
    cp "$f" "$dir/$n.img" && printf '%s\\n' "$f" > "$dir/$n.path" && echo "[view_image #$n] $f"
done
exit $status
"""
VISION_NOTE = """

## Looking at images

This terminal cannot show images. To look at one, run `view_image PATH [PATH ...]` (PNG, JPEG, WebP or GIF); it prints `[view_image #n]` for each queued file, and the images are attached to the next terminal output you receive, at most {max_images} per turn.
"""
IMAGE_MAGIC = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"), (b"GIF8", "image/gif"))


def image_mime(data: bytes) -> str | None:
    """MIME type of a PNG, JPEG, GIF or WebP file from its first bytes; None otherwise."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return next((mime for magic, mime in IMAGE_MAGIC if data.startswith(magic)), None)


def image_complete(data: bytes, mime: str) -> bool:
    """Whether a PNG's chunks all pass their CRC (through IEND) or a JPEG ends with EOI.

    vLLM rejects the whole request when one image does not decode, and a terminus-2
    session cannot recover from that; agents do write PNGs with their own encoders.
    """
    if mime == "image/jpeg":
        return data.rstrip(b"\0").endswith(b"\xff\xd9")
    if mime != "image/png":
        return True
    at = 8
    while at + 12 <= len(data):
        length = int.from_bytes(data[at:at + 4], "big")
        kind, body = data[at + 4:at + 8], data[at + 8:at + 8 + length]
        if len(body) < length or zlib.crc32(kind + body) != int.from_bytes(data[at + 8 + length:at + 12 + length], "big"):
            return False
        if kind == b"IEND":
            return True
        at += 12 + length
    return False


def with_images(prompt: str, images: list[tuple[str, bytes]]) -> list[dict]:
    """A chat-completions user content: the prompt text, then each (mime, data) as an image part."""
    return [{"type": "text", "text": prompt}] + [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}
        for mime, data in images]


class Terminus2Vision(GatewayTerminus2):
    """terminus-2 that can look at images.

    terminus-2 only sends the model text (the tmux pane), so it cannot see the reference
    or its own renders. This adds one command to the container, `view_image PATH`, which
    queues files; after each batch of commands the harness downloads newly queued images
    and sends the next observation as text plus image parts. They then stay in the chat
    history like Codex's or opencode's tool-result images, so the gateway's image limit
    trims them the same way for every agent. Everything else (prompt template, keystroke
    JSON protocol, summarization, gateway key) is terminus-2's own.

    Context accounting: terminus-2 summarizes when its own token estimate of the chat nears
    the model's input limit. For a model whose tokenizer it does not know, that estimate
    can be well below the served prompt size (~15% for some models), so the history
    overflows the context before summarization starts, and the summary request overflows
    too, until the session times out. Each response reports the real prompt size, so the
    estimate is scaled by the latest real/estimated ratio (never below 1).
    """

    MAX_IMAGES_PER_TURN = 6          # the gateway forwards at most 6 per request anyway
    MAX_IMAGE_BYTES = 8 * 2 ** 20

    @staticmethod
    def name() -> str:
        return "terminus-2-vision"

    async def setup(self, environment: BaseEnvironment) -> None:
        await super().setup(environment)
        self._environment = environment
        result = await environment.exec(
            command=f"printf '%s' {shlex.quote(VIEW_IMAGE_SCRIPT)} > {VIEW_IMAGE_BIN} && chmod 755 {VIEW_IMAGE_BIN}",
            user="root", timeout_sec=60)
        if result.return_code != 0:
            raise RuntimeError(f"cannot install {VIEW_IMAGE_BIN}: {(result.stdout or '')[-300:]}{(result.stderr or '')[-300:]}")

    async def run(self, instruction, environment, context):
        self._images_seen, self._pending_images, self._count_scale = 0, [], 1.0
        note = VISION_NOTE.format(max_images=self.MAX_IMAGES_PER_TURN)
        return await super().run(instruction + note, environment, context)

    async def _execute_commands(self, commands, session):
        timeout_occurred, output = await super()._execute_commands(commands, session)
        if "[view_image #" in output or any("view_image" in command.keystrokes for command in commands):
            output += await self._collect_images()
        return timeout_occurred, output

    async def _collect_images(self) -> str:
        """Download images queued since the last turn; returns a note for the observation."""
        listing = await self._environment.exec(command=f"ls {VIEW_IMAGE_DIR} 2>/dev/null", timeout_sec=30)
        queued = sorted(int(name[:-4]) for name in (listing.stdout or "").split()
                        if name.endswith(".img") and name[:-4].isdigit())
        # Absolute: compose cp resolves a relative target against the task directory.
        store = (self.logs_dir / "images").resolve()
        store.mkdir(parents=True, exist_ok=True)
        attached, notes = [], []
        for n in (n for n in queued if n > self._images_seen):
            self._images_seen = n
            local = store / f"{n:03d}.img"
            await self._environment.download_file(f"{VIEW_IMAGE_DIR}/{n}.img", local)
            await self._environment.download_file(f"{VIEW_IMAGE_DIR}/{n}.path", local.with_suffix(".path"))
            source = local.with_suffix(".path").read_text().strip()
            data = local.read_bytes()
            mime = image_mime(data)
            if mime is None:
                notes.append(f"#{n} {source}: not a PNG, JPEG, WebP or GIF file, not attached")
            elif not image_complete(data, mime):
                notes.append(f"#{n} {source}: corrupt or truncated {mime.split('/')[1].upper()}, not attached")
            elif len(data) > self.MAX_IMAGE_BYTES:
                notes.append(f"#{n} {source}: larger than {self.MAX_IMAGE_BYTES >> 20} MB, not attached")
            elif len(self._pending_images) >= self.MAX_IMAGES_PER_TURN:
                notes.append(f"#{n} {source}: not attached, at most {self.MAX_IMAGES_PER_TURN} images per turn")
            else:
                local.rename(local.with_suffix("." + mime.split("/")[1]))
                self._pending_images.append((mime, data))
                attached.append(f"#{n} {source}")
        if attached:
            notes.insert(0, f"Attached image(s): {', '.join(attached)}")
        return "".join(f"\n[view_image] {note}" for note in notes)

    async def _handle_llm_interaction(self, chat, prompt, original_instruction="", session=None):
        if self._pending_images:
            prompt, self._pending_images = with_images(prompt, self._pending_images), []
        estimate = self._estimate_tokens([*chat.messages, {"role": "user", "content": prompt}])
        result = await super()._handle_llm_interaction(chat, prompt, original_instruction, session)
        usage = result[-1].usage
        if usage is not None and usage.prompt_tokens and estimate:
            self._count_scale = max(1.0, usage.prompt_tokens / estimate)
        return result

    def _count_total_tokens(self, chat) -> int:
        return int(self._estimate_tokens(chat.messages) * self._count_scale)

    def _estimate_tokens(self, messages) -> int:
        """terminus-2's token estimate; if it cannot decode an image, text plus 1,000 tokens per image."""
        try:
            return Terminus2._count_total_tokens(self, SimpleNamespace(messages=messages))
        except Exception:
            texts, images = [], 0
            for message in messages:
                content = message.get("content")
                if isinstance(content, list):
                    images += sum(part.get("type") == "image_url" for part in content)
                    content = " ".join(part.get("text", "") for part in content)
                texts.append({"role": message["role"], "content": content or ""})
            return Terminus2._count_total_tokens(self, SimpleNamespace(messages=texts)) + 1000 * images
