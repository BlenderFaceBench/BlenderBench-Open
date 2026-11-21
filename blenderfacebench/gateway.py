"""LLM gateway between Harbor agents and the model server (vLLM).

    python -m blenderfacebench.gateway --config configs/gateway/qwen3-vl-8b.toml

Agents get one key per trial, `bfb.<profile>.<trial>.<hmac>`, derived from a secret
that only the Harbor host holds (see blenderfacebench.agents). The gateway

* checks the key and keeps per-trial budgets (requests, prompt and completion tokens);
  over budget it answers 429 without calling the model;
* maps model aliases to the served name and rejects any other model, which also
  catches agents that route side tasks to a different model;
* enforces the profile's sampling parameters and caps the output length;
* keeps at most `max_images` images per request: the first `keep_first_images` (the
  reference, usually) and the most recent ones; older ones become a text placeholder;
* routes each trial to a fixed upstream (prefix-cache reuse) and fails over to the next
  healthy one; the upstream key never leaves the gateway;
* on vLLM's context-overflow 400, retries with the output cap lowered to what fits;
* logs every request and response under log_dir/<profile>/<trial>/, with images
  stored once by hash.

Endpoints: POST /v1/chat/completions, POST /v1/responses (both with streaming),
GET /v1/models, GET /health.
"""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import argparse
import asyncio
import base64
import copy
import hashlib
import hmac
import json
import logging
import os
import re
import time
import tomllib

import aiohttp
from aiohttp import web

log = logging.getLogger("blenderfacebench.gateway")
NAME = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
# Image part type -> text part type of the same API flavour.
IMAGE_PARTS = {"image_url": "text", "input_image": "input_text"}
PLACEHOLDER = "[image removed by the benchmark gateway: only the first and the most recent images are kept]"
HEALTH_TASK = web.AppKey("health_task", asyncio.Task)
# vLLM's 400 when prompt + requested output exceed the context window.
CONTEXT_OVERFLOW = re.compile(rb"maximum context length is (\d+) tokens.*?prompt contains at least (\d+) input tokens", re.S)
MIN_OUTPUT_TOKENS = 1024
CONTEXT_MARGIN = 256


# ---------------------------------------------------------------- trial keys

def trial_name(trial: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", trial)[:128]


def trial_key(secret: bytes, profile: str, trial: str) -> str:
    trial = trial_name(trial)
    signature = hmac.new(secret, f"{profile}.{trial}".encode(), hashlib.sha256).hexdigest()[:32]
    return f"bfb.{profile}.{trial}.{signature}"


def parse_key(secret: bytes, key: str):
    """(profile, trial) for a valid key, else None."""
    parts = key.split(".")
    if len(parts) != 4 or parts[0] != "bfb" or not (NAME.match(parts[1]) and NAME.match(parts[2])):
        return None
    return (parts[1], parts[2]) if hmac.compare_digest(trial_key(secret, parts[1], parts[2]), key) else None


# ---------------------------------------------------------------- request rewriting

def image_parts(node, found=None):
    """Image content parts in document order (chat `image_url`, responses `input_image`)."""
    found = [] if found is None else found
    if isinstance(node, dict):
        if node.get("type") in IMAGE_PARTS:
            found.append(node)
        else:
            for value in node.values():
                image_parts(value, found)
    elif isinstance(node, list):
        for value in node:
            image_parts(value, found)
    return found


def trim_images(body: dict, max_images: int | None, keep_first: int) -> tuple[int, int]:
    """Replace all but the first `keep_first` and the last images; returns (seen, removed)."""
    images = image_parts(body.get("messages", body.get("input")))
    if max_images is None or len(images) <= max_images:
        return len(images), 0
    keep_first = min(keep_first, max_images)
    removed = images[keep_first:len(images) - (max_images - keep_first)]
    for part in removed:
        kind = IMAGE_PARTS[part["type"]]
        part.clear()
        part.update(type=kind, text=PLACEHOLDER)
    return len(images), len(removed)


def shrink_output(body: dict, payload: bytes, endpoint: str, entry: dict) -> bool:
    """On a context-overflow 400, lower the output cap so prompt + output fit; True to retry."""
    match = CONTEXT_OVERFLOW.search(payload)
    if not match:
        return False
    fields = ("max_tokens", "max_completion_tokens") if endpoint == "chat/completions" else ("max_output_tokens",)
    field = next((name for name in fields if isinstance(body.get(name), int)), None)
    cap = int(match[1]) - int(match[2]) - CONTEXT_MARGIN
    if field is None or cap < MIN_OUTPUT_TOKENS or cap >= body[field]:
        return False
    entry.setdefault("output_cap_shrunk", [body[field]]).append(cap)
    body[field] = cap
    return True


def strip_images(node, store: Path | None):
    """Copy of a request/response for the log: data URLs become `<image sha256=...>`."""
    if isinstance(node, dict):
        return {key: strip_images(value, store) for key, value in node.items()}
    if isinstance(node, list):
        return [strip_images(value, store) for value in node]
    if isinstance(node, str) and node.startswith("data:") and ";base64," in node[:100]:
        header, payload = node.split(",", 1)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        if store is not None:
            extension = header[5:].split(";")[0].split("/")[-1] or "bin"
            path = store / f"{digest[:16]}.{extension}"
            if not path.exists():
                store.mkdir(parents=True, exist_ok=True)
                try:
                    path.write_bytes(base64.b64decode(payload))
                except ValueError:
                    pass
        return f"<{header[5:].split(';')[0]} sha256={digest[:16]} chars={len(payload)}>"
    return node


# ---------------------------------------------------------------- configuration and state

@dataclass
class Budget:
    max_requests: int = 0            # 0 = unlimited
    max_prompt_tokens: int = 0
    max_completion_tokens: int = 0
    max_total_tokens: int = 0        # prompt + completion


@dataclass
class Profile:
    name: str
    served_model: str
    upstreams: list[str]
    upstream_key: str
    aliases: list[str] = field(default_factory=list)
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_output_tokens: int | None = None
    limit_field: str = "max_tokens"
    chat_extra: dict = field(default_factory=dict)
    responses_extra: dict = field(default_factory=dict)
    max_images: int | None = None
    keep_first_images: int = 1
    # Streaming requests: send the headers at once and an SSE comment every this many seconds
    # until the upstream answers. A long prefill or a long silent reasoning phase can keep
    # the first chunk back for minutes, and some agent CLIs drop a stream that stays silent
    # (opencode after ~150 s). 0 sends headers only once the upstream has answered.
    stream_keepalive_sec: float = 0.0
    budget: Budget = field(default_factory=Budget)

    @property
    def models(self):
        return [self.served_model, *self.aliases]


@dataclass
class Usage:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    rejected: int = 0
    images_removed: int = 0
    errors: int = 0
    cached_tokens: int = 0

    def exhausted(self, budget: Budget) -> str | None:
        for limit, used, label in ((budget.max_requests, self.requests, "requests"),
                                   (budget.max_prompt_tokens, self.prompt_tokens, "prompt tokens"),
                                   (budget.max_completion_tokens, self.completion_tokens, "completion tokens"),
                                   (budget.max_total_tokens, self.prompt_tokens + self.completion_tokens,
                                    "total tokens")):
            if limit and used >= limit:
                return f"{label} {used}/{limit}"
        return None


def load_config(path: Path, root: Path):
    config = tomllib.loads(path.read_text())

    def resolve(value):
        value = Path(value)
        return value if value.is_absolute() else root / value

    secret = resolve(config["secret_file"]).read_bytes().strip()
    profiles = {}
    for name, raw in config["profiles"].items():
        if not NAME.match(name):
            raise ValueError(f"invalid profile name {name!r}")
        raw = dict(raw)
        key = raw.pop("upstream_key_file", None)
        key_env = raw.pop("upstream_key_env", None)
        upstream_key = (resolve(key).read_text().strip() if key else os.environ.get(key_env, "") if key_env else "")
        budget = Budget(**raw.pop("budget", {}))
        profile = Profile(name=name, upstream_key=upstream_key, budget=budget, **raw)
        if profile.max_images is not None and not 0 <= profile.keep_first_images <= profile.max_images:
            raise ValueError(f"{name}: keep_first_images must be within [0, max_images]")
        profiles[name] = profile
    return config.get("listen", "0.0.0.0:4000"), resolve(config.get("log_dir", "jobs/gateway")), secret, profiles


class Gateway:
    def __init__(self, profiles: dict[str, Profile], secret: bytes, log_dir: Path, health_interval: float = 30.0):
        self.profiles, self.secret, self.log_dir = profiles, secret, log_dir
        self.health_interval = health_interval
        self.usage: dict[tuple[str, str], Usage] = {}
        self.sequence: dict[tuple[str, str], int] = {}
        self.healthy = {url: True for profile in profiles.values() for url in profile.upstreams}
        # vLLM's max_model_len per upstream; /v1/models reports it so agents (Hermes) size
        # their context to the server instead of guessing.
        self.max_model_len: dict[str, int] = {}
        self.session: aiohttp.ClientSession | None = None

    # -- bookkeeping
    def trial_dir(self, profile: str, trial: str) -> Path:
        return self.log_dir / profile / trial

    def usage_for(self, profile: str, trial: str) -> Usage:
        key = (profile, trial)
        if key not in self.usage:
            saved = self.trial_dir(profile, trial) / "usage.json"
            self.usage[key] = Usage(**json.loads(saved.read_text())) if saved.exists() else Usage()
            self.sequence[key] = len(list((self.trial_dir(profile, trial) / "requests").glob("*.json")))
        return self.usage[key]

    def record(self, profile: str, trial: str, entry: dict):
        key = (profile, trial)
        self.sequence[key] = self.sequence.get(key, 0) + 1
        directory = self.trial_dir(profile, trial)
        (directory / "requests").mkdir(parents=True, exist_ok=True)
        entry["request"] = strip_images(entry.get("request"), directory / "images")
        entry["response"] = strip_images(entry.get("response"), None)
        (directory / "requests" / f"{self.sequence[key]:05d}.json").write_text(json.dumps(entry, indent=1) + "\n")
        (directory / "usage.json").write_text(json.dumps(asdict(self.usage[key]), indent=2) + "\n")

    def upstream_order(self, profile: Profile, trial: str) -> list[str]:
        start = int(hashlib.sha256(trial.encode()).hexdigest(), 16) % len(profile.upstreams)
        ordered = profile.upstreams[start:] + profile.upstreams[:start]
        return [url for url in ordered if self.healthy.get(url, True)] + [url for url in ordered if not self.healthy.get(url, True)]

    # -- lifecycle
    async def startup(self, app):
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=3600),
                                             connector=aiohttp.TCPConnector(limit=0), trust_env=False)
        app[HEALTH_TASK] = asyncio.create_task(self.health_loop())

    async def cleanup(self, app):
        app[HEALTH_TASK].cancel()
        await self.session.close()

    async def health_loop(self):
        while True:
            for profile in self.profiles.values():
                for url in profile.upstreams:
                    try:
                        async with self.session.get(f"{url}/models", timeout=aiohttp.ClientTimeout(total=5),
                                                    headers=self.upstream_headers(profile)) as response:
                            ok = response.status == 200
                            if ok:
                                data = (await response.json(content_type=None)).get("data") or [{}]
                                if isinstance(data[0].get("max_model_len"), int):
                                    self.max_model_len[url] = data[0]["max_model_len"]
                    except (aiohttp.ClientError, asyncio.TimeoutError):
                        ok = False
                    if ok != self.healthy.get(url):
                        log.warning("upstream %s %s", url, "up" if ok else "down")
                    self.healthy[url] = ok
            await asyncio.sleep(self.health_interval)

    @staticmethod
    def upstream_headers(profile: Profile) -> dict:
        headers = {"Content-Type": "application/json"}
        if profile.upstream_key:
            headers["Authorization"] = f"Bearer {profile.upstream_key}"
        return headers

    # -- HTTP
    def authenticate(self, request: web.Request):
        header = request.headers.get("Authorization", "")
        key = header[7:].strip() if header.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
        parsed = parse_key(self.secret, key)
        if parsed is None or parsed[0] not in self.profiles:
            raise error(401, "invalid benchmark key", "invalid_api_key")
        return self.profiles[parsed[0]], parsed[1]

    async def models(self, request):
        profile, _ = self.authenticate(request)
        now = int(time.time())
        lengths = [self.max_model_len[url] for url in profile.upstreams if url in self.max_model_len]
        extra = {"max_model_len": min(lengths)} if lengths else {}
        return web.json_response({"object": "list", "data": [
            {"id": name, "object": "model", "created": now, "owned_by": "bfb-gateway", **extra}
            for name in profile.models]})

    async def health(self, request):
        return web.json_response({"upstreams": self.healthy})

    async def chat(self, request):
        return await self.forward(request, "chat/completions")

    async def responses(self, request):
        return await self.forward(request, "responses")

    def rewrite(self, profile: Profile, body: dict, endpoint: str, usage: Usage) -> dict:
        body["model"] = profile.served_model
        chat = endpoint == "chat/completions"
        for name in ("temperature", "top_p", "top_k"):
            if getattr(profile, name) is not None:
                body[name] = getattr(profile, name)
        fields = ("max_tokens", "max_completion_tokens") if chat else ("max_output_tokens",)
        requested = [body.pop(name) for name in fields if isinstance(body.get(name), int)]
        caps = [*requested, profile.max_output_tokens]
        if profile.budget.max_completion_tokens:
            caps.append(max(1, profile.budget.max_completion_tokens - usage.completion_tokens))
        if profile.budget.max_total_tokens:
            caps.append(max(1, profile.budget.max_total_tokens - usage.prompt_tokens - usage.completion_tokens))
        caps = [cap for cap in caps if cap]
        if caps:
            body[profile.limit_field if chat else "max_output_tokens"] = min(caps)
        for key, value in (profile.chat_extra if chat else profile.responses_extra).items():
            body[key] = copy.deepcopy(value)
        if not chat:
            # vLLM requires `detail` on responses images; Hermes's tool results omit it.
            for part in image_parts(body.get("input")):
                if part.get("type") == "input_image":
                    part.setdefault("detail", "auto")
        if chat and body.get("stream"):
            body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}
        return body

    async def forward(self, request: web.Request, endpoint: str):
        profile, trial = self.authenticate(request)
        usage = self.usage_for(profile.name, trial)
        try:
            original = await request.json()
            assert isinstance(original, dict)
        except (ValueError, AssertionError):
            raise error(400, "request body must be a JSON object", "invalid_request_error")
        entry = {"time": time.time(), "endpoint": endpoint, "model_requested": original.get("model")}
        if original.get("model") not in profile.models:
            usage.rejected += 1
            entry.update(status=404, request=original, reason="model not allowed")
            self.record(profile.name, trial, entry)
            raise error(404, f"model {original.get('model')!r} is not available; use one of {profile.models}",
                        "model_not_found")
        exhausted = usage.exhausted(profile.budget)
        if exhausted:
            usage.rejected += 1
            entry.update(status=429, request=original, reason=f"budget exhausted: {exhausted}")
            self.record(profile.name, trial, entry)
            raise error(429, f"benchmark budget exhausted ({exhausted})", "budget_exhausted")

        body = self.rewrite(profile, copy.deepcopy(original), endpoint, usage)
        seen, removed = trim_images(body, profile.max_images, profile.keep_first_images)
        usage.images_removed += removed
        usage.requests += 1
        entry.update(request=body, images_seen=seen, images_removed=removed, stream=bool(body.get("stream")))
        started = time.monotonic()
        last_error = None
        early = None
        if body.get("stream") and profile.stream_keepalive_sec:
            early = await self.open_keepalive(request, profile.stream_keepalive_sec)
        for url in self.upstream_order(profile, trial):
            # vLLM reports a lower bound of the prompt length, which can grow on the next
            # try; allow two shrinks.
            shrinks = 0
            while True:
                try:
                    upstream = await self.session.post(f"{url}/{endpoint}", json=body,
                                                       headers=self.upstream_headers(profile))
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    self.healthy[url] = False
                    last_error = f"{url}: {type(exc).__name__}: {exc}"
                    break
                entry["upstream"] = url
                try:
                    if body.get("stream") and upstream.status == 200:
                        return await self.stream(request, upstream, profile, trial, usage, entry, started, early)
                    payload = await upstream.read()
                    if shrinks < 2 and upstream.status == 400 and shrink_output(body, payload, endpoint, entry):
                        shrinks += 1
                        continue
                    try:
                        data = json.loads(payload)
                    except ValueError:
                        data = payload.decode("utf-8", "replace")[:4000]
                    self.account(usage, data if isinstance(data, dict) else {}, upstream.status)
                    entry.update(status=upstream.status, response=data, latency_sec=round(time.monotonic() - started, 3))
                    self.record(profile.name, trial, entry)
                    if early:
                        data = data if isinstance(data, dict) else {"error": {"message": data}}
                        if endpoint == "responses":
                            data = {"type": "response.failed", "response": {"status": "failed", "error": data.get("error", data)}}
                        return await self.close_keepalive(early, data)
                    return web.Response(body=payload, status=upstream.status,
                                        content_type=upstream.headers.get("Content-Type", "application/json").split(";")[0])
                finally:
                    upstream.release()
        usage.errors += 1
        entry.update(status=502, error=last_error)
        self.record(profile.name, trial, entry)
        if early:
            data = {"error": {"message": f"no model server reachable ({last_error})", "type": "upstream_unavailable"}}
            if endpoint == "responses":
                data = {"type": "response.failed", "response": {"status": "failed", "error": data["error"]}}
            return await self.close_keepalive(early, data)
        raise error(502, f"no model server reachable ({last_error})", "upstream_unavailable")

    @staticmethod
    def account(usage: Usage, data: dict, status: int):
        if status >= 400:
            usage.errors += 1
        tokens = data.get("usage") or (data.get("response") or {}).get("usage") or {}
        usage.prompt_tokens += int(tokens.get("prompt_tokens") or tokens.get("input_tokens") or 0)
        usage.completion_tokens += int(tokens.get("completion_tokens") or tokens.get("output_tokens") or 0)
        details = tokens.get("prompt_tokens_details") or tokens.get("input_tokens_details") or {}
        usage.cached_tokens += int(details.get("cached_tokens") or 0)

    async def open_keepalive(self, request, interval):
        response = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await response.prepare(request)

        async def beat():
            while True:
                await asyncio.sleep(interval)
                await response.write(b": keep-alive\n\n")
        return response, asyncio.create_task(beat())

    @staticmethod
    async def stop_keepalive(early):
        response, beat = early
        beat.cancel()
        await asyncio.gather(beat, return_exceptions=True)   # a client that left ends the task
        return response

    async def close_keepalive(self, early, data):
        # The 200 headers are already out, so an upstream error travels as an SSE event.
        response = await self.stop_keepalive(early)
        try:
            await response.write(b"data: " + json.dumps(data).encode() + b"\n\n")
            await response.write_eof()
        except (ConnectionResetError, RuntimeError):
            pass
        return response

    async def stream(self, request, upstream, profile, trial, usage, entry, started, early=None):
        if early:
            response = await self.stop_keepalive(early)
        else:
            response = web.StreamResponse(status=upstream.status, headers={
                "Content-Type": upstream.headers.get("Content-Type", "text/event-stream"), "Cache-Control": "no-cache"})
            try:
                await response.prepare(request)
            except ConnectionResetError:
                # The client gave up (its own timeout) before the upstream answered; the upstream
                # call still happened, so keep a record of it.
                entry.update(status=200, response={"client_disconnected": True, "before_headers": True},
                             latency_sec=round(time.monotonic() - started, 3))
                self.record(profile.name, trial, entry)
                log.warning("%s/%s: client gone %.0f s into the request, before the response started",
                            profile.name, trial, time.monotonic() - started)
                raise
        buffer, events, accounted, disconnected = b"", [], {}, False
        try:
            async for chunk in upstream.content.iter_any():
                try:
                    await response.write(chunk)
                except (ConnectionResetError, RuntimeError):
                    disconnected = True
                    break
                buffer += chunk
                *lines, buffer = buffer.split(b"\n")
                for line in lines:
                    if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                        continue
                    try:
                        event = json.loads(line[5:])
                    except ValueError:
                        continue
                    events.append(event)
                    if event.get("usage") or (event.get("type") == "response.completed"):
                        accounted = event
        finally:
            if accounted:
                self.account(usage, accounted, 200)
            else:
                # No usage event (client went away): count streamed chunks as completion tokens.
                usage.completion_tokens += len(events)
            entry.update(status=200, response={"events": events[-50:], "event_count": len(events),
                                               "client_disconnected": disconnected,
                                               "usage_event": accounted or None},
                         latency_sec=round(time.monotonic() - started, 3))
            self.record(profile.name, trial, entry)
        if not disconnected:
            await response.write_eof()
        return response

    def app(self) -> web.Application:
        app = web.Application(client_max_size=512 * 1024 * 1024)
        app.add_routes([web.post("/v1/chat/completions", self.chat), web.post("/v1/responses", self.responses),
                        web.get("/v1/models", self.models), web.get("/health", self.health)])
        app.on_startup.append(self.startup)
        app.on_cleanup.append(self.cleanup)
        return app


ERRORS = {400: web.HTTPBadRequest, 401: web.HTTPUnauthorized, 404: web.HTTPNotFound,
          429: web.HTTPTooManyRequests, 502: web.HTTPBadGateway}


def error(status: int, message: str, code: str) -> web.HTTPException:
    """Error body in the usual chat-completions format, so client SDKs surface the message."""
    return ERRORS[status](text=json.dumps({"error": {"message": message, "type": code, "code": code}}),
                          content_type="application/json")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("BFB_ROOT", ".")),
                        help="base for relative paths in the config")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    listen, log_dir, secret, profiles = load_config(args.config, args.root.resolve())
    host, port = listen.rsplit(":", 1)
    log.info("profiles %s, logs in %s", {name: p.upstreams for name, p in profiles.items()}, log_dir)
    web.run_app(Gateway(profiles, secret, log_dir).app(), host=host, port=int(port), access_log=None)


if __name__ == "__main__":
    main()
