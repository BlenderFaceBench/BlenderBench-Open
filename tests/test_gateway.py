"""Gateway tests against an in-process fake model server (no GPU, no network)."""
import asyncio
import json

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from blenderfacebench.gateway import (Budget, Gateway, PLACEHOLDER, Profile, Usage, parse_key, shrink_output,
                                      trim_images, trial_key)

SECRET = b"test-secret"


def image(i, kind="image_url"):
    url = f"data:image/png;base64,{i:04d}"
    return {"type": kind, "image_url": {"url": url}} if kind == "image_url" else {"type": kind, "image_url": url}


def test_keys_roundtrip_and_reject_tampering():
    key = trial_key(SECRET, "qwen3-vl-8b", "ict_000__abc")
    assert parse_key(SECRET, key) == ("qwen3-vl-8b", "ict_000__abc")
    assert parse_key(SECRET, key.replace("ict_000", "ict_001")) is None
    assert parse_key(b"other", key) is None
    assert parse_key(SECRET, "EMPTY") is None


def test_trim_keeps_first_and_latest_images_chat():
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "t"}, image(0)]}]
            + [{"role": "user", "content": [image(i)]} for i in range(1, 9)]}
    assert trim_images(body, 6, 1) == (9, 3)
    parts = [m["content"][-1] for m in body["messages"]]
    assert parts[0]["type"] == "image_url"
    assert [p["text"] for p in parts[1:4]] == [PLACEHOLDER] * 3
    assert all(p["type"] == "image_url" for p in parts[4:])


def test_trim_responses_input_images():
    body = {"input": [{"role": "user", "content": [image(i, "input_image")]} for i in range(4)]}
    assert trim_images(body, 2, 1) == (4, 2)
    kinds = [item["content"][0]["type"] for item in body["input"]]
    assert kinds == ["input_image", "input_text", "input_text", "input_image"]


def test_shrink_output_on_context_overflow():
    payload = (b'{"error": {"message": "This model\'s maximum context length is 131072 tokens. However, you requested '
               b'32000 output tokens and your prompt contains at least 99073 input tokens, for a total of at least '
               b'131073 tokens."}}')
    body, entry = {"max_tokens": 32000}, {}
    assert shrink_output(body, payload, "chat/completions", entry)
    assert body["max_tokens"] == 131072 - 99073 - 256 and entry["output_cap_shrunk"] == [32000, body["max_tokens"]]
    assert not shrink_output({"max_tokens": 32000}, b'{"error": "other"}', "chat/completions", {})
    nearly_full = payload.replace(b"99073", b"130500")
    assert not shrink_output({"max_tokens": 32000}, nearly_full, "chat/completions", {})
    body = {"max_output_tokens": 32000}
    assert shrink_output(body, payload, "responses", {}) and body["max_output_tokens"] == 31743
    # vLLM's prompt count is a lower bound; a second, larger one shrinks again.
    body, entry = {"max_output_tokens": 32768}, {}
    assert shrink_output(body, payload.replace(b"99073", b"98305"), "responses", entry)
    assert shrink_output(body, payload.replace(b"99073", b"98562"), "responses", entry)
    assert entry["output_cap_shrunk"] == [32768, 32511, 32254]


def test_responses_images_get_a_detail(tmp_path):
    gateway = Gateway({"p": Profile(name="p", served_model="m", upstreams=["http://u/v1"], upstream_key=None)}, SECRET, tmp_path)
    tool_result = {"type": "function_call_output", "call_id": "c", "output": [image(1, "input_image")]}
    body = {"model": "m", "input": [{"role": "user", "content": [image(0, "input_image") | {"detail": "high"}]},
                                    tool_result]}
    body = gateway.rewrite(gateway.profiles["p"], body, "responses", Usage())
    assert body["input"][0]["content"][0]["detail"] == "high"
    assert tool_result["output"][0]["detail"] == "auto"


def test_total_token_budget_and_forced_sampling(tmp_path):
    profile = Profile(name="p", served_model="m", upstreams=["http://u/v1"], upstream_key=None, temperature=1.0,
                      top_p=0.95, top_k=20, max_output_tokens=32768, budget=Budget(max_total_tokens=100_000))
    gateway = Gateway({"p": profile}, SECRET, tmp_path)
    usage = Usage(prompt_tokens=80_000, completion_tokens=10_000)
    body = gateway.rewrite(profile, {"model": "m", "temperature": 0.2, "top_k": 1, "max_tokens": 50_000}, "chat/completions", usage)
    assert (body["temperature"], body["top_p"], body["top_k"], body["max_tokens"]) == (1.0, 0.95, 20, 10_000)
    assert usage.exhausted(profile.budget) is None
    usage.completion_tokens = 20_000
    assert usage.exhausted(profile.budget) == "total tokens 100000/100000"


def test_usage_accounting():
    usage = Usage()
    Gateway.account(usage, {"usage": {"prompt_tokens": 100, "completion_tokens": 7,
                                      "prompt_tokens_details": {"cached_tokens": 64}}}, 200)
    Gateway.account(usage, {"response": {"usage": {"input_tokens": 10, "output_tokens": 3}}}, 200)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens, usage.errors) == (110, 10, 64, 0)
    Gateway.account(usage, {"error": {"message": "x"}}, 400)
    assert usage.errors == 1


def test_trim_noop_under_limit():
    body = {"messages": [{"role": "user", "content": [image(0)]}]}
    assert trim_images(body, 6, 1) == (1, 0)
    assert trim_images({"input": "plain text"}, 6, 1) == (0, 0)


def test_stream_keepalive_for_silent_upstream(tmp_path):
    async def slow(request):
        await asyncio.sleep(1.2)                              # thinks silently before the first byte
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n')
        await response.write(b'data: {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}\n\n')
        await response.write(b"data: [DONE]\n\n")
        return response

    async def failing(request):
        await asyncio.sleep(0.6)
        return web.json_response({"error": {"message": "bad request"}}, status=400)

    async def scenario(handler, keepalive):
        app = web.Application()
        app.add_routes([web.post("/v1/chat/completions", handler)])
        upstream = TestServer(app)
        await upstream.start_server()
        profile = Profile(name="p", served_model="m", upstreams=[str(upstream.make_url("/v1"))], upstream_key=None,
                          stream_keepalive_sec=keepalive)
        gateway = Gateway({"p": profile}, SECRET, tmp_path, health_interval=3600)
        server = TestServer(gateway.app())
        await server.start_server()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(server.make_url("/v1/chat/completions"),
                                       json={"model": "m", "stream": True, "messages": []},
                                       headers={"Authorization": f"Bearer {trial_key(SECRET, 'p', 't')}"}) as r:
                    return r.status, (await r.read()).decode()
        finally:
            await server.close()
            await upstream.close()

    status, text = asyncio.run(scenario(slow, 0.25))
    assert status == 200 and text.count(": keep-alive") >= 3 and '"hi"' in text and text.rstrip().endswith("[DONE]")
    usage = json.loads((tmp_path / "p" / "t" / "usage.json").read_text())
    assert usage["prompt_tokens"] == 3 and usage["completion_tokens"] == 1
    status, text = asyncio.run(scenario(failing, 0.25))
    assert status == 200 and '"bad request"' in text          # the error arrives as an SSE event
    # Off by default: nothing is sent before the upstream answers, errors keep their status.
    status, text = asyncio.run(scenario(slow, 0))
    assert status == 200 and "keep-alive" not in text and '"hi"' in text
    assert asyncio.run(scenario(failing, 0))[0] == 400


def fake_upstream(seen):
    async def chat(request):
        body = await request.json()
        seen.append({"auth": request.headers.get("Authorization"), "body": body})
        usage = {"prompt_tokens": 100, "completion_tokens": 7}
        if body.get("max_tokens", 0) > 6000:                # pretend the prompt holds 3000 of 9000 tokens
            message = ("This model's maximum context length is 9000 tokens. However, you requested "
                       f"{body['max_tokens']} output tokens and your prompt contains at least 3000 input tokens.")
            return web.json_response({"error": {"message": message}}, status=400)
        if body.get("stream"):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for event in ({"choices": [{"delta": {"content": "he"}}]}, {"choices": [{"delta": {"content": "y"}}]},
                          {"choices": [], "usage": usage}):
                await response.write(f"data: {json.dumps(event)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response
        return web.json_response({"choices": [{"message": {"content": "hey"}}], "usage": usage})

    async def models(request):
        return web.json_response({"data": [{"id": "served/model", "max_model_len": 262144}]})

    app = web.Application()
    app.add_routes([web.post("/v1/chat/completions", chat), web.get("/v1/models", models)])
    return app


def test_gateway_end_to_end(tmp_path):
    async def scenario():
        seen = []
        upstream = TestServer(fake_upstream(seen))
        await upstream.start_server()
        dead = "http://127.0.0.1:9/v1"                      # nothing listens: failover target
        profile = Profile(name="p", served_model="served/model", aliases=["model-alias"],
                          upstreams=[dead, str(upstream.make_url("/v1"))], upstream_key="upstream-secret",
                          temperature=0.2, max_output_tokens=1000, chat_extra={"chat_template_kwargs": {"x": 1}},
                          max_images=2, keep_first_images=1, budget=Budget(max_requests=3))
        gateway = Gateway({"p": profile}, SECRET, tmp_path, health_interval=3600)
        server = TestServer(gateway.app())
        await server.start_server()
        url = server.make_url("/v1/chat/completions")
        key = trial_key(SECRET, "p", "trial_1")
        auth = {"Authorization": f"Bearer {key}"}
        gateway.healthy[dead] = True                       # pretend it was up so failover is exercised
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(url, json={"model": "x"}, headers={"Authorization": "Bearer EMPTY"}) as r:
                    assert r.status == 401
                async with client.post(url, json={"model": "some-other-model"}, headers=auth) as r:
                    assert r.status == 404 and "not available" in (await r.json())["error"]["message"]
                body = {"model": "model-alias", "temperature": 1.5, "max_tokens": 99999,
                        "messages": [{"role": "user", "content": [image(i) for i in range(4)]}]}
                async with client.post(url, json=body, headers=auth) as r:
                    assert r.status == 200 and (await r.json())["usage"]["completion_tokens"] == 7
                sent = seen[-1]
                assert sent["auth"] == "Bearer upstream-secret"
                assert sent["body"]["model"] == "served/model"
                assert sent["body"]["temperature"] == 0.2 and sent["body"]["max_tokens"] == 1000
                assert sent["body"]["chat_template_kwargs"] == {"x": 1}
                kinds = [p["type"] for p in sent["body"]["messages"][0]["content"]]
                assert kinds == ["image_url", "text", "text", "image_url"]
                assert gateway.healthy[dead] is False
                stream = {"model": "served/model", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
                async with client.post(url, json=stream, headers=auth) as r:
                    text = await r.text()
                    assert r.status == 200 and '"he"' in text and "[DONE]" in text
                assert seen[-1]["body"]["stream_options"] == {"include_usage": True}
                profile.max_output_tokens = 8000             # overflow, then a shrunk retry: 9000 - 3000 - 256
                async with client.post(url, json={**body, "model": "served/model"}, headers=auth) as r:
                    assert r.status == 200
                assert [s["body"]["max_tokens"] for s in seen[-2:]] == [8000, 5744]
                async with client.post(url, json=body, headers=auth) as r:
                    assert r.status == 429 and (await r.json())["error"]["code"] == "budget_exhausted"
                async with client.get(server.make_url("/v1/models"), headers=auth) as r:
                    models = (await r.json())["data"]
                    assert [m["id"] for m in models] == ["served/model", "model-alias"]
                    assert {m["max_model_len"] for m in models} == {262144}
        finally:
            await server.close()
            await upstream.close()
        usage = json.loads((tmp_path / "p" / "trial_1" / "usage.json").read_text())
        assert usage["requests"] == 3 and usage["completion_tokens"] == 21 and usage["prompt_tokens"] == 300
        assert usage["rejected"] == 2 and usage["images_removed"] == 4
        logged = sorted((tmp_path / "p" / "trial_1" / "requests").glob("*.json"))
        assert len(logged) == 5
        first = json.loads(logged[1].read_text())
        assert "base64" not in json.dumps(first["request"]) and first["images_removed"] == 2
        assert list((tmp_path / "p" / "trial_1" / "images").glob("*.png"))

    asyncio.run(scenario())
