"""terminus-2-vision: view_image queue, image attachment, prompt note (no model, no container)."""
import asyncio
import base64
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import blenderfacebench.agents as agents
from blenderfacebench.agents import VIEW_IMAGE_SCRIPT, Terminus2Vision, image_complete, image_mime, with_images
from harbor.environments.base import ExecResult
from harbor.llms.base import LLMResponse, UsageInfo


def _png():
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\0\0")) + chunk(b"IEND", b""))


PNG = _png()
JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 32 + b"\xff\xd9"


def test_image_mime_and_parts():
    assert image_mime(PNG) == "image/png" and image_mime(JPEG) == "image/jpeg"
    assert image_mime(b"RIFF\0\0\0\0WEBPVP8 ") == "image/webp" and image_mime(b"GIF89a") == "image/gif"
    assert image_mime(b"not an image") is None
    content = with_images("terminal", [("image/png", PNG)])
    assert content[0] == {"type": "text", "text": "terminal"}
    assert content[1]["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(PNG).decode()


class LocalEnvironment:
    """Runs exec in a local shell and download_file as a copy: enough for the queue."""

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        done = subprocess.run(command, shell=True, capture_output=True, text=True)
        return ExecResult(stdout=done.stdout, stderr=done.stderr, return_code=done.returncode)

    async def download_file(self, source_path, target_path):
        shutil.copy(source_path, target_path)


def test_queued_images_are_attached_to_the_next_prompt_only(tmp_path, monkeypatch):
    queue = tmp_path / "queue"
    monkeypatch.setattr(agents, "VIEW_IMAGE_DIR", str(queue))
    script = tmp_path / "view_image"
    script.write_text(VIEW_IMAGE_SCRIPT.replace("dir=/tmp/.bfb-view", f"dir={queue}"))
    script.chmod(0o755)
    (tmp_path / "a.png").write_bytes(PNG)
    (tmp_path / "b.jpg").write_bytes(JPEG)
    (tmp_path / "c.txt").write_text("text")
    out = subprocess.run([str(script), str(tmp_path / "a.png"), str(tmp_path / "missing.png"), str(tmp_path / "c.txt")],
                         capture_output=True, text=True)
    assert out.returncode == 1 and "[view_image #1]" in out.stdout and "[view_image #2]" in out.stdout
    assert "no such file" in out.stderr

    logs = tmp_path / "job" / "trial__x" / "agent"
    logs.mkdir(parents=True)
    agent = Terminus2Vision(logs, model_name="openai/Qwen/Qwen3-VL-8B-Instruct", api_base="http://127.0.0.1:9/v1")
    agent._environment, agent._images_seen, agent._pending_images = LocalEnvironment(), 0, []
    note = asyncio.run(agent._collect_images())
    assert "Attached image(s): #1" in note and "#2" in note and "not a PNG, JPEG, WebP or GIF" in note
    assert [mime for mime, _ in agent._pending_images] == ["image/png"]
    assert (logs / "images" / "001.png").read_bytes() == PNG

    sent = []

    class Chat:
        messages = []

    async def fake_parent(self, chat, prompt, original_instruction="", session=None):
        sent.append(prompt)
        return [], False, "", "", "", LLMResponse(content="{}")

    agent._count_scale = 1.0
    monkeypatch.setattr(agents.GatewayTerminus2, "_handle_llm_interaction", fake_parent)
    asyncio.run(agent._handle_llm_interaction(Chat, "terminal output"))
    asyncio.run(agent._handle_llm_interaction(Chat, "next output"))
    assert sent[0][0]["text"] == "terminal output" and sent[0][1]["type"] == "image_url"
    assert sent[1] == "next output"

    subprocess.run([str(script), str(tmp_path / "b.jpg")], check=True, capture_output=True)
    assert "Attached image(s): #3" in asyncio.run(agent._collect_images())     # only the new one
    assert [mime for mime, _ in agent._pending_images] == ["image/jpeg"]


def test_name_and_note():
    assert Terminus2Vision.name() == "terminus-2-vision"
    assert "view_image PATH" in agents.VISION_NOTE


def test_token_count_follows_the_served_prompt_size(tmp_path, monkeypatch):
    logs = tmp_path / "job" / "trial__y" / "agent"
    logs.mkdir(parents=True)
    agent = Terminus2Vision(logs, model_name="openai/Qwen/Qwen3-VL-8B-Instruct", api_base="http://127.0.0.1:9/v1")
    agent._images_seen, agent._pending_images, agent._count_scale = 0, [], 1.0

    class Chat:
        messages = [{"role": "user", "content": "word " * 1000}]

    estimate = agent._estimate_tokens(Chat.messages + [{"role": "user", "content": "terminal"}])

    async def served(self, chat, prompt, original_instruction="", session=None):
        usage = UsageInfo(prompt_tokens=int(estimate * 1.2), completion_tokens=5, cache_tokens=0, cost_usd=0.0)
        return [], False, "", "", "", LLMResponse(content="{}", usage=usage)

    monkeypatch.setattr(agents.GatewayTerminus2, "_handle_llm_interaction", served)
    base = agent._count_total_tokens(Chat)
    asyncio.run(agent._handle_llm_interaction(Chat, "terminal"))
    assert abs(agent._count_scale - 1.2) < 0.01
    assert agent._count_total_tokens(Chat) == int(base * agent._count_scale)


def test_corrupt_images_are_not_attached():
    assert image_complete(PNG, "image/png")
    assert not image_complete(PNG[:-4] + b"\xea\x24\x60\xf7", "image/png")   # bad IEND CRC, as seen in a run
    assert not image_complete(PNG[:30], "image/png")                          # truncated
    assert image_complete(JPEG, "image/jpeg") and not image_complete(JPEG[:-2], "image/jpeg")
