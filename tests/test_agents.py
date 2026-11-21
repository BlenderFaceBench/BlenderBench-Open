"""Per-trial gateway keys and Hermes's config in the agent wrappers."""
import yaml

from blenderfacebench.agents import PrebuiltHermes, PrebuiltOpenCode, gateway_key
from blenderfacebench.gateway import parse_key

SECRET = b"agent-test-secret"


def test_each_trial_gets_its_own_key_from_a_shared_config(tmp_path, monkeypatch):
    secret = tmp_path / "secret"
    secret.write_bytes(SECRET)
    monkeypatch.setenv("BFB_GATEWAY_SECRET_FILE", str(secret))
    monkeypatch.setenv("BFB_GATEWAY_PROFILE", "qwen3-vl-8b")
    shared = {"provider": {"bfb": {"options": {"baseURL": "http://gw/v1", "apiKey": "set-per-trial"}}}}
    agents = []
    for trial in ("smoke-hello__a", "smoke-vision__b"):
        logs = tmp_path / "job" / trial / "agent"
        logs.mkdir(parents=True)
        agents.append(PrebuiltOpenCode(logs, model_name="bfb/Qwen/Qwen3-VL-8B-Instruct", opencode_config=shared))
    keys = [agent._opencode_config["provider"]["bfb"]["options"]["apiKey"] for agent in agents]
    assert [parse_key(SECRET, key) for key in keys] == [("qwen3-vl-8b", "smoke-hello__a"), ("qwen3-vl-8b", "smoke-vision__b")]
    assert shared["provider"]["bfb"]["options"]["apiKey"] == "set-per-trial"


def test_no_gateway_no_key(tmp_path, monkeypatch):
    monkeypatch.delenv("BFB_GATEWAY_SECRET_FILE", raising=False)
    assert gateway_key(tmp_path / "trial" / "agent") is None


def test_hermes_config_declares_the_model_vision_capable():
    config = yaml.safe_load(PrebuiltHermes._build_config_yaml("Qwen/Qwen3-VL-8B-Instruct"))
    assert config["provider"] == "openai-api"
    assert config["providers"]["openai-api"]["models"]["Qwen/Qwen3-VL-8B-Instruct"] == {"supports_vision": True}
    assert config["model"] == "Qwen/Qwen3-VL-8B-Instruct" and config["toolsets"] == ["hermes-cli"]
