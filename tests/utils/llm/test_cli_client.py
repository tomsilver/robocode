"""Exercise the Robocode adapter with the real shared client and a stub CLI."""

import json
import subprocess
from pathlib import Path

import pytest
from omegaconf import DictConfig

from robocode.utils.llm.cli_client import ClaudeCLIClient


@pytest.fixture(name="calls")
def _cli_calls(monkeypatch):
    """Simulate the CLI without reading the operator's login."""
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "fake")
    monkeypatch.setenv("ROBOCODE_CLAUDE_CMD", "my-claude")
    requests = []

    def run(cmd, **kwargs):
        requests.append((cmd, kwargs))
        data = {
            "session_id": f"session-{len(requests)}",
            "result": "reply",
            "total_cost_usd": 0.03,
        }
        return subprocess.CompletedProcess(cmd, 0, json.dumps(data), "")

    monkeypatch.setattr(subprocess, "run", run)
    return requests


def test_preserves_prompt_and_config(calls):
    """Keep the initial USER prefix, model, timeout and cost semantics."""
    client = ClaudeCLIClient(DictConfig({"model": "test", "request_timeout_s": 45}))
    first = [{"role": "user", "content": "hello"}]
    reply = client.complete(first)
    assert reply.text == "reply" and reply.cost_usd == 0.03
    args, opts = calls[0]
    assert args[0] == "my-claude"
    assert args[args.index("--model") + 1] == "test"
    assert args[args.index("--max-thinking-tokens") + 1] == "0"
    assert args[args.index("--tools") + 1] == ""
    assert args[args.index("--disallowedTools") + 1] == "*"
    assert opts["input"] == "USER: hello" and opts["timeout"] == 45
    assert opts["env"]["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    client.complete(
        first
        + [
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "repair"},
        ]
    )
    args, follow = calls[1]
    assert args[args.index("--resume") + 1] == "session-1"
    assert follow["input"] == "repair" and follow["cwd"] == opts["cwd"]
    client.complete(first)
    assert "--resume" not in calls[2][0]
    assert not opts["cwd"].exists()
    client.close()
    assert not Path(calls[2][1]["env"]["HOME"]).exists()


def test_custom_server_uses_only_configured_credentials(calls):
    """A local model must never receive a Claude subscription credential."""
    client = ClaudeCLIClient(
        DictConfig(
            {
                "model": "local",
                "base_url": "http://localhost:8080",
                "auth_token": "local-only",
            }
        )
    )
    client.complete([{"role": "user", "content": "hello"}])
    client.close()
    env = calls[0][1]["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://localhost:8080"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "local-only"
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env


def test_reset_uses_robocode_wait_policy(calls, monkeypatch):
    """A free rate limit should invoke the experiment's reset handler."""
    wait = []
    monkeypatch.setattr(
        "robocode.utils.llm.cli_client.wait_for_rate_limit_reset", wait.append
    )
    success = subprocess.run

    def run(cmd, **kwargs):
        if not wait:
            data = {
                "api_error_status": 429,
                "result": "limit resets 3am",
                "total_cost_usd": 0,
            }
            return subprocess.CompletedProcess(cmd, 1, json.dumps(data), "")
        return success(cmd, check=kwargs.pop("check"), **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    client = ClaudeCLIClient(DictConfig({"model": "test"}))
    assert client.complete([{"role": "user", "content": "hello"}]).text == "reply"
    client.close()
    assert len(calls) == 1 and wait == ["limit resets 3am"]
