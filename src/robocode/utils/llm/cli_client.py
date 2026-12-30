"""Project configuration for the shared, tool-free Claude Code client."""

from __future__ import annotations

from omegaconf import DictConfig
from prpl_agent_utils import ClaudeCodeClient

from robocode.utils.backends.claude import anthropic_compatible_env, get_claude_cmd
from robocode.utils.llm.base import LLMResponse
from robocode.utils.rate_limit import wait_for_rate_limit_reset


class ClaudeCLIClient:
    """Use isolated Claude Code sessions for GenPlan and best-of-K."""

    def __init__(self, cfg: DictConfig) -> None:
        provider = anthropic_compatible_env(
            cfg.get("base_url", ""),
            cfg.get("auth_token", "ollama"),
            cfg.get("ollama_keep_alive", ""),
        )
        endpoint = None
        if provider:
            endpoint = (
                provider["ANTHROPIC_BASE_URL"],
                provider["ANTHROPIC_AUTH_TOKEN"],
            )
        self._client = ClaudeCodeClient(
            model=cfg["model"],
            command=get_claude_cmd(),
            label_first_message=True,
            endpoint=endpoint,
            request_timeout=cfg.get("request_timeout_s", 1200.0),
            max_thinking_tokens=cfg.get("max_thinking_tokens", 0),
            retry_attempts=cfg.get("retry_attempts", 3),
            retry_wait_min=cfg.get("retry_wait_min_s", 2.0),
            retry_wait_max=cfg.get("retry_wait_max_s", 30.0),
            wait_for_reset=wait_for_rate_limit_reset,
        )

    def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Translate the shared result into the approach's budget accounting."""
        reply = self._client.complete(messages)
        return LLMResponse(text=reply.text, cost_usd=reply.cost_usd)

    def close(self) -> None:
        """Remove the temporary conversation after training."""
        self._client.close()
