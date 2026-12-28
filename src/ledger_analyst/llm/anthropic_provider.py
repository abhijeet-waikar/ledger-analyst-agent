"""Anthropic implementation of LlmProvider.

Three details here are not obvious and each one is a 400 or a wrong number if you get it
wrong on the current models:

  1. No `temperature`. Claude Sonnet 5.5 and Claude Haiku 5.5 reject a non-default
     sampling parameter outright. Determinism comes from the output schema and low
     effort, not from temperature 0.
  2. No forced tool use. `tool_choice: {"type": "tool", ...}` -- the old way to make a
     model return a fixed JSON shape -- returns a 400 on these models. Native structured
     output (`output_config.format`) is the replacement, and it is better anyway: the
     first text block is guaranteed to be valid JSON against the schema.
  3. Thinking is on by default and spends from `max_tokens`. A tight max_tokens that was
     fine on an older model truncates the answer here, so the budget is generous and
     `effort` is the dial we actually turn.

The system prompt is marked for caching. It carries the whole semantic layer and is
identical across every question, so it is the one obvious cache win -- and because
`usage.cache_read_input_tokens` is reported, the evals can show whether it actually hit
rather than assuming it did.
"""

from __future__ import annotations

import json
import time
from typing import Any

from ledger_analyst.config import Settings
from ledger_analyst.llm.base import (
    ChatMessage,
    LlmError,
    LlmRefusal,
    LlmResponse,
    LlmUsage,
    MissingCredentialsError,
)


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        self.model = settings.model
        if client is not None:
            self._client = client
            return
        try:
            import anthropic
        except ImportError as err:  # pragma: no cover - dependency is declared
            raise LlmError("the anthropic package is not installed") from err
        key = settings.anthropic_api_key
        if key is None or not key.get_secret_value():
            # The SDK can also pick up an `ant auth login` profile, but this project is
            # run from a .env, so an absent key is almost always a setup mistake worth
            # naming rather than a credential chain to probe.
            raise MissingCredentialsError(
                "ANTHROPIC_API_KEY is not set. Put it in .env (see .env.example), or set "
                "LLM_PROVIDER=openai to use the OpenAI provider instead."
            )
        self._client = anthropic.Anthropic(api_key=key.get_secret_value())

    def complete(
        self,
        *,
        system: str,
        messages: list[ChatMessage],
        schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        max_tokens: int | None = None,
    ) -> LlmResponse:
        output_config: dict[str, Any] = {"effort": self._settings.effort}
        if schema is not None:
            # Native structured output: the response's first text block is valid JSON
            # against this schema. No forced tool call, no parsing a fenced code block.
            output_config["format"] = {"type": "json_schema", "schema": schema}

        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self._settings.max_output_tokens,
            # A list of blocks rather than a bare string so the prompt can be cached.
            "system": [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "output_config": output_config,
        }

        started = time.perf_counter()
        try:
            response = self._client.messages.create(**request)
        except Exception as err:  # SDK raises a family of typed errors; all are fatal here
            raise LlmError(f"Anthropic request failed: {err}") from err
        duration_ms = (time.perf_counter() - started) * 1000

        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LlmRefusal(
                f"the model declined this request (category: {category or 'unspecified'})"
            )

        text = "".join(
            block.text
            for block in getattr(response, "content", [])
            if getattr(block, "type", None) == "text"
        )
        if stop_reason == "max_tokens" and schema is not None:
            # Truncated JSON is not recoverable, and the generic parse error below would
            # hide the real cause.
            raise LlmError(
                "the response hit max_tokens before completing its JSON; "
                "raise MAX_OUTPUT_TOKENS or lower EFFORT"
            )

        return LlmResponse(
            text=text,
            data=_parse_json(text) if schema is not None else None,
            usage=_usage_of(response),
            model=getattr(response, "model", self.model) or self.model,
            stop_reason=stop_reason,
            raw={"duration_ms": duration_ms},
        )


def _usage_of(response: Any) -> LlmUsage:
    usage = getattr(response, "usage", None)
    if usage is None:  # pragma: no cover - the API always reports usage
        return LlmUsage()
    return LlmUsage(
        input_tokens=getattr(usage, "input_tokens", 0) or 0,
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        cache_write_input_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
    )


def _parse_json(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as err:
        raise LlmError(f"expected JSON but could not parse the response: {err}") from err
    if not isinstance(parsed, dict):
        raise LlmError(f"expected a JSON object, got {type(parsed).__name__}")
    return parsed
