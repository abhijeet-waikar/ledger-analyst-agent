"""OpenAI implementation of LlmProvider.

Written against the OpenAI SDK, deliberately with no Anthropic concepts leaking in: the
normalisation to our own LlmUsage/LlmResponse happens here, which is the entire reason the
seam exists.

Structured output uses `response_format` with a json_schema in strict mode, which is the
OpenAI equivalent of Anthropic's `output_config.format`. Strict mode requires every
property to be listed in `required` and `additionalProperties: false` -- the schemas in
prompts.py satisfy both, so the same schema object serves both vendors unchanged.

The model id and its prices are required configuration. That is a deliberate refusal to
guess: an invented model id fails at request time with a confusing error, and invented
prices put a fabricated dollar figure in the eval report.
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


class OpenAIProvider:
    name = "openai"

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        if not settings.openai_model:
            raise LlmError(
                "OPENAI_MODEL is not set. This project does not guess a model id: set it "
                "in .env, along with PRICE_INPUT_PER_MTOK and PRICE_OUTPUT_PER_MTOK from "
                "the pricing page, so the cost figures in evals/report.md are real. "
                "`make models` lists the models your key can use."
            )
        self.model = settings.openai_model
        if client is not None:
            self._client = client
            return
        try:
            from openai import OpenAI
        except ImportError as err:  # pragma: no cover - dependency is declared
            raise LlmError("the openai package is not installed") from err
        key = settings.openai_api_key
        if key is None or not key.get_secret_value():
            raise MissingCredentialsError(
                "OPENAI_API_KEY is not set. Put it in .env (see .env.example), or set "
                "LLM_PROVIDER=anthropic to use the Anthropic provider instead."
            )
        # base_url=None means the default endpoint, so no conditional is needed.
        self._client = OpenAI(api_key=key.get_secret_value(), base_url=settings.openai_base_url)

    def complete(
        self,
        *,
        system: str,
        messages: list[ChatMessage],
        schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        max_tokens: int | None = None,
    ) -> LlmResponse:
        request: dict[str, Any] = {
            "model": self.model,
            # The system prompt is the first message rather than a separate field. OpenAI
            # caches long stable prefixes automatically, so there is no cache_control to
            # set -- the cached count comes back in usage and the evals report it.
            "messages": [
                {"role": "system", "content": system},
                *({"role": m.role, "content": m.content} for m in messages),
            ],
            "max_completion_tokens": max_tokens or self._settings.max_output_tokens,
        }
        # NOTE: the EFFORT setting is not sent here. It maps to Anthropic's
        # output_config.effort; the equivalent OpenAI parameter exists only on some
        # models and is named differently, and sending an unsupported parameter is a
        # request error. So effort is an Anthropic-only dial for now, and the eval report
        # must say so rather than implying both vendors were tuned the same way.
        if schema is not None:
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            }

        started = time.perf_counter()
        try:
            response = self._client.chat.completions.create(**request)
        except Exception as err:
            raise LlmError(f"OpenAI request failed: {err}") from err
        duration_ms = (time.perf_counter() - started) * 1000

        choices = getattr(response, "choices", None) or []
        if not choices:
            raise LlmError("OpenAI returned no choices")
        choice = choices[0]
        message = choice.message
        finish_reason = getattr(choice, "finish_reason", None)

        refusal = getattr(message, "refusal", None)
        if refusal:
            raise LlmRefusal(f"the model declined this request: {refusal}")
        if finish_reason == "length" and schema is not None:
            raise LlmError(
                "the response hit the token limit before completing its JSON; "
                "raise MAX_OUTPUT_TOKENS"
            )

        text = message.content or ""
        return LlmResponse(
            text=text,
            data=_parse_json(text) if schema is not None else None,
            usage=_usage_of(response),
            model=getattr(response, "model", self.model) or self.model,
            stop_reason=finish_reason,
            raw={"duration_ms": duration_ms},
        )


def _usage_of(response: Any) -> LlmUsage:
    usage = getattr(response, "usage", None)
    if usage is None:  # pragma: no cover
        return LlmUsage()
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    details = getattr(usage, "prompt_tokens_details", None)
    cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
    return LlmUsage(
        # prompt_tokens INCLUDES cached tokens, so the uncached remainder is the
        # difference. Reporting both as input would double-count and overstate cost.
        input_tokens=max(prompt_tokens - cached, 0),
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        cache_read_input_tokens=cached,
        # OpenAI does not bill separately for writing to its cache.
        cache_write_input_tokens=0,
    )


def _parse_json(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as err:
        raise LlmError(f"expected JSON but could not parse the response: {err}") from err
    if not isinstance(parsed, dict):
        raise LlmError(f"expected a JSON object, got {type(parsed).__name__}")
    return parsed
