"""`make models` -- ask the configured provider which models the key can use.

Exists because this project refuses to guess a model id or a price. Run it, pick a model,
then put it and its per-million-token prices in .env. The call itself lists metadata and
generates no tokens, so it costs nothing.
"""

from __future__ import annotations

import sys

from ledger_analyst.config import load_settings


def main() -> int:
    settings = load_settings()
    print(f"provider: {settings.llm_provider}")

    if settings.llm_provider == "openai":
        if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value():
            print("OPENAI_API_KEY is not set in .env", file=sys.stderr)
            return 2
        from openai import OpenAI

        openai_client = OpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
        )
        for model in sorted(openai_client.models.list().data, key=lambda m: m.id):
            print(f"  {model.id}")
        print(
            "\nSet OPENAI_MODEL, PRICE_INPUT_PER_MTOK and PRICE_OUTPUT_PER_MTOK in .env.\n"
            "Take the prices from the provider's pricing page: this project reports cost "
            "as unknown rather than guessing, so the eval report stays honest."
        )
        return 0

    if settings.anthropic_api_key is None or not settings.anthropic_api_key.get_secret_value():
        print("ANTHROPIC_API_KEY is not set in .env", file=sys.stderr)
        return 2
    import anthropic

    anthropic_client = anthropic.Anthropic(api_key=settings.anthropic_api_key.get_secret_value())
    # A distinct name from the OpenAI loop above: the two SDKs' model objects are
    # different types, and reusing one variable makes the function untypeable.
    for claude_model in anthropic_client.models.list():
        print(f"  {claude_model.id}  ({getattr(claude_model, 'display_name', '')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
