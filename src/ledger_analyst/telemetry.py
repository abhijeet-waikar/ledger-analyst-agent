"""OpenTelemetry setup and the GenAI span attributes.

Traces go to the Jaeger that ledger-service's docker-compose already runs, so one trace
view shows an HTTP request hitting the ledger, and -- separately -- a question being
planned, grounded, queried and answered. That is the point of reusing it rather than
standing up a second collector.

Attribute names follow the OpenTelemetry GenAI semantic conventions (gen_ai.*) rather
than names of our own invention: the value of a convention is that an off-the-shelf
dashboard can read the spans without being taught this project's vocabulary.

When OTEL_ENABLED is false, get_tracer() returns the API's no-op tracer. The span code in
the agent loop is then unconditional and costs nothing -- no `if tracing:` branches
anywhere, and the tests run without an exporter.
"""

from __future__ import annotations

import logging
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span, Tracer

from ledger_analyst.config import Settings

logger = logging.getLogger(__name__)

_configured = False


def configure_tracing(settings: Settings) -> None:
    """Install the OTLP exporter once per process. Safe to call repeatedly."""
    global _configured
    if _configured or not settings.otel_enabled:
        return
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(
            resource=Resource.create({"service.name": settings.otel_service_name})
        )
        provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(
                    endpoint=f"{settings.otel_exporter_otlp_endpoint.rstrip('/')}/v1/traces"
                )
            )
        )
        trace.set_tracer_provider(provider)
        _configured = True
    except Exception as err:  # pragma: no cover - exporter setup is environmental
        # Tracing is observability, not function: a collector that is down must not take
        # the agent with it. Logged loudly so it is not mistaken for working.
        logger.warning("tracing disabled: could not configure the OTLP exporter: %s", err)


def get_tracer() -> Tracer:
    return trace.get_tracer("ledger_analyst")


def set_genai_request(
    span: Span, *, provider: str, model: str, operation: str, max_tokens: int
) -> None:
    span.set_attribute("gen_ai.operation.name", operation)
    # gen_ai.system is the long-standing name for the vendor; gen_ai.provider.name is the
    # newer spelling. Both are set so either generation of dashboard finds it.
    span.set_attribute("gen_ai.system", provider)
    span.set_attribute("gen_ai.provider.name", provider)
    span.set_attribute("gen_ai.request.model", model)
    span.set_attribute("gen_ai.request.max_tokens", max_tokens)


def set_genai_response(span: Span, *, model: str, usage: Any, stop_reason: str | None) -> None:
    span.set_attribute("gen_ai.response.model", model)
    span.set_attribute("gen_ai.usage.input_tokens", usage.input_tokens)
    span.set_attribute("gen_ai.usage.output_tokens", usage.output_tokens)
    if usage.cache_read_input_tokens:
        span.set_attribute("gen_ai.usage.cache_read_input_tokens", usage.cache_read_input_tokens)
    if stop_reason:
        span.set_attribute("gen_ai.response.finish_reasons", [stop_reason])
