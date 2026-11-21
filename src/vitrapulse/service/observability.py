"""Emit allowlisted JSON events and correlate durable workflow stages."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from os import getenv
from time import perf_counter
from uuid import UUID

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from vitrapulse.logging import event

__all__ = ["configure_tracing", "event", "stage"]


def configure_tracing(service: str) -> None:
    endpoint = getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if not endpoint:
        return
    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": f"vitrapulse-{service}",
                "service.version": getenv("VP_IMAGE_VERSION", "local"),
            }
        ),
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)


@contextmanager
def stage(
    name: str, correlation_id: UUID, *, package: str | None = None
) -> Iterator[None]:
    started = perf_counter()
    # The durable correlation UUID supplies the same trace ID after async handoff.
    parent = trace.SpanContext(
        trace_id=correlation_id.int,
        span_id=(correlation_id.int & ((1 << 64) - 1)) or 1,
        is_remote=True,
        trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
    )
    context = trace.set_span_in_context(trace.NonRecordingSpan(parent))
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span(
        name,
        context=context,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        if package:
            span.set_attribute("vitrapulse.package", package)
        try:
            yield
        except Exception:
            span.set_status(trace.StatusCode.ERROR, "stage_failed")
            event(
                name,
                correlation_id,
                duration=perf_counter() - started,
                package=package,
                code="stage_failed",
                level=logging.WARNING,
            )
            raise
        else:
            event(
                name, correlation_id, duration=perf_counter() - started, package=package
            )
