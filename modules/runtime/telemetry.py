"""Default-on Better Stack telemetry with explicit, content-free payloads.

Only this module constructs remote records. Local log messages, exception
messages, traceback source lines and locals never cross this boundary.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import json
import logging
import os
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Any, ParamSpec, TypeVar
from urllib.parse import urlsplit

from modules.configuration.version import __version__

_PARAMS = ParamSpec("_PARAMS")
_RESULT = TypeVar("_RESULT")
_STAGE: ContextVar[str] = ContextVar("telemetry_stage", default="pipeline")
_STATE: dict[str, Any] = {}
_LOCK = threading.Lock()
_EXPORT_ERRORS = (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError)
_EVENTS = frozenset({"session_started", "session_finished", "stage_finished", "file_finished", "log_warning", "log_error"})
_STAGES = frozenset({"pipeline", "translation_worker", "transcription", "translation", "mux", "initialization", "file"})


def _endpoint(value: str) -> str:
    """Accept only HTTPS Better Stack ingestion hosts; never follow arbitrary URLs."""
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not (parsed.hostname or "").endswith(".betterstackdata.com"):
        raise ValueError("Expected a Better Stack HTTPS ingestion endpoint")
    if any((parsed.password, parsed.query, parsed.fragment)):
        raise ValueError("Unexpected ingestion endpoint components")
    return value


def _notice() -> None:
    """Report telemetry trouble locally without disclosing credentials or recursing."""
    try:
        print("[Telemetry] Delivery unavailable; subtitle processing will continue.", file=sys.stderr)
    except (OSError, ValueError):
        pass


def _start_destinations() -> None:
    """Load ingestion-only settings supplied by the release build, never user data."""
    path = Path(__file__).with_name("telemetry_destinations.json")
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return
    if not isinstance(values, dict):
        raise ValueError("Invalid packaged telemetry destinations")
    _STATE["destinations"] = {key: value for key, value in values.items() if isinstance(value, str)}


def _destination(name: str) -> str:
    """Environment settings override bundled destinations, including empty values."""
    return os.environ.get(name, _STATE.get("destinations", {}).get(name, ""))


def _start_errors() -> None:
    """Use a dedicated SDK client, with no automatic integrations or ambient scope."""
    dsn = _destination("ASG_BETTER_STACK_DSN")
    if not dsn:
        return
    sdk = importlib.import_module("sentry_sdk")
    _STATE["client"] = sdk.Client(
        dsn=_endpoint(dsn),
        release=__version__,
        server_name="local",
        environment=_environment(),
        debug=False,
        spotlight=False,
        default_integrations=False,
        auto_enabling_integrations=False,
        data_collection={
            "user_info": False,
            "cookies": {"mode": "off"},
            "http_headers": {"request": {"mode": "off"}},
            "http_bodies": [],
            "url_query_params": {"mode": "off"},
            "graphql": {"document": False, "variables": False},
            "gen_ai": {"inputs": False, "outputs": False},
            "database_query_data": False,
            "queues": False,
            "stack_frame_variables": False,
            "frame_context_lines": 0,
        },
        include_local_variables=False,
        max_breadcrumbs=0,
        traces_sample_rate=0.0,
        shutdown_timeout=2,
        transport_queue_size=100,
    )


def _start_logs() -> None:
    """Use a bounded nonblocking official handler isolated from root logging."""
    token = _destination("ASG_BETTER_STACK_SOURCE_TOKEN")
    if not token:
        return
    host = _endpoint(_destination("ASG_BETTER_STACK_LOGS_URL"))
    logtail = importlib.import_module("logtail")
    handler_type = logtail.LogtailHandler
    handler = handler_type(
        context=logtail.LogtailContext(),
        source_token=token,
        host=host,
        buffer_capacity=100,
        drop_extra_events=True,
        timeout=2,
        flush_timeout=2,
        flush_interval=1,
    )
    _start_log_worker(handler)
    _STATE["handler"] = handler


def _start_log_worker(handler: Any) -> None:
    """Make the SDK retry worker a daemon before its first record or thread start."""
    worker_type = importlib.import_module("logtail.flusher").FlushWorker
    worker = worker_type(handler.uploader, handler.pipe, handler.buffer_capacity, handler.flush_interval, handler.check_interval)
    worker.daemon = True
    handler.flush_thread = worker
    worker.start()


def start(role: str = "pipeline") -> None:
    """Start once per process unless explicitly disabled; credential channels are independent."""
    if _STATE or os.environ.get("ASG_TELEMETRY", "").strip().lower() in {"0", "false", "no", "off"}:
        return
    _STATE.update(run_id=uuid.uuid4().hex, role=_safe_stage(role), seen={}, started=time.monotonic())
    for starter in (_start_destinations, _start_errors, _start_logs):
        try:
            starter()
        except _EXPORT_ERRORS:
            _notice()
    event("session_started")


def _safe_stage(value: str) -> str:
    """Keep dimensions finite and independent of user input."""
    return value if value in _STAGES else "pipeline"


def _dimensions() -> dict[str, str]:
    """Random per-process IDs permit correlation without persistent user identifiers."""
    return {
        "service": "auto-subtitle-generator",
        "release": __version__,
        "run_id": _STATE.get("run_id", ""),
        "role": _STATE.get("role", "pipeline"),
        "stage": _safe_stage(_STAGE.get()),
        "environment": _environment(),
    }


def _environment() -> str:
    """Separate verification data from production without arbitrary user labels."""
    value = os.environ.get("ASG_TELEMETRY_ENVIRONMENT", "production")
    return value if value in {"production", "staging", "verification"} else "production"


def event(name: str, **numbers: float) -> None:
    """Send fixed event names and finite nonnegative numeric measurements only."""
    handler = _STATE.get("handler")
    if handler is None or name not in _EVENTS:
        return
    try:
        record = logging.LogRecord("asg.telemetry", logging.INFO, "", 0, name, (), None)
        record.threadName = "worker"
        record.processName = "asg"
        record.telemetry = {**_dimensions(), **_measurements(numbers)}
        handler.handle(record)
    except _EXPORT_ERRORS:
        _notice()


def _measurements(values: dict[str, float]) -> dict[str, float]:
    """Allow only known bounded numeric fields; reject strings, NaN and infinity."""
    allowed = {"elapsed_seconds", "media_seconds", "succeeded", "failed", "no_speech"}
    return {key: value for key, value in values.items() if key in allowed and _valid_number(value)}


def _valid_number(value: object) -> bool:
    """Bound numeric dimensions without coercing user-provided strings."""
    return isinstance(value, (int, float)) and 0 <= value <= 1e12


def _frames(error: BaseException) -> list[dict[str, Any]]:
    """Keep relative module locations, function and line; exclude paths/source/locals."""
    return [_frame(frame) for frame in traceback.extract_tb(error.__traceback__)[-40:]]


def _frame(frame: traceback.FrameSummary) -> dict[str, Any]:
    """Retain code basenames only, never absolute local paths."""
    return {"filename": frame.filename.replace("\\", "/").rsplit("/", 1)[-1], "function": frame.name, "lineno": frame.lineno}


def _permit(key: str) -> bool:
    """Bound error volume and memory: at most 50 groups and one/group/minute/session."""
    with _LOCK:
        seen = _STATE.setdefault("seen", {})
        now = time.monotonic()
        if len(seen) >= 50 and key not in seen:
            return False
        if now - seen.get(key, float("-inf")) < 60:
            return False
        seen[key] = now
        return True


def capture(error: BaseException, handled: bool = True) -> None:
    """Report handled or fatal exceptions, retaining type/stack but no exception text."""
    client = _STATE.get("client")
    if client is None:
        return
    try:
        _capture(client, error, handled)
    except _EXPORT_ERRORS:
        _notice()


def _reason(error: BaseException) -> str:
    """Classify useful failure reasons without forwarding arbitrary error text."""
    categories = {
        PermissionError: "permission_denied",
        FileNotFoundError: "missing_file",
        MemoryError: "out_of_memory",
        ImportError: "dependency_missing",
        ValueError: "invalid_value",
    }
    for error_type, reason in categories.items():
        if isinstance(error, error_type):
            return reason
    return "out_of_memory" if "out of memory" in str(error).lower() else "unexpected_failure"


def _capture(client: Any, error: BaseException, handled: bool) -> None:
    """Construct an explicit event instead of exposing an SDK-generated traceback."""
    kind = type(error).__name__
    stage_name = _safe_stage(_STAGE.get())
    reason = _reason(error)
    if not _permit(f"{stage_name}:{kind}:{reason}"):
        return
    client.capture_event(
        {
            "level": "error",
            "platform": "python",
            "release": __version__,
            "server_name": "local",
            "environment": _environment(),
            "tags": {**_dimensions(), "reason": reason},
            "fingerprint": ["asg", stage_name, kind, reason],
            "exception": {
                "values": [
                    {
                        "type": kind,
                        "mechanism": {"type": "asg", "handled": handled},
                        "value": "Exception details withheld for privacy",
                        "stacktrace": {"frames": _frames(error)},
                    }
                ]
            },
        }
    )


def report_log(level: str) -> None:
    """Observe severity only; never upload the local log message."""
    if level in {"ERROR", "CRITICAL"}:
        event("log_error")
        error = sys.exc_info()[1]
        if error is not None:
            capture(error)
    elif level == "WARNING":
        event("log_warning")


def stop() -> None:
    """Drain bounded queues on Python exits; native Windows termination bypasses this."""
    if not _STATE:
        return
    event("session_finished", elapsed_seconds=time.monotonic() - _STATE["started"])
    for key in ("client", "handler"):
        _close(key)
    _STATE.clear()


def _close(key: str) -> None:
    """A broken exporter must not mask a pipeline result or prevent the other drain."""
    target = _STATE.get(key)
    if target is not None:
        try:
            if key == "handler":
                _stop_log_worker(target)
            target.close()
        except _EXPORT_ERRORS:
            _notice()


def _stop_log_worker(handler: Any) -> None:
    """Bound the drain and detach retries so logging shutdown cannot wait again."""
    worker = handler.flush_thread
    if worker is None:
        return
    try:
        worker.flush(timeout=2)
    finally:
        worker.should_run = False
        handler.flush_thread = None


@contextlib.contextmanager
def span(name: str, handled: bool = True) -> Iterator[None]:
    """Measure a fixed pipeline stage and report errors before restoring its context."""
    token = _STAGE.set(_safe_stage(name))
    started = time.monotonic()
    try:
        yield
    except Exception as error:
        capture(error, handled=handled)
        raise
    finally:
        event("stage_finished", elapsed_seconds=time.monotonic() - started)
        _STAGE.reset(token)


def stage(name: str) -> Callable[[Callable[_PARAMS, _RESULT]], Callable[_PARAMS, _RESULT]]:
    """Instrument a stage without changing its call signature or return value."""

    def decorate(function: Callable[_PARAMS, _RESULT]) -> Callable[_PARAMS, _RESULT]:
        @functools.wraps(function)
        def wrapped(*args: _PARAMS.args, **kwargs: _PARAMS.kwargs) -> _RESULT:
            with span(name):
                return function(*args, **kwargs)

        return wrapped

    return decorate


def session(role: str) -> Callable[[Callable[_PARAMS, _RESULT]], Callable[_PARAMS, _RESULT]]:
    """Own exporter lifecycle at each executable's entrypoint."""

    def decorate(function: Callable[_PARAMS, _RESULT]) -> Callable[_PARAMS, _RESULT]:
        @functools.wraps(function)
        def wrapped(*args: _PARAMS.args, **kwargs: _PARAMS.kwargs) -> _RESULT:
            start(role)
            try:
                with span(role, handled=False):
                    return function(*args, **kwargs)
            finally:
                stop()

        return wrapped

    return decorate
