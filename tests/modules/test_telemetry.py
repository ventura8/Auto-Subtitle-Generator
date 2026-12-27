"""Telemetry payload privacy, bounded export and executable lifecycle contracts."""

import json
import logging
import os
import subprocess
import sys
import textwrap
import unittest
from unittest.mock import MagicMock, patch

from modules.runtime import telemetry


class TelemetryTests(unittest.TestCase):
    """Use isolated fake exporters; tests never send data to the network."""

    def setUp(self):
        telemetry._STATE.clear()
        # Child interpreters need SYSTEMROOT on Windows: without it Winsock cannot load.
        system = {name: os.environ[name] for name in ("SYSTEMROOT",) if name in os.environ}
        self.environment = patch.dict(os.environ, system, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.addCleanup(telemetry._STATE.clear)

    def enable(self):
        """Install fake transports without starting threads or importing SDKs."""
        telemetry._STATE.update(client=MagicMock(), handler=MagicMock(), started=0, seen={})

    def test_disabled_does_not_import_or_send(self):
        for value in ("0", "false", "no", "off", " FALSE ", "OFF"):
            with self.subTest(value=value), patch.dict(os.environ, ASG_TELEMETRY=value):
                self._verify_disabled()

    def _verify_disabled(self):
        with patch.object(telemetry.importlib, "import_module") as importer:
            telemetry.start()
            telemetry.event("session_started")
            telemetry.capture(ValueError("private"))
            telemetry.stop()
        importer.assert_not_called()
        self.assertEqual(telemetry._STATE, {})

    def test_default_starts_exporters_without_enable_flag(self):
        with patch.object(telemetry, "_start_errors") as errors, patch.object(telemetry, "_start_logs") as logs:
            telemetry.start()
        errors.assert_called_once()
        logs.assert_called_once()
        self.assertEqual(len(telemetry._STATE["run_id"]), 32)

    def test_start_independent_exporters_and_idempotence(self):
        os.environ["ASG_TELEMETRY"] = "true"
        with patch.object(telemetry, "_start_errors", side_effect=ValueError("secret")), patch.object(telemetry, "_start_logs") as logs:
            telemetry.start()
            telemetry.start()
        logs.assert_called_once()
        self.assertEqual(len(telemetry._STATE["run_id"]), 32)

    def test_no_credentials_starts_no_exporters(self):
        telemetry.start()
        self.assertNotIn("client", telemetry._STATE)
        self.assertNotIn("handler", telemetry._STATE)
        telemetry.stop()

    def test_packaged_destinations_and_environment_overrides(self):
        settings = {"ASG_BETTER_STACK_DSN": "https://public@x.betterstackdata.com/1", "invalid": 12}
        with patch.object(telemetry.Path, "read_text", return_value=json.dumps(settings)):
            telemetry._start_destinations()
        self.assertEqual(telemetry._destination("ASG_BETTER_STACK_DSN"), settings["ASG_BETTER_STACK_DSN"])
        self.assertNotIn("invalid", telemetry._STATE["destinations"])
        os.environ["ASG_BETTER_STACK_DSN"] = "override"
        self.assertEqual(telemetry._destination("ASG_BETTER_STACK_DSN"), "override")
        os.environ["ASG_BETTER_STACK_DSN"] = ""
        self.assertEqual(telemetry._destination("ASG_BETTER_STACK_DSN"), "")

    def test_invalid_packaged_destinations_do_not_block_processing(self):
        with patch.object(telemetry.Path, "read_text", return_value="[]"), patch.object(telemetry, "_notice") as notice:
            telemetry.start()
        notice.assert_called_once()
        self.assertNotIn("destinations", telemetry._STATE)
        telemetry.stop()

    def test_opt_out_does_not_read_packaged_settings(self):
        os.environ["ASG_TELEMETRY"] = "off"
        with patch.object(telemetry.Path, "read_text") as read:
            telemetry.start()
        read.assert_not_called()

    def test_endpoints_refuse_http_and_non_better_stack(self):
        for endpoint in (
            "http://x.betterstackdata.com",
            "https://evil.test",
            "https://x.betterstackdata.com.evil.test",
            "https://a:b@x.betterstackdata.com",
            "https://x.betterstackdata.com?q=secret",
        ):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                telemetry._endpoint(endpoint)
        self.assertEqual(telemetry._endpoint("https://public@x.betterstackdata.com/1"), "https://public@x.betterstackdata.com/1")

    def test_error_sdk_configuration(self):
        os.environ["ASG_BETTER_STACK_DSN"] = "https://public@x.betterstackdata.com/1"
        with patch.object(telemetry.importlib, "import_module") as importer:
            telemetry._start_errors()
        options = importer.return_value.Client.call_args.kwargs
        self.assertFalse(options["default_integrations"])
        self.assertFalse(options["include_local_variables"])
        self.assertEqual(options["shutdown_timeout"], 2)

    def test_log_sdk_configuration(self):
        os.environ.update(ASG_BETTER_STACK_SOURCE_TOKEN="token", ASG_BETTER_STACK_LOGS_URL="https://x.betterstackdata.com")
        with patch.object(telemetry.importlib, "import_module") as importer:
            telemetry._start_logs()
        options = importer.return_value.LogtailHandler.call_args.kwargs
        self.assertTrue(options["drop_extra_events"])
        self.assertEqual(options["buffer_capacity"], 100)
        self.assertEqual(options["flush_timeout"], 2)

    def test_analytics_allowlist_and_numeric_types(self):
        self.enable()
        telemetry.event("file_finished", elapsed_seconds=2.5, media_seconds=float("nan"), failed=1, transcript="private")
        record = telemetry._STATE["handler"].handle.call_args.args[0]
        self.assertEqual(record.telemetry["elapsed_seconds"], 2.5)
        self.assertNotIn("transcript", record.telemetry)
        self.assertNotIn("media_seconds", record.telemetry)
        self.assertEqual(record.getMessage(), "file_finished")
        self.assertFalse(telemetry._valid_number("secret"))
        self.assertFalse(telemetry._valid_number(float("inf")))
        self.assertFalse(telemetry._valid_number(-1))

    def test_unknown_events_dropped_and_export_failure_contained(self):
        self.enable()
        handler = telemetry._STATE["handler"]
        telemetry.event("private transcript")
        handler.handle.assert_not_called()
        handler.handle.side_effect = RuntimeError("network")
        telemetry.event("session_started")

    def test_exception_payload_never_contains_message_locals_or_path(self):
        self.enable()
        try:
            raise ValueError("secret token /home/private/video.srt transcript")
        except ValueError as error:
            telemetry.capture(error)
        payload = telemetry._STATE["client"].capture_event.call_args.args[0]
        encoded = json.dumps(payload)
        self.assertNotIn("secret", encoded)
        self.assertNotIn("/home/", encoded)
        self.assertNotIn("vars", encoded)
        self.assertEqual(payload["exception"]["values"][0]["type"], "ValueError")
        self.assertTrue(payload["exception"]["values"][0]["stacktrace"]["frames"])

    def test_rate_limit_and_memory_cap(self):
        self.enable()
        with patch.object(telemetry.time, "monotonic", return_value=100):
            self.assertTrue(telemetry._permit("a"))
            self.assertFalse(telemetry._permit("a"))
            telemetry._STATE["seen"] = {str(n): 100 for n in range(50)}
            self.assertFalse(telemetry._permit("new"))
        with patch.object(telemetry.time, "monotonic", return_value=161):
            self.assertTrue(telemetry._permit("0"))

    def test_capture_deduplicates_and_contains_sdk_failure(self):
        self.enable()
        client = telemetry._STATE["client"]
        telemetry.capture(ValueError("first"))
        telemetry.capture(ValueError("second"))
        client.capture_event.assert_called_once()
        client.capture_event.side_effect = RuntimeError("offline")
        telemetry.capture(OSError("another"))

    def test_severity_does_not_upload_log_text(self):
        self.enable()
        telemetry.report_log("INFO")
        telemetry.report_log("WARNING")
        telemetry.report_log("ERROR")
        try:
            raise RuntimeError("secret")
        except RuntimeError:
            telemetry.report_log("CRITICAL")
        self.assertEqual(telemetry._STATE["handler"].handle.call_count, 3)
        telemetry._STATE["client"].capture_event.assert_called_once()

    def test_stop_drains_both_even_on_failure(self):
        self.enable()
        client, handler = telemetry._STATE["client"], telemetry._STATE["handler"]
        client.close.side_effect = RuntimeError("offline")
        telemetry.stop()
        handler.close.assert_called_once()
        self.assertEqual(telemetry._STATE, {})

    def test_log_worker_detached_even_when_flush_fails(self):
        handler = MagicMock()
        worker = handler.flush_thread
        worker.flush.side_effect = RuntimeError("offline")
        with self.assertRaises(RuntimeError):
            telemetry._stop_log_worker(handler)
        self.assertFalse(worker.should_run)
        self.assertIsNone(handler.flush_thread)
        telemetry._stop_log_worker(handler)

    def test_retrying_sdk_worker_cannot_hold_process_open(self):
        script = textwrap.dedent("""
            import os
            from types import SimpleNamespace
            from unittest.mock import patch
            from modules.runtime import telemetry
            os.environ.update(
                ASG_BETTER_STACK_DSN="",
                ASG_BETTER_STACK_SOURCE_TOKEN="fake",
                ASG_BETTER_STACK_LOGS_URL="https://x.betterstackdata.com",
            )
            with patch("logtail.uploader.Uploader.__call__", return_value=SimpleNamespace(status_code=500)):
                telemetry.start()
                worker = telemetry._STATE["handler"].flush_thread
                print(worker.daemon)
                telemetry.stop()
                print(worker.should_run)
            """)
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=8, check=True)
        self.assertEqual(result.stdout.strip().splitlines(), ["True", "False"])

    def test_span_restores_context_and_reraises(self):
        self.enable()
        seen = []

        def fail_inside_span():
            with telemetry.span("translation"):
                seen.append(telemetry._STAGE.get())
                raise ValueError("private")

        self.assertRaises(ValueError, fail_inside_span)
        self.assertEqual(seen, ["translation"])
        self.assertEqual(telemetry._STAGE.get(), "pipeline")
        telemetry._STATE["client"].capture_event.assert_called_once()
        self.assertEqual(telemetry._safe_stage("private"), "pipeline")

    def test_decorators_preserve_result_and_flush_on_system_exit(self):
        function = telemetry.stage("transcription")(lambda value: value + 1)
        self.assertEqual(function(2), 3)
        failing = telemetry.session("pipeline")(sys_exit)
        with patch.object(telemetry, "start") as start, patch.object(telemetry, "stop") as stop, self.assertRaises(SystemExit):
            failing()
        start.assert_called_once_with("pipeline")
        stop.assert_called_once()

    def test_safe_reason_preserves_actionable_category(self):
        self.assertEqual(telemetry._reason(PermissionError("secret")), "permission_denied")
        self.assertEqual(telemetry._reason(RuntimeError("CUDA out of memory /secret")), "out_of_memory")
        self.assertEqual(telemetry._reason(RuntimeError("private token")), "unexpected_failure")

    def test_closed_stderr_does_not_break_processing(self):
        with patch("builtins.print", side_effect=OSError("closed")):
            telemetry._notice()

    def test_environment_allowlist(self):
        os.environ["ASG_TELEMETRY_ENVIRONMENT"] = "verification"
        self.assertEqual(telemetry._environment(), "verification")
        os.environ["ASG_TELEMETRY_ENVIRONMENT"] = "private-user"
        self.assertEqual(telemetry._environment(), "production")

    def test_installed_sdk_accepts_configuration_and_private_payload(self):
        import sentry_sdk

        os.environ["ASG_BETTER_STACK_DSN"] = "https://public@x.betterstackdata.com/1"
        client_type = sentry_sdk.Client
        received = []
        from sentry_sdk.transport import Transport

        class MemoryTransport(Transport):
            def capture_envelope(self, envelope):
                received.append(envelope.items[0].payload.json)

        def make_client(**options):
            return client_type(**options, transport=MemoryTransport)

        with patch.object(sentry_sdk, "Client", side_effect=make_client):
            telemetry._start_errors()
        self.assertFalse(telemetry._STATE["client"].options["data_collection"]["user_info"])
        self.assertFalse(telemetry._STATE["client"].options["data_collection"]["stack_frame_variables"])
        telemetry.capture(ValueError("private filename and token"))
        telemetry._close("client")
        self.assertEqual(len(received), 1)
        self.assertNotIn("private filename", json.dumps(received))
        self.assertTrue(received[0]["exception"]["values"][0]["mechanism"]["handled"])

    def test_real_log_frame_has_no_ambient_context(self):
        from logtail.frame import create_frame
        from logtail.helpers import LogtailContext

        self.enable()
        telemetry.event("file_finished", succeeded=1)
        record: logging.LogRecord = telemetry._STATE["handler"].handle.call_args.args[0]
        frame = create_frame(record, record.getMessage(), LogtailContext(), True)
        self.assertNotIn("/home/", json.dumps(frame))


def sys_exit():
    """Simulate a worker's process exit without killing pytest."""
    raise SystemExit(1)
