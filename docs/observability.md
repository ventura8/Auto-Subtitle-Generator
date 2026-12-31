# Better Stack errors and analytics

Starting with version 1.4.1, official release bundles report errors and
processing analytics automatically to the project's Better Stack destinations.
No account, ingestion settings or enable flag is required. Processing still
works offline.

## Opt out

Set `ASG_TELEMETRY=0` before launching the application. `false`, `no` and `off`
also disable reporting. Values are case-insensitive and surrounding whitespace
is ignored. Unset, empty and other values enable reporting. Opting out prevents
reading bundled settings, importing telemetry SDKs and starting either exporter.
The isolated translator inherits the setting.

```powershell
$env:ASG_TELEMETRY = "0"
```

On Linux/macOS, use `export ASG_TELEMETRY=0` instead. Settings are read once at
each process entrypoint, not on every config reload. A `.env` file is not loaded
automatically.

## Destination overrides and source installs

Release builds inject `modules/runtime/telemetry_destinations.json` from three
GitHub Actions secrets. Only ingestion credentials enter the bundles: never a
team-management API token. Bundled ingestion credentials are extractable by
recipients and must have ingestion-only privileges. Rotate them in repository
secrets and publish a new release if needed. The settings file is Git-ignored;
no credentials are committed to source control. The release fails if a required
setting is missing and verifies that every bundle contains the settings file.

Environment variables override the bundled destinations. An explicitly empty
value disables that channel. Source checkouts do not contain the bundled file;
configure these variables when running from source or sending to your own team:

```powershell
$env:ASG_BETTER_STACK_DSN = "https://APPLICATION_TOKEN@INGESTING_HOST/APPLICATION_ID"
$env:ASG_BETTER_STACK_SOURCE_TOKEN = "SOURCE_TOKEN"
$env:ASG_BETTER_STACK_LOGS_URL = "https://INGESTING_HOST"
```

Errors and Logs work independently when only one destination is configured. Only
HTTPS Better Stack ingestion hosts are accepted.

## Data contract

Errors include exception class, code filename (basename), function, line number,
release, stage, role and a random per-process run ID. They exclude exception
messages, traceback source lines, locals, breadcrumbs, users, full paths,
prompts, subtitle text, media and environment variables. This deliberately
sacrifices message detail to prevent private content from leaking through
third-party exceptions. Error grouping uses stage, exception class and a fixed
safe reason category (permission denied, missing file, out of memory, missing
dependency, invalid value or unexpected failure). Arbitrary exception text never
becomes a tag. Reports are limited to one per group per minute and 50 distinct
groups per process session.

The hosted ASG Errors application also removes `.user` during ingestion with
`del(.user)`, appended after the existing exception-grouping transformation.
This prevents Better Stack's ingestion enrichment from retaining a client IP in
the stored exception. Its application-log transformation removes `.user` too. A
fresh synthetic exception verified that the stored event has no user field.
These transformations apply to new events, not historical records.

Logs contain fixed event names (`session_started`, `session_finished`,
`stage_finished`, `file_finished`, `log_warning`, `log_error`) and allowlisted
numeric values: `elapsed_seconds`, `media_seconds`, `succeeded`, `failed`,
`no_speech`. Dimensions under `telemetry` are service, release, role, stage and
run ID. Per-process IDs are neither stable user IDs nor shared parent/child IDs.
Local free-text logs are never forwarded. Successful operations never generate
error issues. File status follows the existing batch summary contract, including
its classification of skipped outputs. Stage duration measures elapsed time, not
success; use file outcomes to measure completion rates.

Instrumentation covers initialization, transcription, translation, muxing,
per-file outcomes, the main CLI and isolated translation worker. Caught
exceptions logged at ERROR/CRITICAL are reported while their traceback is
active. Uncaught entrypoint exceptions are captured and re-raised. Native
crashes, forced termination and third-party background-thread failures are not
guaranteed to be captured. Telemetry does not change application exit codes.

The text interface (`auto_subtitle_tui.py`) starts no exporter. The run it
starts does, with the same contract, and what that run reports to the interface
stays in a private local file.

## Delivery and operations

The official Sentry SDK sends errors to Better Stack. Automatic integrations,
local variables, default PII and tracing are disabled. The official Logtail
handler uses a separate context, a 100-record queue, nonblocking overflow,
two-second HTTP timeouts and a two-second flush deadline. The error SDK also has
a 100-event queue and a two-second shutdown timeout. Both close in `finally`,
including normal worker exits and Python-handled Ctrl+C. The Logtail retry
worker is a daemon; shutdown requests a bounded drain and detaches it, so HTTP
retry backoff cannot hold the process open or trigger a second logging drain.
Native Windows console termination calls `os._exit` and bypasses Python cleanup,
so Ctrl+C/close/logoff on that path can lose pending telemetry. Exporter
failures produce a generic local notice and cannot replace a pipeline result.
There is no durable spool: offline runs, full queues or forced shutdown can lose
telemetry. Rate limits are per process, not billing caps.

Before relying on a deployment, send a synthetic error and a structured event
with its credentials, then independently verify Errors and Logs arrival. Check
that stack filenames/lines, release and numeric measurements survive ingestion.
Use stage-duration percentiles, file outcome counts and media/processing seconds
for analytics. Distinguish a quiet/offline CLI from a broken always-on service;
a missing heartbeat is not evidence that a local subtitle run failed.

## Lessons reused

Whisper Pro ASR PR #85 separates Errors from structured Logs, limits repeated
handled exceptions, uses numeric stage timings and requires independent delivery
verification. Its deployment lacked a Logs token despite working Errors. RoRadio
separates ingestion credentials from the release-management API token, scrubs
personal data and checks actual platform stacks. Its live dashboards and alerts
were still unverified at handoff. This integration does not assume those
unverified features worked or copy either project's credentials.

Tests exercise opt-out, invalid endpoints, payload privacy, exporter failures,
rate limits, bounded settings and shutdown. The telemetry module has its own 90%
line/branch coverage gate in CI and both local pipeline scripts.

## Provisioned dashboard and verification

The project has a dedicated European Logs source (3006549), correlated Errors
application (3006550), and a
[processing dashboard](https://telemetry.betterstack.com/team/t657889/dashboards/1259626).
The dashboard contains successful/failed/no-speech file counts, average stage
durations and aggregate realtime processing speed, with release and environment
filters. All five queries were executed successfully against ingested synthetic
data. Initial December 21, 2026 records are integration checks, not benchmarks.

Set `ASG_TELEMETRY_ENVIRONMENT=verification` for synthetic checks, `staging` for
staging deployments, or leave it unset for `production`. Other values fall back
to production. Errors and Logs both carry this bounded environment dimension.
Select production in the dashboard to exclude verification traffic. No alert
threshold is inferred from synthetic performance measurements; choose
operational thresholds after collecting representative production runs.

The local ignored `.env` contains this checkout's ingestion configuration. It is
not part of releases and must be exported explicitly for source checkouts.
Official bundles contain generated ingestion-only settings as described above;
management credentials are never included.
