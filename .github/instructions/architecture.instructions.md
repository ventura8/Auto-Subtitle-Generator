# Architecture Instructions

## Separation of Responsibilities

- The text interface (`auto_subtitle_tui.py`, `modules/tui/`) holds no pipeline
  logic: it starts `auto_subtitle.py` as a child and falls back to it.
- Keep `auto_subtitle.py` strictly as an orchestrator (CLI arguments, batch
  loops, high-level staging).
- Put reusable business logic under `modules/`.
- Avoid moving heavy operational logic into CLI entrypoints.

## Process and Memory Model

- Keep isolated heavy translation execution patterns intact
  (`isolated_translator.py`).
- Preserve model offload/cleanup behavior before loading subsequent heavy
  components.
- Never use `device_map="auto"`. Use explicit device mapping.
- Avoid introducing hidden mutable shared state across modules.
- NVIDIA ASR engines (Canary/Parakeet, `modules/asr/`) run in-process through
  `ModelManager.get_asr(engine)`; offload Whisper before loading them and call
  `offload_asr()` before translation.
- Keep engine selection in `modules/configuration/asr_settings.py` (`--asr` /
  `asr.engine`, `asr.routes` for `auto`) and routing in
  `modules/asr/routing.py`. Every fallback to Whisper logs a WARNING; never fall
  back silently.
- Canary needs a source language: use the forced language, else the spread
  Whisper vote over 8 windows (`modules/asr/language_id.py`), never
  faster-whisper's first-window detection.
- Never materialise a whole long input in RAM: the ASR path streams 16 kHz spans
  and runs VAD block by block; a long non-16 kHz input is transcoded once to
  `<base>_asr16k.wav` in the work directory.

## Reliability Contracts

- Preserve atomic write behavior for generated subtitles (`.tmp` write then
  atomic rename).
- Preserve resume/skip logic for already processed outputs.
- Reuse a pivot or target SRT only while its cue timings match the current
  source; regenerate a stale one, never delete it.
- Keep the decoded-speech guard: mostly empty NVIDIA output redoes the file with
  Whisper instead of a silent "no speech" purge.
- Keep subprocess shutdown paths robust on Windows.
- No model or tool reads work-directory audio by pathname after a model load:
  transcription stages it first (`modules/media/audio_stage.py`, private
  `%TEMP%` directory outside the input tree) and Audio-Separator writes only
  into that stage. The translation worker reaches job files only through the
  held work directory (`modules/held_dir.py`); never `mkstemp`/close/reopen.

## Performance Contracts

- Respect optimizer tier decisions (`ULTRA` / `HIGH` / `MID` / `LOW` / `CPU`).
- NVIDIA ASR uses bf16 only with native GPU support, else fp32; pinned Hugging
  Face revisions; batch sizes from `apply_dynamic_asr_batch`
  (`performance.asr_batch` pins it).
- Avoid hardcoding profile overrides that bypass config and detection.
- Keep FFmpeg invocation patterns compatible with existing utility wrappers.

## Observability boundary

Use `modules/runtime/telemetry.py` for default-on Better Stack reporting. Honor
`ASG_TELEMETRY=0` (also `false`, `no`, `off`) before reading bundled settings or
importing SDKs. Release bundles inject ingestion-only credentials from
repository secrets; environment overrides take precedence. Only fixed events,
numeric measurements, sanitized exception code locations and approved metadata
(release, stage, role, environment, run ID and exception class) may leave the
process. Both main and isolated-worker entrypoints own bounded exporter
shutdown. Keep successful jobs out of Errors and preserve offline operation. See
`docs/observability.md`.
