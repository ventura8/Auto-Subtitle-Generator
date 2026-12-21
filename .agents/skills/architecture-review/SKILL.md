# Architecture Review Skill

Use this skill when designing or implementing structural changes across
`auto_subtitle.py`, `modules/`, process isolation boundaries, or the model
lifecycle.

## Architectural Principles

1. **Orchestration vs Business Logic**:

   - `auto_subtitle.py` is strictly an orchestrator: CLI parsing, batch loops,
     high-level staging, summary logging, and exit handling.
   - All domain logic, media extraction, transcription, translation, and IO
     formatting live under `modules/`.

1. **Model Lifecycle & Memory Isolation**:

   - Transcriber (`FasterWhisper`) and Translator (`NLLBTranslator` default,
     `TranslateGemmaTranslator` optional) are never memory-co-located during
     heavy execution.
   - Faster Whisper model instances are explicitly unloaded, and CUDA cache
     cleared, prior to translation.
   - Translation runs in an isolated child process (`isolated_translator.py`) to
     guarantee total OS-level VRAM reclamation on completion.
   - NVIDIA ASR (Canary/Parakeet) runs in-process via `ModelManager.get_asr` and
     is released with `offload_asr()` before translation. If NLLB's
     free-after-load VRAM drops by more than 0.3 GB against a Whisper-only run,
     move ASR into an isolated worker that reuses the translator's
     stdin-manifest containment.

1. **ASR Engine Routing**:

   - `--asr` / `asr.engine` / `asr.routes`
     (`modules/configuration/asr_settings.py`) select the engine;
     `routing.resolve` falls back to Whisper with a logged WARNING, never
     silently.
   - Canary needs a source language: the forced language or the spread Whisper
     vote (8 windows across the speech).
   - Long inputs are streamed (16 kHz spans, block VAD, `<base>_asr16k.wav`
     transcode in the work directory); never decode a multi-hour file into RAM.

1. **Stateless Functions & Deterministic State**:

   - Pure functions with single responsibilities are preferred over global
     mutable state.
   - State across pipeline stages is passed explicitly using structured
     dictionaries or dataclasses.

1. **Reliability & Atomic Output**:

   - Temporary file writes + atomic rename prevent corrupted partial subtitle
     files.
   - Signal handling preserves completed files and cleanly shuts down background
     workers.
   - The work directory is in the untrusted input folder: model readers use the
     private audio stage (`modules/media/audio_stage.py`), Audio-Separator
     writes only into it, and the translation worker reads/writes job files only
     through the held work directory (`modules/held_dir.py`).

## Architectural Review Checklist

```text
Architecture Review:
- [ ] Are orchestration concerns kept out of `modules/`?
- [ ] Are core domain algorithms kept out of `auto_subtitle.py`?
- [ ] Is model loading explicit (no `device_map="auto"`)?
- [ ] Are process boundaries preserved for translation?
- [ ] Are all functions Radon A (CC 1-5) and all files MI A?
- [ ] Does every fallback (e.g. NVIDIA ASR -> Whisper) log a WARNING?
- [ ] Are zero suppressions maintained across all files?
- [ ] Is test coverage >= 90% for touched modules?
```

## Validation

```powershell
.\run_local_pipeline.ps1
```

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
