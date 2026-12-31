# Project Overview

This document provides technical context for the **Auto Subtitle Generator**
project.

## 🏗 Project Architecture

The application is a high-performance, 100% local AI pipeline that processes
video files to generate and embed multi-language subtitles. It is designed for
"Bleeding Edge" hardware (NVIDIA RTX 50-series + AMD Ryzen 9000 series) with
automatic hardware detection to maximize performance.

## 📂 Directory Structure

```text
.
├── auto_subtitle.py            # Main entry point and orchestrator
├── auto_subtitle_tui.py        # Entry point of the launchers: the text interface
├── config.yaml                 # User configuration
├── pyproject.toml              # Poetry project/dependency configuration
├── run_local_pipeline.ps1      # Local quality gate (lint + tests + coverage)
├── modules/                    # Core logic and AI models
│   ├── __init__.py
│   ├── asr/                    # NVIDIA Canary/Parakeet ASR engines
│   │   ├── audio_source.py     # Streaming 16 kHz reader + block VAD
│   │   ├── language_id.py      # Spread language-ID vote (Whisper)
│   │   ├── routing.py          # Engine choice per language, Whisper fallback
│   │   ├── canary.py           # Canary-1B-v2 wrapper
│   │   ├── parakeet.py         # Parakeet-TDT-0.6B-v3 wrapper
│   │   ├── tdt_guard.py        # TDT symbol cap + frame mask (transformers #49388)
│   │   ├── pipeline.py         # Span batching, filters, decoded-speech guard
│   │   ├── cues.py             # Cue building from token times / pauses
│   │   ├── common.py           # Device/dtype, loading, OOM bisection, budgets
│   │   └── languages.py        # Supported languages, ISO 639-1 normalisation
│   ├── configuration/          # Runtime configuration loading/validation
│   │                           #   (asr_settings.py: the asr: section, --asr)
│   ├── media/                  # FFmpeg and hardware-related helpers
│   ├── pipeline/               # Transcription/translation stages
│   ├── runtime/                # Logging and progress/runtime utilities
│   ├── subtitles/              # Subtitle IO and timestamp helpers
│   ├── tui/                    # Text interface (docs/text_interface.md)
│   ├── models.py               # AI model wrappers + optimizer
│   ├── safe_io.py              # Symlink-safe sidecar/temp file writes
│   ├── workdir.py              # Per-video work directory (all temp files)
│   └── utils.py                # Shared utility helpers
├── docs/                       # Technical documentation
│   └── releases/               # Versioned release notes
├── tests/                      # Pytest suite
│   ├── e2e/                    # Real-library end-to-end tests
│   └── tools/                  # Gate tools + ASR benchmark harness
├── .github/workflows/ci.yml    # CI mirror of lint/type/security/test gates
└── assets/                     # Logos and media
```

## ✅ Quality Gate Summary

- Canonical local gate: `run_local_pipeline.ps1`
- Enforced checks: suppression scanner, markdown checks, Ruff, Flake8, Pylint,
  Bandit, pip-audit, pytest coverage, per-file coverage threshold

## 🚢 Release Artifacts

- Versioned release notes live in `docs/releases/vX.Y.Z.md`.
- GitHub release body drafts live in `docs/releases/vX.Y.Z-github-release.md`.
