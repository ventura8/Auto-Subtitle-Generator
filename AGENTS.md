# Project Agent Rules & Development Guidelines

## Project Overview

`Auto-Subtitle-Generator` is a local-first, GPU-accelerated video/audio subtitle
generation and translation pipeline. It leverages `faster-whisper` (CTranslate2)
for speech recognition by default, with NVIDIA Canary-1B-v2 and
Parakeet-TDT-0.6B-v3 (Hugging Face `transformers`, in-process) as optional
engines routed by language (`--asr` / `asr.engine`), Hugging Face `transformers`
(`NLLBTranslator` default, `TranslateGemmaTranslator` optional) in isolated
child processes for translation, and `audio-separator` for vocal isolation.

- **Primary Target OS**: Windows 11 / Windows 10 (PowerShell first,
  cross-platform compatible).
- **Python Version**: Python `3.12.x` (managed via Poetry).
- **Core Orchestrator**: `auto_subtitle.py`; the launchers open
  `auto_subtitle_tui.py`, the text interface.
- **Modular Subpackages**: `modules/` (`asr/`, `configuration/`, `media/`,
  `pipeline/`, `runtime/`, `subtitles/`, `tui/`), plus `modules/safe_io.py` for
  symlink-safe sidecar/temp writes, `modules/media/input_binding.py` for
  descriptor-bound input reads, and `modules/workdir.py` for the per-video work
  directory that holds every temporary artifact.

______________________________________________________________________

## Strict Quality & Policy Invariants

### 1. Zero Suppressions Allowed (Mandatory)

- **NEVER** introduce suppression directives: `# noqa`, `# type: ignore`,
  `# pylint: disable`, `# bandit: disable`, or warning-ignore filters.
- `tests/tools/check_no_suppressions.py` is enforced on every pipeline run
  across all code, tests, and configurations.
- Fix underlying type signatures, logic branches, and lint issues at their root
  cause.

### 2. Cyclomatic Complexity Limit (Radon Grade A, CC 1-5)

- Every function and method across `auto_subtitle.py`, `modules/`, and `tests/`
  must be Radon **grade A (CC 1-5)**: the gate fails on any B-F line from
  `radon cc`. Ruff's `mccabe` (`max-complexity = 9`) and
  `flake8 --max-complexity=9` are looser backstops, not the limit.
- Every file must also keep Radon maintainability index grade A.
- Bare `assert` statements in tests count toward CC; use `unittest`'s
  `self.assert*` methods instead.
- Monolithic functions must be decomposed into small, testable,
  single-responsibility helper functions.

### 3. Strict Code Coverage Thresholds (>= 90%)

- Overall pipeline code coverage must be $\\ge 90%$.
- Every key module must independently achieve $\\ge 90%$ line and branch
  coverage:
  - `auto_subtitle.py`
  - `modules/configuration/config.py`
  - `modules/configuration/version.py`
  - `modules/pipeline/isolated_translator.py`
  - `modules/models.py`
  - `modules/pipeline/transcription.py`
  - `modules/pipeline/translation.py`
  - `modules/utils.py`
  - `modules/workdir.py`
  - `modules/runtime/telemetry.py`
  - `modules/asr/audio_source.py`
  - `modules/asr/canary.py`
  - `modules/asr/common.py`
  - `modules/asr/cues.py`
  - `modules/asr/language_id.py`
  - `modules/asr/languages.py`
  - `modules/asr/parakeet.py`
  - `modules/asr/pipeline.py`
  - `modules/asr/routing.py`
  - `modules/asr/tdt_guard.py`
  - `modules/configuration/asr_settings.py`
  - `auto_subtitle_tui.py`
  - `modules/configuration/cli.py`
  - `modules/configuration/config_edit.py`
  - `modules/media/path_drop.py`
  - `modules/runtime/console_check.py`
  - `modules/runtime/os_accent.py`
  - `modules/runtime/parent_watch.py`
  - `modules/runtime/run_phases.py`
  - `modules/runtime/run_report.py`
  - `modules/runtime/run_status.py`
  - `modules/tui/app.py`
  - `modules/tui/browse.py`
  - `modules/tui/dialogs.py`
  - `modules/tui/drop_field.py`
  - `modules/tui/file_queue.py`
  - `modules/tui/gate.py`
  - `modules/tui/launch.py`
  - `modules/tui/log_card.py`
  - `modules/tui/run_card.py`
  - `modules/tui/runner.py`
  - `modules/tui/running.py`
  - `modules/tui/settings.py`
  - `modules/tui/shell.py`
  - `modules/tui/theme.py`
  - `modules/tui/wording.py`
- Each file is listed individually in `run_local_pipeline.sh`,
  `run_local_pipeline.ps1` and `.github/workflows/ci.yml`; a glob would average
  files together and hide a weak one.

### 4. Mandatory Documentation Synchronization (Strict)

- **ALWAYS** update all relevant `.md` documentation files (`AGENTS.md`,
  `README.md`, `docs/`, `.github/instructions/`, and `.agents/skills/`) whenever
  code, architecture, model behaviors, flags, or workflows are modified.
- Never complete a task or change without synchronizing the corresponding
  markdown docs to prevent documentation drift.
- Ensure all updated markdown files pass `mdformat` auto-formatting and
  `pymarkdown scan` checks.

### 5. Canonical Local Quality Gate

- `.\run_local_pipeline.ps1` is the canonical gate. It executes:
  1. Suppression scanner (`check_no_suppressions.py`).
  1. Markdown auto-formatting & scan (`mdformat` + `pymarkdown`).
  1. Python linting (`ruff format --check`, `ruff check`, `flake8`, `pylint`).
  1. Type checking (`mypy`, `pyright`).
  1. Security scans (`bandit`, `pip-audit` over
     `tests/tools/lock_requirements.py`, which selects the lock entries whose
     environment markers apply here). The only accepted advisory is Pillow
     CVE-2026-137940, until a fixed release exists; never add another without
     the maintainer's approval.
  1. Radon maintainability metrics (`radon cc`, `radon mi`, `radon hal`).
  1. Test suite execution with coverage (`pytest --cov`).
  1. Per-file $\\ge 90%$ coverage verification.
  1. Badge and metric generation (`genbadge`, `transform_metrics.py`).
- SonarQube Cloud analysis runs in CI only (`sonar-project.properties`), not in
  the local gate. The zero-suppression rule covers it: never add `# NOSONAR` and
  never resolve a Sonar finding as "Won't fix" or "False positive" to pass the
  gate.

### 6. Prefer Installed Dependencies Over Built Ones (Mandatory)

- Always resolve an external binary or library from the **system/environment
  installation first**. A bundled, vendored, or locally built copy is only ever
  a **fallback** when nothing is installed.
- Rationale: installed packages receive OS security updates, match the host's
  architecture and codec/driver set, and avoid shipping a stale duplicate that
  silently diverges from what the installer verified.
- Discovery order for any external tool is therefore:
  1. `shutil.which(...)` / `PATH` lookup (installed).
  1. Bundled or venv-local copies (built).
  1. A bare command name as a last-resort fallback.
- Installer scripts and runtime discovery **must agree** on this order.
  `install_dependencies.sh` and `install_dependencies.ps1` both probe the system
  FFmpeg before the venv copy, so
  `modules/media/ffmpeg_utils.get_ffmpeg_paths()` must do the same. The Windows
  fallback is a versioned, SHA256-pinned gyan.dev build; never pin a rolling
  autobuild that upstream prunes.
- Do not add a build/vendor step for a dependency that can be installed via the
  platform package manager or an existing wheel.
- pip and Poetry are installed from the hash-locked `bootstrap-requirements.txt`
  (`--require-hashes --only-binary=:all:`) by both installers and every CI job.
  Never `pip install poetry` (or upgrade pip) unpinned; regenerate the file with
  the command in its header when bumping either version.

______________________________________________________________________

## Architectural Contracts

1. **Orchestration vs Modules**:

   - `auto_subtitle.py` handles CLI parsing, batch loops, high-level staging,
     summary logging, and exit codes.
   - Reusable business logic lives under `modules/`.

1. **GPU Memory & Optimizer Profiles**:

   - **Never** use `device_map="auto"`. Use explicit CUDA device indices and
     compute types.
   - Memory profiles (`ULTRA` >= 24 GB, `HIGH` >= 12, `MID` >= 6, `LOW`,
     `CPU_ONLY`) set batch caps. The decisions that must match the actual card
     live in `modules/runtime/vram_tuning.py`: `models.nllb: auto` selects the
     largest NLLB whose fp16 weights fit 60 % of usable VRAM, Faster-Whisper
     uses `int8_float16` below 6 GB, and the translation worker sizes
     `nllb_batch` from the VRAM free *after* the model loads
     (`apply_dynamic_translation_batch`) unless `performance.nllb_batch` pins
     it. `performance.max_vram_usage_gb` caps the VRAM planned against.
     Constants are calibrated measurements (`docs/hardware_optimization.md`);
     re-measure before changing them. A model that does not fit falls back to
     the CPU with a logged warning; never let that path be silent.
   - The worker batches cues by text length and restores cue order, so padding
     stays small; keep any new batching path doing the same.
   - `_apply_profile_tuning` must not overwrite a pinned `nllb_batch`
     (`nllb_batch_overridden`): the worker loads config before it detects
     hardware. `performance.max_vram_usage_gb` is kept as a float end to end.
   - Probe CUDA through `optional_imports.is_cuda_usable(torch)`, never
     `torch.cuda.is_available()` alone: torch 2.14 reports availability even
     with the GPU hidden. `--cpu` hides devices with `CUDA_VISIBLE_DEVICES=-1`
     via `bootstrap.force_cpu_only_env()` (an empty string is not honoured), and
     `nvidia_paths.is_cuda_explicitly_disabled()` must keep recognising that
     value so bundled cuBLAS is never injected into a CPU-only run.

1. **ASR Engines** (`modules/asr/`, `modules/configuration/asr_settings.py`):

   - Three engines: `whisper` (faster-whisper), `canary` (`nvidia/canary-1b-v2`)
     and `parakeet` (`nvidia/parakeet-tdt-0.6b-v3`), plus `auto`, the default,
     which routes per language through `asr.routes` (default: bg et hr lt lv mt
     ro sk sl → Canary, `CANARY_DEFAULT_LANGUAGES`) and keeps Whisper for every
     unlisted language. `--asr` overrides `asr.engine` through
     `asr_settings.set_cli_override()`, which survives the per-video
     `load_config()` reset. A language joins the default routes only by the
     measured decision rule in `docs/hardware_optimization.md`; re-measure
     before changing the table. `asr_settings.load` never raises: an invalid key
     logs a WARNING and keeps its default.
   - `transcribe_video_audio` keeps its signature and return contract.
     `engine == whisper` runs the original Whisper path untouched (no decode, no
     language vote) unless `whisper.force_detected_language` is set.
   - The NVIDIA engines cover 25 European languages only (`NVIDIA_EU25`). Canary
     has no language ID and needs a source language: `--lang` /
     `whisper.language` when given, otherwise a vote with Whisper's
     `detect_language` over 8 windows of 30 s spread across cumulative *speech*
     time (probabilities summed; a winner share below 0.6 logs a
     "mixed-language" WARNING). faster-whisper's own detection locks onto the
     first window, so an English intro would win.
   - `routing.resolve` falls back to Whisper with a `utils.log(..., "WARNING")`
     reason for an unsupported or undetected language, a model that fails to
     load, and (under `auto`) a model that would not fit the free VRAM
     (`asr_gpu_shortfall`). **Never** fall back silently.
   - The NVIDIA engines run in-process through `ModelManager.get_asr(engine)` /
     `offload_asr()` (one slot: `_asr` + `_asr_engine`). Whisper is offloaded
     before the NVIDIA model loads, and `offload_asr()` runs before translation
     (`auto_subtitle._run_translation_step`, `translation.py`); it warns when
     more than 64 MB stays allocated. `[VRAM]` DEBUG lines mark each hand-over.
     If NLLB's free-after-load memory ever drops by more than 0.3 GB against a
     Whisper-only run, move ASR into an isolated worker that reuses the
     translator's stdin-manifest containment.
   - Checkpoints are pinned to tested Hugging Face revisions
     (`asr_settings.MODEL_REVISIONS`) and load only the safetensors through
     `load_with_cache_recovery`. Device: `cuda:0` in bf16 only when
     `torch.cuda.is_bf16_supported(including_emulation=False)`, else fp32; the
     CPU in fp32 under `--cpu` or without CUDA (MPS is not used). A load OOM
     moves to the CPU with a WARNING. **Never** use `device_map="auto"` or
     `attn_implementation="eager"` (NaN in padded batches), and never hand
     transformers a string as audio (it would open it as a path or URL).
   - Spans are batched by length with order restored, sized by
     `apply_dynamic_asr_batch` (`performance.asr_batch` pins it), and a CUDA OOM
     bisects the batch recursively.
   - Parakeet TDT: `modules/asr/tdt_guard.py` restores the per-frame symbol cap
     transformers skips (transformers #49388, NeMo's `max_symbols_per_step`) and
     masks what padded batch rows emit past their own valid frames. Keep both
     until upstream fixes the decoder.
   - Degenerate output is dropped before it becomes a cue: zlib ratio > 2.4,
     more than 25 chars/s, repeated-phrase loops collapsed, Canary mean
     log-probability below -1.5 (or -1.0 with at most 3 words), then the
     existing hallucination-phrase filter; one WARNING summarises the counts.
   - Decoded-speech guard: if VAD found at least 30 s of speech but less than 20
     % of it decoded to text, `AsrEngineFailed` redoes the file with Whisper in
     the voted language instead of purging the work directory as "no speech".
   - Switching engines changes cue timings, so an existing English pivot SRT or
     target SRT is reused only while its cue count and millisecond timings match
     the current source; a stale one is regenerated with a WARNING, never
     deleted.

1. **Subprocess Process Isolation**:

   - Translation runs in `modules/pipeline/isolated_translator.py` to prevent
     CUDA memory fragmentation and guarantee full VRAM reclamation.
   - The worker never opens a path it was handed. The parent writes the manifest
     to the worker's **stdin** (an inherited descriptor) and passes only the
     work directory on the command line:
     `isolated_translator.py --batch-stdin <work_dir>`. There is no
     `--batch <manifest path>` mode; do not reintroduce one.
   - `_load_contained_manifest(stream, work_dir)` then requires every `input`,
     `output` and `en_output` the manifest carries to name an entry **directly**
     inside that work directory, raising `ManifestPathError` otherwise, and
     `_work_root_from_argument` refuses a work directory that does not end in
     `WORK_DIR_SUFFIX`.
   - The directory the validated job paths live in (`_job_directory`, i.e. the
     work directory) is then **held** before the model loads
     (`modules/held_dir.py`, `HeldDirectory`, in the `_held_work_dir` slot); the
     command-line value stays a comparison operand and is never opened. Every
     job read, existence check, write and unlink goes through it: on POSIX
     relative to the `O_NOFOLLOW` directory descriptor (`dir_fd`) with entries
     opened `O_NOFOLLOW` and required to be regular files; on Windows after
     re-verifying the directory identity and a link/junction check, with reads
     comparing the opened file's identity to its `lstat`. The Windows path is
     re-verification, not a binding; do not describe it as one.
   - Worker JSON is written through the descriptor of an exclusively created
     `.asg-tmp-<hex>.tmp` entry and renamed only while that entry is still the
     one created. **Never** `mkstemp`/close then reopen a temp file by name. The
     legacy single-file mode writes through `safe_io.atomic_text_writer`.
   - The parent reads worker outputs and the manifest it pipes through
     `translation._read_work_file` (`open_bound_input`, links refused).
   - **Never** open a path taken from the manifest except through the held work
     directory.

1. **Per-Video Work Directory & Temp Hygiene** (`modules/workdir.py`):

   - Every temporary artifact for one input video lives in
     `<folder>/<base_name>.asg-temp/`: `*_temp.wav`, the isolated
     `*_(Vocals)_*.wav` stem, the per-chunk `*_sepchunk_NNN.wav` stems of a
     chunked separation, the `<base>_asr16k.wav` 16 kHz mono transcode the
     NVIDIA ASR engines stream from (long non-16 kHz inputs only),
     `*.common_input.json`, `*.manifest.json`, `*.pivot_pivoted.json`,
     `.temp_output.*.json` worker outputs and their `.asg-tmp-<hex>.tmp` staging
     entries, `*.source_lang.txt`, and every `.asg-tmp-*` scratch entry
     (including the ones backing SRT and `_multilang` writes). Only deliverables
     (`<base>.<lang>.srt`, `<base>_multilang.<ext>`) are written beside the
     video. **Never** create a temp file anywhere else in the input tree; the
     only exception is the private audio stage below, which lives *outside* it.
   - **Private audio stage** (`modules/media/audio_stage.py`): the work
     directory stays listable and writable to the input folder's owner, so no
     model or tool reads it, or writes into it by a predictable name, after a
     model load. `transcribe_video_audio` opens an `AudioStage`
     (`tempfile.mkdtemp()` under `%TEMP%`/`$TMPDIR`, removed afterwards);
     work-directory audio enters it through `import_file` (bytes copied from an
     `open_bound_input` descriptor) **before** any model loads. Audio-Separator
     reads the staged audio and writes into a stage sub-directory; chunk
     inputs/stems and the joined vocal track are made in the stage and copied
     into the work directory with `safe_io.copy_file_into` only for resume.
     Whisper, the language vote and the NVIDIA engines read the staged copy; the
     `<base>_asr16k.wav` transcode is opened once through `open_bound_input` and
     held.
   - Terminal states (muxed output written, output already present, or no
     speech) purge the work directory with `workdir.purge_work_dir` and sweep
     legacy sidecars beside the video with `utils.cleanup_temp_files`. Any other
     exit (failure, exception, Ctrl+C, power loss) keeps the directory intact so
     the next run resumes from the last completed stage.
   - Resume state belongs to one exact input: `process_video` calls
     `workdir.bind_work_dir_to_source` first, which stamps the directory with
     the input's size and mtime (`source.json`) and discards the whole directory
     when the stamp is missing or differs. A video replaced by another file of
     the same name must never be transcribed from the old file's extracted
     audio. On `BIND_CHANGED` the pipeline also ignores the SRT files beside the
     video (source resume, target skip and the English pivot SRT) for that run;
     it never deletes deliverables.
   - The purge is shallow by design: unlink files and links directly inside the
     work directory, empty `.asg-tmp-*` scratch directories one level down, then
     `rmdir`. Unknown sub-directories are left and reported. A symlink or
     junction at the work-directory name is refused.

1. **Atomic, Symlink-Safe Output & Resumability**:

   - Every pipeline write (SRTs, JSON manifests, `*.source_lang.txt`,
     `*_temp.wav`, the `_multilang` container) goes through `modules/safe_io.py`
     as a `ScratchReservation`: private `0700` directory + `O_EXCL | O_NOFOLLOW`
     file with recorded identities; text is written through the creation
     descriptor; promotion/discard re-verify identities and bind to the held
     directory descriptor on POSIX; a symlink destination or replaced scratch
     entry raises `SymlinkRefusedError`. Scratch entries use the opaque
     `.asg-tmp-` prefix and are placed in the work directory (`scratch_dir=`) so
     an interrupted write never leaves anything beside the video. **Never**
     `rmtree` or otherwise recurse into anything found in the input directory,
     and never read or change the process umask.
   - **Never** write a pipeline output with a bare `open(path, "w")` or hand
     FFmpeg **any** pathname under the input folder for `-y` output, not even an
     exclusively created scratch entry: the work directory is listable, so a
     closed scratch file can be swapped for a link while FFmpeg runs. Every
     FFmpeg write (audio extraction, the mux, `write_audio_window`,
     `concat_audio_files`) goes through `ffmpeg_utils.ffmpeg_output` /
     `safe_io.tool_output`: on POSIX FFmpeg gets `-f <muxer> /dev/fd/N` for the
     still-held exclusive descriptor (inherited via `pass_fds`), which is
     promoted with the bound rename; on Windows, or for a suffix with no known
     muxer, it writes into a private `tempfile.mkdtemp()` directory and the
     result is copied in with `copy_file_into`. `stems.list` lands through
     `atomic_text_writer`. Audio-Separator, which writes its stems by pathname,
     is pointed only at a sub-directory of the private audio stage outside the
     input tree, never at anything under the work directory.
   - Existing outputs are safely skipped when valid subtitles already exist. A
     resumed vocal stem must probe to the same duration as `*_temp.wav`; a
     truncated stem is discarded. A resumed `*.pivot_pivoted.json` must match
     the current segment timings; a stale one is discarded. Candidate resume
     SRTs (`_read_resume_srt`), English pivot SRTs
     (`_load_reusable_pivot_srt_data`), and target language outputs
     (`_classify_target_language_state`) refuse symbolic links/junctions
     (`is_link`), bind descriptors through `bind_input`, and
     `modules/subtitles/srt_io.py` opens SRTs without following links
     (`O_NOFOLLOW` / `_safe_srt_opener`), preventing victim subtitle text from
     leaking into translated outputs.

1. **Descriptor-Bound Input Reads**:

   - The input folder is untrusted for *reads* as well as writes.
     `collect_video_files` (`modules/media/file_utils.py`) skips a top-level
     symlink or junction (`input_binding.is_link`), never descends into a linked
     directory, and accepts only regular files whose `realpath` stays inside the
     selected folder. Rejections are logged at `WARNING`.
   - A pathname check is not enough: model loading leaves a window in which the
     validated file or a parent directory can be swapped for a link.
     `process_video` therefore holds `input_binding.bind_input(video_path)`
     around the whole pipeline (and `_process_batch_video` around the batch
     item; nested binds share the outer one). `get_input_files` registers the
     selected folder with `set_input_root`; on POSIX the root and every
     component below it are opened relative to the previous descriptor with
     `O_NOFOLLOW`, `fstat` must report a regular file, and FFprobe/FFmpeg
     receive `/dev/fd/N` via `pass_fds`. `rewind_inputs` runs immediately before
     **every** spawn (`/dev/fd` may share the offset on macOS). On Windows the
     bytes are copied from the validated handle into `tempfile.mkdtemp()` under
     `%TEMP%` — never beside the input, whose owner could re-create the path
     under a swapped parent — and FFmpeg reads the copy.
   - **Never** hand FFprobe/FFmpeg the raw `video_path`: resolve it through
     `input_binding.media_source(path)` and pass the returned fds on. The resume
     decision (`workdir.bind_work_dir_to_source`) is made *after* binding and
     `source_stamp` reads through `stat_input`, recording device, inode, size
     and mtime. An input whose binding was refused is never probed, not even for
     the batch summary (`build_file_summary(probe=False)`).
   - Compare a path with a root only through `input_binding.is_within`:
     `os.path.commonpath` raises `ValueError` across Windows drives, and the
     audio stage under `%TEMP%` is often on another drive than the video.
   - Subtitle sidecars are mux inputs read from the same untrusted folder:
     `_collect_generated_srt_tracks` refuses a linked or invalid source *or*
     translated SRT, and `_bind_mux_inputs` binds each one with `bind_input` and
     re-runs `validate_srt` on the bound source before FFmpeg sees it. FFmpeg
     gets them as `-f srt -i <bound source>` mapped with `-map N:s` only; never
     map a whole sidecar input (`-map N`).

1. **Long Inputs Are Chunked Where Memory Demands It**:

   - Audio-Separator loads the whole input into RAM at 44.1 kHz stereo float32
     and writes a stem of the same shape, so inputs longer than
     `config.SEPARATION_CHUNK_MINUTES` (default 30; 0 disables) are separated
     window by window in `modules/pipeline/transcription.py`: each window is cut
     with 2 s of context on both sides, separated in the private audio stage,
     trimmed back to the window and downmixed to 16 kHz mono as a staged
     `<base>_sepchunk_NNN.wav` (copied into the work directory for resume), then
     the staged stems are joined with the FFmpeg concat demuxer. A finished
     chunk stem of the right duration is reused on resume. A tail shorter than
     60 s folds into the previous window.
   - Every WAV FFmpeg writes carries `-rf64 auto`, so nothing breaks at the 4 GB
     RIFF limit. Whisper (`faster-whisper`) decodes to 16 kHz mono and windows
     internally, the translation worker holds only segment text, and muxing is a
     stream copy, so those stages need no chunking.
   - The NVIDIA ASR path (`modules/asr/audio_source.py`) never decodes a long
     input whole: a 16 kHz mono WAV (`*_temp.wav`, joined chunk stems) is read
     span by span through `soundfile` seeks; any other file up to 30 min (an
     un-chunked 44.1 kHz vocal stem, at most about 115 MB) is decoded in memory;
     anything longer is transcoded once, atomically, to `<base>_asr16k.wav` in
     the work directory and streamed from there (a finished transcode of the
     right length is reused on resume). Silero VAD runs block by block (600 s
     blocks, spans carried across block edges). **Never** add a stage that
     materialises a whole multi-hour input in RAM without a chunked path.

1. **TranslateGemma** (`modules/translators/translategemma.py`):

   - Load it in **bf16**: Gemma 3 activations overflow fp16. Render every line
     through the tokenizer's own chat template (one `text` entry with
     `source_lang_code` / `target_lang_code`), pad on the left, and cut replies
     at the padded prompt width. **Never** hand-write a prompt string.
   - One reply becomes one single-line cue: a lead-in ("Here's the
     translation:") is dropped, further paragraphs are joined, and commentary
     about an unreadable line is replaced by the source text with a warning.
     `srt_io._cue_text` drops blank lines from every written cue, because one
     blank line invalidates the whole SRT.
   - Generation uses a dynamic cache with compilation disabled, and
     `modules/__init__.py` sets `USE_HUB_KERNELS=NO` before transformers loads:
     otherwise transformers 5.27 asks the Hub for a kernel per layer and stalls
     the model load.
   - It is gated. `config._has_hf_login` accepts `HF_TOKEN` or a stored
     `hf auth login`; only without both does the app prompt. A failed
     `local_files_only` retry re-raises the original error, so a missing licence
     is never reported as a network failure.

1. **Model Download Integrity & Auto-Recovery**:

   - Every downloaded AI model and tokenizer checkpoint (`audio-separator`,
     `faster-whisper`, `nllb`, `translategemma`, `canary`, `parakeet`)
     incorporates auto-detection of corrupted/truncated downloads
     (`is_corrupt_model_error`), automated cache purging
     (`modules/runtime/model_cache.py`), and transparent re-download recovery
     before inference. A corrupt safetensors header
     (`safetensors.SafetensorError`) counts as a corrupt download too.

______________________________________________________________________

## Text Interface

The launchers run `auto_subtitle_tui.py`, a Textual interface ported from
AI-Hybrid-VHS-Audio-Restorer v1.7.0. See `docs/text_interface.md`.

- It subtitles nothing itself: `auto_subtitle.py` is its child and stays the
  plain console that scripts call. Keep pipeline logic out of `modules/tui/`.
- Every way it can fail ends in the plain console, with the unfinished files.
- The child reports through `ASG_REPORT_FILE` (`runtime/run_status.py`,
  `run_phases.py`, `run_report.py`); a new pipeline stage enters itself there.
  It ends itself and the translation worker when the interface is gone
  (`runtime/parent_watch.py`), and leaves the work directory for a resume.
- The interface starts no telemetry exporter, and its report never leaves the
  machine.
- Dropped paths, in both, go through `media/path_drop.py`. Several inputs each
  register their own root with `input_binding.set_input_root(*paths)`; the
  innermost one wins.
- Settings (F2) change `config.yaml` through `configuration/config_edit.py`
  only: one value in place, comments kept, judged by the app's own loader
  (`config.try_settings`) before it is written. `hf_token` is never listed. A
  new key needs a rule in `config_edit.RULES` and a comment in `config.yaml` for
  a reader.
- Its text says states in words, and every action has a key.
- One file's failure, FFmpeg's included, never ends the batch.

______________________________________________________________________

## Available Agent Skills

The repository provides modular skills under `.agents/skills/` and
`.github/skills/`:

### Primary Agent Skills (`.agents/skills/`)

- **`pipeline-runner`**:
  [`.agents/skills/pipeline-runner/SKILL.md`](.agents/skills/pipeline-runner/SKILL.md)
  (Execute full local validation pipeline and per-file coverage gates).
- **`code-linter`**:
  [`.agents/skills/code-linter/SKILL.md`](.agents/skills/code-linter/SKILL.md)
  (Run Ruff, Flake8, Pylint, Mypy, Pyright, Bandit, and Radon without
  suppressions).
- **`test-runner`**:
  [`.agents/skills/test-runner/SKILL.md`](.agents/skills/test-runner/SKILL.md)
  (Run unit tests, orchestration tests, and verify $\\ge 90%$ code coverage).
- **`fix-file`**:
  [`.agents/skills/fix-file/SKILL.md`](.agents/skills/fix-file/SKILL.md)
  (Focused single-file repair workflow with minimal safe diffs).
- **`model-optimizer`**:
  [`.agents/skills/model-optimizer/SKILL.md`](.agents/skills/model-optimizer/SKILL.md)
  (Manage VRAM tiers, Faster Whisper compute types, and isolated translation).
- **`setup-dependencies`**:
  [`.agents/skills/setup-dependencies/SKILL.md`](.agents/skills/setup-dependencies/SKILL.md)
  (Bootstrap Python 3.12+, Poetry, PyTorch CUDA 13.2, and local FFmpeg).
- **`pr-comment-resolution`**:
  [`.agents/skills/pr-comment-resolution/SKILL.md`](.agents/skills/pr-comment-resolution/SKILL.md)
  (Resolve PR review comments with gh CLI & MCP).
- **`review-with-coderabbit`**:
  [`.agents/skills/review-with-coderabbit/SKILL.md`](.agents/skills/review-with-coderabbit/SKILL.md)
  (Run local CodeRabbit CLI reviews or replay stored findings).
- **`release-prep`**:
  [`.agents/skills/release-prep/SKILL.md`](.agents/skills/release-prep/SKILL.md)
  (Derive release version from branch name, update docs, and sync metadata).
- **`docs-sync`**:
  [`.agents/skills/docs-sync/SKILL.md`](.agents/skills/docs-sync/SKILL.md)
  (Synchronize documentation, AGENTS.md, and skills after changes).
- **`architecture-review`**:
  [`.agents/skills/architecture-review/SKILL.md`](.agents/skills/architecture-review/SKILL.md)
  (Review and implement structural architecture and process isolation changes).

### GitHub Workflow Skills (`.github/skills/`)

- **`architecture-review`**:
  [`.github/skills/architecture-review/SKILL.md`](.github/skills/architecture-review/SKILL.md)
  (Review and implement structural architecture and process isolation changes).
- **`docs-sync`**:
  [`.github/skills/docs-sync/SKILL.md`](.github/skills/docs-sync/SKILL.md)
  (Synchronize documentation, AGENTS.md, and skills after changes).
- **`fix-file`**:
  [`.github/skills/fix-file/SKILL.md`](.github/skills/fix-file/SKILL.md) (Apply
  a focused, minimal-diff fix to a target file end-to-end).
- **`markdown-quality`**:
  [`.github/skills/markdown-quality/SKILL.md`](.github/skills/markdown-quality/SKILL.md)
  (Run mdformat auto-delinter and pymarkdown quality scan across all markdown
  documents).
- **`pr-comment-resolution`**:
  [`.github/skills/pr-comment-resolution/SKILL.md`](.github/skills/pr-comment-resolution/SKILL.md)
  (Resolve PR review comments with gh CLI & MCP).
- **`project-setup-maintenance`**:
  [`.github/skills/project-setup-maintenance/SKILL.md`](.github/skills/project-setup-maintenance/SKILL.md)
  (Maintain onboarding and setup scripts, dependencies, and environment
  configs).
- **`release-prep`**:
  [`.github/skills/release-prep/SKILL.md`](.github/skills/release-prep/SKILL.md)
  (Derive release version from branch name, update docs, and sync metadata).
- **`run-local-pipeline`**:
  [`.github/skills/run-local-pipeline/SKILL.md`](.github/skills/run-local-pipeline/SKILL.md)
  (Execute local pipeline checks, linting, security scans, unit tests, and code
  coverage gates).
- **`setup-dependencies`**:
  [`.github/skills/setup-dependencies/SKILL.md`](.github/skills/setup-dependencies/SKILL.md)
  (Bootstrap Python 3.12+, Poetry, PyTorch CUDA 13.2, and local FFmpeg).

______________________________________________________________________

## Instructions & Customizations

- [`.github/copilot-instructions.md`](.github/copilot-instructions.md)
- [`.github/instructions/python.instructions.md`](.github/instructions/python.instructions.md)
- [`.github/instructions/tests.instructions.md`](.github/instructions/tests.instructions.md)
- [`.github/instructions/powershell.instructions.md`](.github/instructions/powershell.instructions.md)
- [`.github/instructions/architecture.instructions.md`](.github/instructions/architecture.instructions.md)
- [`.github/instructions/setup.instructions.md`](.github/instructions/setup.instructions.md)

## Better Stack telemetry contract

`modules/runtime/telemetry.py` is the only remote payload boundary. Keep
telemetry enabled by default; `ASG_TELEMETRY=0`, `false`, `no` or `off` disables
both exporters before SDK imports; never forward local free-text logs, exception
messages, source lines, locals, media, transcripts, prompts or full paths.
Official release bundles carry ingestion-only settings injected from GitHub
Actions secrets; never commit them or ship management API tokens. Environment
settings override bundled destinations, including empty values to disable a
channel. Errors and Logs have independent bounded exporters. Keep stage
names/events allowlisted and measurements numeric. Wrap both executable
entrypoints with the session lifecycle so workers attempt a bounded drain on
Python exits. Logtail workers must be daemonized before starting and detached
after the drain; SDK retry sleeps must never hold a translation child open.
Native Windows console termination bypasses Python cleanup. Never send success
events to Errors. Preserve the dedicated per-file coverage gate. See
[observability](docs/observability.md) for the full contract and sibling-project
lessons. The canonical PowerShell gate supports native Windows and POSIX venvs
and bootstraps Poetry only through the hash-locked requirements.
