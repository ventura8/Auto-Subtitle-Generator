"""
Auto Subtitle Generator - Optimized Edition
============================================
High-performance multilingual subtitle generation with hardware auto-tuning.

Features:
- Auto-detects GPU/CPU and applies optimal settings
- Transcribes audio with Faster-Whisper (large-v3), or NVIDIA Canary / Parakeet routed by language
- Translates to 30+ languages using NLLB-200
- Embeds all subtitles into the video container

Prerequisites:
    Run 'install_dependencies.ps1' to setup the environment.
"""

import contextlib
import gc
import importlib
import logging
import multiprocessing
import os
import subprocess
import sys
import time

from modules import models, utils, workdir
from modules.configuration import asr_settings, cli, config
from modules.media.ffmpeg_utils import build_primary_media_metadata_args
from modules.media.input_binding import bind_input, is_link, media_source, set_input_root
from modules.models import OPTIMIZER, ModelManager
from modules.pipeline.transcription import transcribe_video_audio
from modules.pipeline.translation import translate_segments
from modules.runtime import nvidia_paths, parent_watch, run_phases, run_report, run_status, telemetry
from modules.runtime.bootstrap import bootstrap_cpu_env, force_cpu_only_env
from modules.runtime.logging_utils import stop_for_lost_parent
from modules.safe_io import atomic_text_writer
from modules.subtitles.discovery import find_existing_srt_languages, is_usable_language, prioritize_recorded_language
from modules.utils import log, print_progress_bar

# Torch runtime holder; tests may monkeypatch module-level "torch".
_RUNTIME_STATE = {"torch": None}


def _get_torch_module():
    """Return torch module reference, honoring any test monkeypatch on module attribute."""
    patched_torch = globals().get("torch")
    if patched_torch is not None:
        return patched_torch
    return _RUNTIME_STATE["torch"]


def _set_torch_module(torch_module):
    """Persist torch module reference for runtime and tests."""
    _RUNTIME_STATE["torch"] = torch_module
    globals()["torch"] = torch_module


logging.getLogger("transformers").addFilter(lambda record: "tied weights" not in record.getMessage())

INIT_TOTAL_STEPS = 6


# =============================================================================
# AI ENGINE INITIALIZATION
# =============================================================================


def _render_init_progress(step, total_steps, stage, status="OK"):
    """Render a consistent initialization progress update."""
    suffix = f"{stage:<35} [{status}]"
    print_progress_bar(step, total_steps, prefix="[Init] ", suffix=suffix, length=25, decimals=1)


def _init_torch_and_hardware(step, total_steps):
    """Initializes PyTorch and hardware detection."""
    # Step 1: PyTorch
    try:
        nvidia_paths.prepare_nvidia_paths()
        torch_module = importlib.import_module("torch")
        if _get_torch_module() is None:
            _set_torch_module(torch_module)
        _render_init_progress(step, total_steps, "Loading PyTorch")
    except ImportError as e:
        _render_init_progress(step, total_steps, "Loading PyTorch", "FAIL")
        print("")
        log(f"[Fatal] PyTorch missing: {e}", "CRITICAL")
        sys.exit(1)

    # Step 2: Hardware Detection
    step += 1
    OPTIMIZER.detect_hardware(verbose=False)
    _render_init_progress(step, total_steps, "Detecting Hardware")
    return step


def _init_nvidia_and_transformers(step, total_steps):
    """Initializes NVIDIA paths and Transformers."""
    # Step 3: NVIDIA Paths
    step += 1
    nvidia_paths.load_nvidia_paths(_get_torch_module())
    _render_init_progress(step, total_steps, "Configuring NVIDIA Runtime")

    # Step 4: Transformers
    step += 1
    try:
        importlib.import_module("transformers")

        _render_init_progress(step, total_steps, "Loading Transformers (NLLB)")
    except ImportError:
        _render_init_progress(step, total_steps, "Loading Transformers (NLLB)", "FAIL")
        print("")
        log("[Fatal] Transformers missing.", "CRITICAL")
        sys.exit(1)
    return step


def _init_whisper_and_separator(step, total_steps):
    """Initializes Faster-Whisper and Audio-Separator."""
    # Step 5: Faster-Whisper
    step += 1
    try:
        importlib.import_module("faster_whisper")

        _render_init_progress(step, total_steps, "Loading Faster-Whisper")
    except ImportError:
        _render_init_progress(step, total_steps, "Loading Faster-Whisper", "FAIL")
        print("")
        log("[Fatal] Faster-Whisper missing.", "CRITICAL")
        sys.exit(1)

    # Step 6: Audio-Separator
    step += 1
    try:
        importlib.import_module("audio_separator.separator")

        _render_init_progress(step, total_steps, "Loading Audio-Separator")
    except ImportError:
        _render_init_progress(step, total_steps, "Loading Audio-Separator", "SKIP")
        log("[Warning] audio-separator not installed. Vocal separation will be skipped.", "WARNING")

    return step


@telemetry.stage("initialization")
def init_ai_engine():
    """Lazily loads all AI dependencies with a progress indicator."""
    if _get_torch_module() is not None:
        return

    total_steps = INIT_TOTAL_STEPS
    step = 1

    step = _init_torch_and_hardware(step, total_steps)
    step = _init_nvidia_and_transformers(step, total_steps)
    step = _init_whisper_and_separator(step, total_steps)

    if step == total_steps:
        _render_init_progress(step, total_steps, "Initialization Complete")


# =============================================================================
# PIPELINE FUNCTIONS
# =============================================================================


def _check_resume(folder, base_name, forced_lang=None):
    """Checks if a valid SRT exists to skip transcription."""
    candidates = _get_resume_candidates(folder, base_name, forced_lang)
    for lang_code in candidates:
        if not lang_code:
            continue
        segments, srt_path = _read_resume_srt(folder, base_name, lang_code)
        if segments:
            return segments, lang_code, srt_path

    return None, None, None


def _get_resume_candidates(folder, base_name, forced_lang):
    """Return resume-language candidates honoring forced, recorded, and existing SRT files."""
    if is_usable_language(forced_lang):
        return [forced_lang]

    recorded_source_lang = _read_recorded_source_language(folder, base_name)
    discovered_languages = find_existing_srt_languages(folder, base_name)
    source_candidates = _filter_resume_source_candidates(recorded_source_lang, discovered_languages)
    return prioritize_recorded_language(recorded_source_lang, source_candidates)


def _filter_resume_source_candidates(recorded_source_lang, discovered_languages):
    """Exclude configured translations when a recorded source language identifies them."""
    if not is_usable_language(recorded_source_lang):
        return discovered_languages
    return [language for language in discovered_languages if _is_resume_source_candidate(language, recorded_source_lang)]


def _is_resume_source_candidate(language, recorded_source_lang):
    """Return whether a discovered subtitle can represent the recorded source."""
    return language not in config.TARGET_LANGUAGES or language == recorded_source_lang


def _bind_and_parse_resume_srt(srt_path):
    """Bind candidate resume SRT to a descriptor and parse its cues."""
    try:
        with bind_input(srt_path) as bound:
            if bound is None:
                log(f"  [Resume] Could not bind SRT {srt_path}", "WARNING")
                return []
            return utils.parse_srt(media_source(srt_path)[0])
    except (OSError, ValueError) as e:
        log(f"  [Resume] Could not bind SRT {srt_path}: {e}", "WARNING")
        return []


def _read_resume_srt(folder, base_name, lang_code):
    """Read and validate a candidate resume SRT file."""
    srt_path = os.path.join(folder, f"{base_name}.{lang_code}.srt")
    if not os.path.exists(srt_path):
        return None, srt_path
    if is_link(srt_path):
        log(f"  [Resume] Refusing linked SRT: {srt_path}", "WARNING")
        return None, srt_path

    segments = _bind_and_parse_resume_srt(srt_path)
    if segments:
        log(f"  [Resume] Found valid SRT: {srt_path}")
        return segments, srt_path

    log(f"  [Resume] SRT {srt_path} is empty or corrupted. Skipping.", "WARNING")
    return None, srt_path


def _get_source_language_artifact_path(folder, base_name):
    """Return the work-directory path used to persist the detected source language."""
    return os.path.join(workdir.work_dir_path(folder, base_name), f"{base_name}.source_lang.txt")


def _read_recorded_source_language(folder, base_name):
    """Read previously recorded source language for resume purposes."""
    artifact_path = _get_source_language_artifact_path(folder, base_name)
    if not os.path.exists(artifact_path):
        return None
    try:
        with open(artifact_path, "r", encoding="utf-8") as file_handle:
            language = file_handle.read().strip()
            return language if is_usable_language(language) else None
    except OSError:
        return None


def _write_recorded_source_language(folder, base_name, src_lang):
    """Persist detected source language for safe resume selection."""
    artifact_path = _get_source_language_artifact_path(folder, base_name)
    try:
        workdir.ensure_work_dir(folder, base_name)
        with atomic_text_writer(artifact_path) as file_handle:
            file_handle.write(src_lang)
    except OSError as e:
        log(f"  [Resume] Could not record source language: {e}", "WARNING")


def _get_output_filenames(video_path, folder, forced_lang):
    """Determines filenames based on video path and language."""
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    _, extension = os.path.splitext(video_path)
    final_output = os.path.abspath(os.path.join(folder, f"{base_name}_multilang{extension}"))

    lang = forced_lang or "en"
    srt_path = os.path.abspath(os.path.join(folder, f"{base_name}.{lang}.srt"))

    return final_output, srt_path, base_name


@telemetry.stage("mux")
def embed_subtitles(video_path, srt_files, src_lang=None):
    """Embeds all subtitle tracks into the video container using FFmpeg."""
    if not srt_files:
        return None
    run_status.enter(run_phases.MUX)

    dir_name = os.path.dirname(video_path) or "."
    file_name = os.path.basename(video_path)
    name_no_ext, ext = os.path.splitext(file_name)
    normalized_ext = ext.lower()
    output_path = os.path.join(dir_name, f"{name_no_ext}_multilang{ext}")

    # FFmpeg -y follows symlinks, so the mux never gets a pathname under the input
    # folder: it writes through the held scratch descriptor (or a private temp
    # file) and the result is promoted. Nothing lands on any other exit, Ctrl+C included.
    try:
        work_dir = workdir.ensure_work_dir(dir_name, name_no_ext)
        with utils.ffmpeg_output(output_path, scratch_dir=work_dir) as output:
            _run_mux(output, (video_path, srt_files, normalized_ext, src_lang))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
        log(f"Embedding failed: {e}", "ERROR")
        return None
    return output_path


def _run_mux(output, mux_args):
    """Bind the mux inputs and run FFmpeg into ``output`` (``ffmpeg_output``'s args, fds, file)."""
    video_path, srt_files, normalized_ext, src_lang = mux_args
    output_args, output_fds, _ = output
    with contextlib.ExitStack() as bindings:
        source, bound_tracks, pass_fds = _bind_mux_inputs(bindings, video_path, srt_files)
        cmd = _build_embed_command(source, bound_tracks, normalized_ext, output_args, src_lang)
        total_dur = utils.get_audio_duration(video_path)
        utils.run_ffmpeg_progress(cmd, "  [Finalizing] Muxing Video", total_dur, pass_fds=(*pass_fds, *output_fds))


def _bind_mux_inputs(bindings, video_path, srt_files):
    """Bind the video and every subtitle sidecar to no-follow descriptors for the mux.

    The sidecars sit in the untrusted input folder, so FFmpeg must never open
    them by name: a sidecar swapped for a link would otherwise be muxed in.
    """
    source, pass_fds = media_source(video_path)
    pass_fds = list(pass_fds)
    bound_tracks = []
    for track in srt_files:
        bindings.enter_context(bind_input(track[0]))
        srt_source, srt_fds = media_source(track[0])
        # Validate the bound bytes, not the name: a regular file swapped in after
        # _is_muxable_srt must not reach FFmpeg unchecked.
        if not utils.validate_srt(srt_source):
            raise ValueError(f"Subtitle changed before muxing and is no longer valid SRT: {track[0]}")
        pass_fds.extend(srt_fds)
        bound_tracks.append((srt_source, *track[1:]))
    return source, bound_tracks, tuple(pass_fds)


def _build_embed_command(video_path, srt_files, normalized_ext, output_args, src_lang=None):
    """Build FFmpeg command for multi-language subtitle muxing.

    ``output_args`` ends the command: ``ffmpeg_output``'s ``-f <muxer> /dev/fd/N``
    (or a private temp file), never a pathname under the input folder.
    """
    cmd = [utils.FFMPEG_CMD, "-y", "-i", video_path]
    for track in srt_files:
        srt_path = track[0]
        # Force the SRT demuxer: a sidecar that is really a media file fails instead of being muxed.
        cmd.extend(["-f", "srt", "-sub_charenc", "UTF-8", "-i", srt_path])

    cmd.extend(["-map", "0:v", "-map", "0:a"])
    for index in range(len(srt_files)):
        cmd.extend(["-map", f"{index + 1}:s"])

    subtitle_codec = "mov_text" if normalized_ext in [".mp4", ".m4v", ".mov"] else "srt"
    cmd.extend(["-c:v", "copy", "-c:a", "copy", "-c:s", subtitle_codec])
    cmd.extend(build_primary_media_metadata_args(src_lang if src_lang else srt_files[0][1]))
    cmd.extend(_build_embed_metadata_args(srt_files))
    cmd.extend(["-loglevel", "info", *output_args])
    return cmd


def _build_embed_metadata_args(srt_files):
    """Build subtitle metadata arguments for language and track title."""
    metadata_args = []
    for index, track in enumerate(srt_files):
        _, lang, label, *optional = track
        mux_lang = optional[0] if optional else lang
        metadata_args.extend(
            [
                f"-metadata:s:s:{index}",
                f"language={mux_lang}",
                f"-metadata:s:s:{index}",
                f"title={label}",
            ]
        )
    return metadata_args


def _obtain_segments(transcription_context, model_mgr, forced_lang, forced_prompt):
    """Internal helper to either load an existing SRT or run transcription."""
    folder = transcription_context["folder"]
    base_name = transcription_context["base_name"]
    video_path = transcription_context["video_path"]
    lang_hint = forced_lang if forced_lang else config.FORCED_LANGUAGE
    check_lang_code = lang_hint if lang_hint else None

    # Try to find existing output, unless the SRT files beside the video
    # were made for a different file that carried this name.
    loaded_segments, loaded_lang, resume_srt_path = None, None, None
    if transcription_context.get("input_changed"):
        log("  [Resume] Ignoring SRT files beside the input: it changed since the last run.", "WARNING")
    else:
        loaded_segments, loaded_lang, resume_srt_path = _check_resume(folder, base_name, check_lang_code)

    if loaded_segments:
        log(f"  [Step 1] Skipping Transcription. Found valid SRT for {loaded_lang}.")
        return loaded_segments, loaded_lang, resume_srt_path

    # Need to Transcribe
    return transcribe_video_audio(video_path, model_mgr, forced_lang, forced_prompt)


def _finalize_video_processing(video_path, folder, base_name, src_lang, src_srt_path):
    """Internal helper to gather SRTs, embed them, and cleanup."""
    generated_srts = _collect_generated_srt_tracks(folder, base_name, src_lang, src_srt_path)
    return embed_subtitles(video_path, generated_srts, src_lang)


def _collect_generated_srt_tracks(folder, base_name, src_lang, src_srt_path):
    """Collect source and translated SRT tracks for final muxing."""
    generated_srts = []
    if _is_muxable_srt(src_srt_path, "source"):
        src_label = config.TARGET_LANGUAGES.get(src_lang, {}).get("label", src_lang.upper())
        generated_srts.append((src_srt_path, src_lang, src_label, config.to_mux_language_code(src_lang)))

    for lang, info in config.TARGET_LANGUAGES.items():
        track = _build_translation_srt_track(folder, base_name, src_lang, lang, info)
        if track is not None:
            generated_srts.append(track)

    return generated_srts


def _is_muxable_srt(srt_path, kind):
    """Return True for an existing, valid SRT sidecar that is not a link."""
    if not os.path.lexists(srt_path):
        return False
    if is_link(srt_path):
        log(f"  [Mux] Refusing linked {kind} SRT: {srt_path}", "WARNING")
        return False
    if not utils.validate_srt(srt_path):
        log(f"  [Mux] Skipping invalid {kind} SRT: {srt_path}", "WARNING")
        return False
    return True


def _build_translation_srt_track(folder, base_name, src_lang, lang, info):
    """Build one translated SRT track tuple or return None when unavailable."""
    if lang == src_lang:
        return None

    lang_srt = os.path.join(folder, f"{base_name}.{lang}.srt")
    if not _is_muxable_srt(lang_srt, "translated"):
        return None

    label = info.get("label", lang.upper()) if isinstance(info, dict) else lang.upper()
    return (lang_srt, lang, label, config.to_mux_language_code(lang))


def _build_transcription_context(folder, base_name, video_path, input_changed=False):
    """Build context payload passed into transcription/resume helper."""
    return {
        "folder": folder,
        "base_name": base_name,
        "video_path": video_path,
        "input_changed": input_changed,
    }


def _prepare_source_srt_path(folder, base_name, src_lang, source_artifact_path, segments):
    """Resolve source subtitle path from resumed artifact or persist newly generated SRT."""
    src_srt_path = os.path.join(folder, f"{base_name}.{src_lang}.srt")
    if _is_reused_srt_artifact(source_artifact_path):
        _write_recorded_source_language(folder, base_name, src_lang)
        log("  [Resume] Reusing existing subtitle file. Continuing translation and muxing.", "INFO")
        return source_artifact_path
    if _save_source_srt_file(segments, src_srt_path, workdir.ensure_work_dir(folder, base_name)):
        _write_recorded_source_language(folder, base_name, src_lang)
        return src_srt_path
    return None


def _save_source_srt_file(segments, src_srt_path, scratch_dir=None):
    """Persist source SRT (scratch inside the work directory) and return True on success."""
    try:
        utils.save_srt(segments, src_srt_path, scratch_dir=scratch_dir)
        return True
    except (OSError, ValueError) as e:
        log(f"  [Error] Failed to save source SRT: {e}", "ERROR")
        return False


def _is_reused_srt_artifact(source_artifact_path):
    """Return True when the transcription step reused an existing SRT artifact."""
    return bool(source_artifact_path and source_artifact_path.endswith(".srt"))


def _clear_cuda_cache_if_available():
    """Proactively clear CUDA cache before heavy translation model loads."""
    gc.collect()
    torch_module = _get_torch_module()
    if torch_module is not None and hasattr(torch_module, "cuda") and torch_module.cuda.is_available():
        torch_module.cuda.empty_cache()


@telemetry.stage("translation")
def _run_translation_step(segments, src_lang, model_mgr, pipeline_context):
    """Run translation stage and return True when it completes successfully."""
    target = {
        "folder": pipeline_context["folder"],
        "base_name": pipeline_context["base_name"],
        "reuse_outputs": not pipeline_context.get("input_changed", False),
    }
    run_status.enter(run_phases.TRANSLATE)
    try:
        model_mgr.offload_whisper()
        model_mgr.offload_asr()
        model_mgr.offload_separator()
        _clear_cuda_cache_if_available()
        translate_segments(segments, src_lang, model_mgr, target)
        return True
    except (RuntimeError, OSError, ValueError) as e:
        log(f"Translation failed: {e}", "ERROR")
        return False


def _process_video_pipeline(video_path, model_mgr, pipeline_context):
    """Run transcription, translation, and muxing stages for one video."""
    utils.init_console()
    forced_lang = pipeline_context["forced_lang"]
    forced_prompt = pipeline_context["forced_prompt"]
    folder = pipeline_context["folder"]
    base_name = pipeline_context["base_name"]
    input_changed = pipeline_context.get("input_changed", False)

    transcription_context = _build_transcription_context(folder, base_name, video_path, input_changed)
    segments, src_lang, source_artifact_path = _obtain_segments(
        transcription_context,
        model_mgr,
        forced_lang,
        forced_prompt,
    )

    if not segments:
        log("No speech detected.", "WARNING")
        return [], None, None

    src_srt_path = _prepare_source_srt_path(folder, base_name, src_lang, source_artifact_path, segments)
    if src_srt_path is None:
        return None, None, None

    if not _run_translation_step(segments, src_lang, model_mgr, pipeline_context):
        return None, None, None
    finalized_output_path = _finalize_video_processing(video_path, folder, base_name, src_lang, src_srt_path)
    if not finalized_output_path:
        return None, None, None
    return segments, src_lang, finalized_output_path


@telemetry.stage("file")
def process_video(video_path, model_mgr, forced_lang=None, forced_prompt=None):
    """Orchestrates the full processing pipeline for a single video."""
    config.load_config(OPTIMIZER, log)
    folder = os.path.dirname(video_path) or "."
    output_path, _source_srt_path, base_name = _get_output_filenames(video_path, folder, None)

    # Check if this video is already done
    if os.path.exists(output_path):
        log(f"  [Skip] Output already exists: {output_path}", "INFO")
        _finish_temp_hygiene(folder, base_name, os.path.basename(video_path), ([], None, output_path))
        return None, None, output_path

    result = (None, None, None)
    try:
        # Hold the input open so the resume decision, FFprobe and FFmpeg all see the file
        # validated here, not whatever the pathname resolves to later.
        with bind_input(video_path):
            run_status.know_length(lambda: utils.get_audio_duration(video_path))
            # Resume state must belong to this exact input, not an earlier file of the same name.
            binding = workdir.bind_work_dir_to_source(folder, base_name, video_path)
            pipeline_context = {
                "forced_lang": forced_lang,
                "forced_prompt": forced_prompt,
                "folder": folder,
                "base_name": base_name,
                "output_path": output_path,
                "input_changed": binding == workdir.BIND_CHANGED,
            }
            result = _process_video_pipeline(video_path, model_mgr, pipeline_context)
        return result

    except (RuntimeError, OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as e:
        log(f"Processing failed for {video_path}: {e}", "ERROR")
        return None, None, None

    finally:
        _finish_temp_hygiene(folder, base_name, os.path.basename(video_path), result)


def _finish_temp_hygiene(folder, base_name, video_filename, result):
    """Remove every temp artifact once a video is finished; keep it for resume otherwise.

    A finished video is one that was muxed, skipped because its output already
    exists, or found to contain no speech. Anything else (a failure, Ctrl+C,
    or an exception) leaves the work directory in place so the next run can
    resume from the last completed stage.
    """
    if utils.classify_batch_result(result) == "failed":
        if workdir.work_dir_exists(folder, base_name):
            log(f"  [Temp] Keeping {workdir.work_dir_path(folder, base_name)} so the next run can resume.", "INFO")
        return
    utils.cleanup_temp_files(folder, base_name, video_filename)
    if workdir.purge_work_dir(folder, base_name):
        log("  [Temp] Work directory removed; no temporary files left behind.", "DEBUG")


def parse_cli_args(cli_args=None):
    """Parses command line arguments for the application."""
    return cli.parse(cli_args)


def _chosen_inputs(args):
    """The files and folders named on the command line, or typed at the prompt when none are."""
    named = cli.selected(args)
    if not named:
        return [cli.Selected(path, None) for path in utils.prompt_input_paths()]
    return [cli.Selected(utils.resolve_input_path(item.path), item.root) for item in named]


def _collect_inputs(chosen):
    """Every video of the chosen inputs, each once; a missing input is an error only when it leaves none."""
    found, missing = {}, None
    for item in chosen:
        try:
            found.update(dict.fromkeys(utils.collect_video_files(item.path)))
        except FileNotFoundError as error:
            missing = error
    if missing is not None and not found:
        raise missing
    return list(found)


def _root_of(item):
    """The folder a chosen input stands for."""
    return item.root or (item.path if os.path.isdir(item.path) else os.path.dirname(item.path))


def get_input_files(parsed_args=None):
    """Parses command line args or prompts user for input."""
    args = parsed_args if parsed_args is not None else parse_cli_args()

    if args.cpu:
        force_cpu_only_env()

    chosen = _chosen_inputs(args)
    files = _collect_inputs(chosen)
    # Everything below the selected folders is opened without following links at bind time.
    set_input_root(*dict.fromkeys(map(_root_of, chosen)))

    return files, args.lang, args.prompt


def setup_environment():
    """Global setup for multiprocessing and signals."""
    bootstrap_cpu_env()
    multiprocessing.freeze_support()
    utils.init_console()
    utils.setup_signal_handlers()


def _report_state(status, process_result):
    """What the text interface is told about a finished file; one whose output was there already counts as done."""
    states = {"succeeded": run_report.DONE, "no_speech": run_report.NO_SPEECH}
    if status in states:
        return states[status]
    return run_report.ALREADY if isinstance(process_result, tuple) and process_result[-1] else run_report.FAILED


def _process_batch_video(video_path, index, total_files, process_context):
    """Process one video in a batch and return status plus per-file metrics."""
    model_mgr, forced_lang, forced_prompt = process_context
    print(f"\n[{index + 1}/{total_files}] Processing: {video_path}")
    start_time = time.time()
    run_status.start_file(video_path)
    # Keep one descriptor bound for the whole item so the summary probe reads the same
    # file as the pipeline; an unbindable input is reported by process_video itself.
    with bind_input(video_path, strict=False) as bound:
        process_result = process_video(video_path, model_mgr, forced_lang, forced_prompt)
        status = utils.classify_batch_result(process_result)
        elapsed_seconds = time.time() - start_time
        # A rejected input is never probed, not even for the summary line.
        summary_message, media_seconds, item_stats = utils.build_file_summary(video_path, elapsed_seconds, status, probe=bound is not None)
    telemetry.event("file_finished", elapsed_seconds=elapsed_seconds, media_seconds=media_seconds, **{status: 1})
    log(summary_message, "INFO")
    run_status.end_file(video_path, _report_state(status, process_result))
    return status, media_seconds, item_stats


def process_video_batch(video_files, model_mgr, forced_lang, forced_prompt):
    """Processes a list of video files."""
    batch_start_time = time.time() if len(video_files) > 1 else None
    process_context = (model_mgr, forced_lang, forced_prompt)
    total_media_seconds = 0.0
    counters = {"succeeded": 0, "no_speech": 0, "failed": 0}
    file_stats = []

    for i, video_path in enumerate(video_files):
        status, media_seconds, item_stats = _process_batch_video(
            video_path,
            i,
            len(video_files),
            process_context,
        )
        counters[status] += 1
        total_media_seconds += media_seconds
        file_stats.append(item_stats)

    utils.log_batch_summary(
        len(video_files),
        counters,
        total_media_seconds,
        batch_start_time,
        file_stats,
    )


def _show_startup_banner(args):
    """Detect hardware and print the startup banner before any input handling.

    Torch is imported at module load, so detection here is cheap. Running it
    up front keeps the banner the first thing a user sees while still leaving
    the expensive engine initialization behind the input checks.
    """
    if args.cpu:
        force_cpu_only_env()
    # Before the first config load, and kept apart from it: process_video reloads config per input.
    asr_settings.set_cli_override(args.asr)
    # Load config first so a performance.max_vram_usage_gb cap shows in the banner's profile.
    config.load_config(OPTIMIZER, lambda message, level="INFO", **_kwargs: log(message, level, to_console=False))
    models.OPTIMIZER.detect_hardware(verbose=False)
    utils.print_banner(models.OPTIMIZER)


@telemetry.session("pipeline")
def main():
    """Initialize environment and process all discovered videos."""
    setup_environment()
    args = parse_cli_args()
    parent_watch.start_watchdog(stop_for_lost_parent)

    _show_startup_banner(args)

    try:
        video_files, forced_lang, forced_prompt = get_input_files(args)
    except FileNotFoundError:
        # file_utils already logs the CRITICAL "Path not found" message; just
        # exit cleanly instead of letting the traceback surface to the user.
        sys.exit(1)

    if not video_files:
        log("No video files found.", "WARNING")
        sys.exit(0)

    log(f"Found {len(video_files)} videos to process.", "INFO")
    with run_status.tracked(video_files, config.USE_VOCAL_SEPARATION, len(config.TARGET_LANGUAGES)):
        _run_batch(video_files, forced_lang, forced_prompt)

    print("\n[Done] All tasks completed.")


def _run_batch(video_files, forced_lang, forced_prompt):
    """Load the engine and process the videos."""
    print("[AI ENGINE INITIALIZATION]")
    _render_init_progress(0, INIT_TOTAL_STEPS, "Starting", "RUN")
    init_ai_engine()

    model_mgr = ModelManager()
    process_video_batch(video_files, model_mgr, forced_lang, forced_prompt)


if __name__ == "__main__":
    main()
