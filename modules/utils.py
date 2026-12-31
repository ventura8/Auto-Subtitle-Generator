"""
Utility module for Auto Subtitle Generator.
Handles logging, timestamps, progress bars, and FFmpeg operations.

This module provides backward compatibility by re-exporting all utilities
that were previously in this file. The implementation has been split into
focused modules for better maintainability.
"""

import importlib
import os
import time

# Re-export FFmpeg utilities
from .media.ffmpeg_utils import (
    FFMPEG_CMD,
    FFPROBE_CMD,
    extract_clean_audio,
    ffmpeg_output,
    get_audio_duration,
    get_ffmpeg_paths,
    run_ffmpeg_progress,
)

# Re-export file utilities
from .media.file_utils import collect_video_files, prompt_input_paths, resolve_input_path

# Re-export hardware utilities
from .media.hardware_utils import get_cpu_name

# Re-export batch summary utilities
from .runtime.batch_summary import build_file_summary, classify_batch_result, log_batch_summary

# Re-export logging utilities
from .runtime.logging_utils import (
    handle_shutdown,
    init_console,
    log,
    print_banner,
    register_subprocess,
    setup_signal_handlers,
    unregister_subprocess,
)

# Re-export progress bar utilities
from .runtime.progress import print_progress_bar

# Re-export SRT I/O utilities
from .subtitles.srt_io import parse_srt, save_srt, save_translated_srt, validate_srt

# Re-export timestamp utilities
from .subtitles.timestamp_utils import format_elapsed_time, format_timestamp, format_total_processing_speed, parse_timestamp


def _get_segment_class():
    """Return the Segment class without a static import to avoid cycles."""
    return importlib.import_module("modules.models").Segment


def cleanup_temp_files(folder, base_name, video_filename):
    """Sweep legacy temp files written beside the video by older releases.

    Current releases keep every temp artifact in the per-video work directory
    (see ``modules.workdir``); this shallow sweep only removes the known
    sidecar names that earlier versions left next to the input video.
    safe_io scratch entries (``.asg-tmp-*``) are deliberately not matched:
    they are owned and removed by their reservation, and this scan must never
    recurse into a directory found in the untrusted input folder.
    """
    for f in os.listdir(folder):
        if _is_temp_file(f, base_name, video_filename):
            path = os.path.join(folder, f)
            for _ in range(3):  # Retry loop for Windows locks
                try:
                    os.remove(path)
                    break
                except OSError:
                    time.sleep(0.5)


TEMP_EXTENSIONS = (".wav", ".mp3", ".json", ".tmp")


def _is_temp_file(filename, base_name, video_filename):
    """Checks if a file is a temporary file related to the video.

    Only filenames this pipeline is known to generate are eligible for
    cleanup. An anonymous "tmp*" file with no extension has no ownership
    evidence and may be unrelated user data, so it is never deleted.
    """
    if filename == video_filename:
        return False
    if filename == f"{base_name}.source_lang.txt":
        return True
    return _has_temp_name_prefix(filename, base_name) and filename.endswith(TEMP_EXTENSIONS)


def _is_known_temp_manifest_or_srt(filename, base_name):
    """Return True if filename matches known manifest or tmp output patterns."""
    known_files = (f"{base_name}.manifest.json", f"{base_name}.common_input.json")
    if filename in known_files:
        return True
    return filename.startswith(f"{base_name}.") and filename.endswith(".tmp")


def _has_temp_name_prefix(filename, base_name):
    """Return True when filename matches known temp naming prefixes."""
    expected_prefix = f"{base_name}_temp"
    if filename.startswith(expected_prefix) and (len(filename) == len(expected_prefix) or filename[len(expected_prefix)] in {"_", "."}):
        return True
    prefixes = (f".temp_output.{base_name}.", f".temp_input.{base_name}")
    if filename.startswith(prefixes):
        return True
    return _is_known_temp_manifest_or_srt(filename, base_name)


def _has_temp_extension(filename):
    """Return True for known temporary media/manifest extensions."""
    return filename.endswith(TEMP_EXTENSIONS)


__all__ = [
    # Logging
    "print_banner",
    "register_subprocess",
    "unregister_subprocess",
    "handle_shutdown",
    "init_console",
    "setup_signal_handlers",
    "log",
    # Progress
    "print_progress_bar",
    # Timestamps
    "format_timestamp",
    "parse_timestamp",
    "format_elapsed_time",
    "format_total_processing_speed",
    # Files
    "collect_video_files",
    "prompt_input_paths",
    "resolve_input_path",
    "cleanup_temp_files",
    # FFmpeg
    "get_ffmpeg_paths",
    "FFMPEG_CMD",
    "FFPROBE_CMD",
    "get_audio_duration",
    "extract_clean_audio",
    "run_ffmpeg_progress",
    "ffmpeg_output",
    # SRT I/O
    "save_srt",
    "save_translated_srt",
    "parse_srt",
    "validate_srt",
    # Batch
    "classify_batch_result",
    "build_file_summary",
    "log_batch_summary",
    # Hardware
    "get_cpu_name",
]
