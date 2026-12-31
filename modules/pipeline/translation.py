"""Translation orchestration, pivot pass, and isolated worker coordination."""

import gc
import json
import os
import subprocess
import sys
import time
from typing import Any

from modules import utils, workdir
from modules.configuration import config
from modules.media.input_binding import bind_input, is_link, media_source, open_bound_input
from modules.runtime import parent_watch
from modules.runtime.optional_imports import load_optional_torch
from modules.safe_io import atomic_text_writer
from modules.utils import log

torch: Any | None = load_optional_torch()


def _identify_missing_targets(src_lang, folder, base_name, reuse_outputs=True, source_data=None):
    """Identifies which languages still need translation.

    ``reuse_outputs=False`` redoes every target: the SRT files beside the video
    were produced for a different input that carried the same name. With
    ``source_data`` an existing target is only kept while its cues still match
    the source's count and millisecond timings (a re-transcription, e.g. with
    another ASR engine, makes it stale).
    """
    all_targets = [lang for lang in config.TARGET_LANGUAGES if lang != src_lang]
    if not all_targets:
        return [], 0

    if reuse_outputs:
        missing_langs, skipped_count = _scan_target_language_states(all_targets, folder, base_name, source_data)
    else:
        missing_langs, skipped_count = list(all_targets), 0

    # User Request: Show summary at start
    log(f"  [Translate] Summary: {len(all_targets)} Total | {len(missing_langs)} To Do | {skipped_count} Skipped", "INFO")
    return missing_langs, skipped_count


def _scan_target_language_states(all_targets, folder, base_name, source_data=None):
    """Scan target language outputs and return pending languages plus skip count."""
    missing_langs = []
    skipped_count = 0
    for lang in all_targets:
        is_missing, was_skipped = _classify_target_language_state(lang, folder, base_name, source_data)
        if was_skipped:
            skipped_count += 1
        if is_missing:
            missing_langs.append(lang)
    return missing_langs, skipped_count


def _verify_bound_target_srt(lang_srt_path, lang, source_data):
    """Verify bound target SRT cues against current source data."""
    try:
        with bind_input(lang_srt_path) as bound:
            if bound is None:
                log(f"  [Translate] Could not bind {lang} SRT {lang_srt_path}. Re-doing.", "WARNING")
                return True, False
            source = media_source(lang_srt_path)[0]
            parsed_segments = utils.parse_srt(source)
            if not parsed_segments:
                log(f"  [Translate] Found invalid/corrupt SRT for {lang}. Re-doing.", "WARNING")
                return True, False
            if _is_stale_srt(source, source_data, parsed_segments):
                log(f"  [Translate] {lang} subtitles do not match the current source timings (re-transcribed?). Re-doing.", "WARNING")
                return True, False
            return False, True
    except (OSError, ValueError) as e:
        log(f"  [Translate] Could not bind {lang} SRT {lang_srt_path}: {e}. Re-doing.", "WARNING")
        return True, False


def _classify_target_language_state(lang, folder, base_name, source_data=None):
    """Return whether translation is missing and whether an existing output was skipped as valid."""
    lang_srt_path = os.path.join(folder, f"{base_name}.{lang}.srt")
    if not os.path.exists(lang_srt_path):
        return True, False

    if is_link(lang_srt_path):
        log(f"  [Translate] Refusing linked {lang} SRT: {lang_srt_path}. Re-doing.", "WARNING")
        return True, False

    return _verify_bound_target_srt(lang_srt_path, lang, source_data)


def _is_stale_srt(srt_path, source_data, parsed_segments=None):
    """True when the SRT's cue count or millisecond timings differ from ``source_data`` (None: not checked)."""
    if source_data is None:
        return False
    cues = parsed_segments if parsed_segments is not None else utils.parse_srt(srt_path)
    return not _same_timings(cues, source_data)


def _same_timings(cues, source_data):
    """True when ``cues`` carry exactly the source's cue count and SRT (millisecond) timestamps."""
    if len(cues) != len(source_data):
        return False
    return all(_timing_key(cue.start, cue.end) == _timing_key(item["start"], item["end"]) for cue, item in zip(cues, source_data))


def _timing_key(start, end):
    """The start and end exactly as an SRT file stores them."""
    return utils.format_timestamp(start), utils.format_timestamp(end)


def _temp_output_path(folder, base_name, lang):
    """Return the worker output JSON path for ``lang`` inside the per-video work directory."""
    return os.path.join(workdir.work_dir_path(folder, base_name), f".temp_output.{base_name}.{lang}.json")


def _prepare_source_data(segments):
    """Filters valid segments and prepares data structure for translation."""
    valid_segments = [s for s in segments if s.text.strip()]
    source_data = [{"text": s.text.strip(), "start": s.start, "end": s.end} for s in valid_segments]
    return valid_segments, source_data


def _process_completed_output(output_file, lang, segments, folder, base_name):
    """Helper to process a single completed translation file."""
    try:
        translated_lines = _load_translation_output_with_retry(output_file)

        # Save SRT
        if len(translated_lines) == len(segments):
            lang_srt_path = os.path.join(folder, f"{base_name}.{lang}.srt")
            utils.save_translated_srt(segments, translated_lines, lang_srt_path, scratch_dir=workdir.work_dir_path(folder, base_name))
            log(f"  [Success] Saved {lang} subtitles.")

            # Success - return True to indicate completion
            return True

        log(f"  [Error] Mismatch for {lang}: {len(translated_lines)} vs {len(segments)}", "ERROR")
        return False

    except (OSError, RuntimeError, json.JSONDecodeError) as e:
        log(f"  [Error] Failed to process realtime output for {lang}: {e}", "ERROR")
        return False


def _read_work_file(path):
    """Return the bytes of a work-directory file opened without following links.

    The work directory sits in the untrusted input folder; a link planted at a
    worker output or the manifest name must never be read through.
    """
    bound = open_bound_input(path)
    file_handle = os.fdopen(bound.fd, "rb")
    bound.fd = None
    with file_handle:
        return file_handle.read()


def _load_translation_output_with_retry(output_file, retries=3, sleep_seconds=0.1):
    """Load translation JSON output with short retries for writer race conditions."""
    for _ in range(retries):
        try:
            return json.loads(_read_work_file(output_file))
        except (OSError, json.JSONDecodeError):
            time.sleep(sleep_seconds)
    raise RuntimeError(f"Could not read {output_file}")


def _wait_worker_tick(proc):
    """Return True when worker has exited; False when still running after timeout."""
    timeout_expired = getattr(subprocess, "TimeoutExpired", TimeoutError)
    if not (isinstance(timeout_expired, type) and issubclass(timeout_expired, BaseException)):
        timeout_expired = TimeoutError

    try:
        proc.wait(timeout=0.1)
        return True
    except (TimeoutError, timeout_expired):
        return False


def _scan_pending_outputs(pending, folder, base_name, segments):
    """Process currently available worker outputs and return remaining pending languages."""
    for lang in pending.copy():
        output_file = _temp_output_path(folder, base_name, lang)

        if not os.path.exists(output_file):
            continue

        success = _process_completed_output(output_file, lang, segments, folder, base_name)
        if success:
            pending.remove(lang)
            if os.path.exists(output_file):
                os.remove(output_file)

    return pending


def _poll_translation_results(proc, missing_langs, folder, base_name, segments):
    """Helper to poll for real-time translation results."""
    # Convert list to set for O(1) lookups
    pending = set(missing_langs)

    while proc.poll() is None:
        if _wait_worker_tick(proc):
            break

        pending = _scan_pending_outputs(pending, folder, base_name, segments)

        time.sleep(0.1)

    return _flush_pending_outputs_after_exit(pending, folder, base_name, segments)


def _flush_pending_outputs_after_exit(pending, folder, base_name, segments):
    """Process remaining worker outputs once after worker exit."""
    for lang in pending.copy():
        if _flush_single_pending_language(lang, folder, base_name, segments):
            pending.discard(lang)

    return pending


def _flush_single_pending_language(lang, folder, base_name, segments):
    """Flush one pending translation output and return True only on success."""
    output_file = _temp_output_path(folder, base_name, lang)
    if not os.path.exists(output_file):
        return False

    success = _process_completed_output(output_file, lang, segments, folder, base_name)
    if success and os.path.exists(output_file):
        _safe_remove(output_file)
    return success


def _safe_remove(file_path):
    """Remove a temporary file when it exists."""
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass


def _build_pivot_source_data_from_segments(segments):
    """Convert parsed subtitle segments into worker pivot JSON payload."""
    return [{"text": segment.text.strip(), "start": segment.start, "end": segment.end} for segment in segments if segment.text.strip()]


def _read_bound_pivot_srt(pivot_srt_path, source_data):
    """Bind candidate pivot SRT, validate against source data, and extract cues."""
    try:
        with bind_input(pivot_srt_path) as bound:
            if bound is None:
                log(f"  [Translate] Could not bind English pivot SRT {pivot_srt_path}", "WARNING")
                return None
            source = media_source(pivot_srt_path)[0]
            parsed_segments = utils.parse_srt(source)
            if not parsed_segments:
                return None
            if _is_stale_srt(source, source_data, parsed_segments):
                log("  [Translate] English pivot SRT does not match the current source timings; translating a new pivot.", "WARNING")
                return None
            return _build_pivot_source_data_from_segments(parsed_segments)
    except (OSError, ValueError) as e:
        log(f"  [Translate] Could not bind English pivot SRT {pivot_srt_path}: {e}", "WARNING")
        return None


def _load_reusable_pivot_srt_data(folder, base_name, source_data=None):
    """Load an existing valid English pivot SRT when available and, given ``source_data``, still aligned with it."""
    pivot_srt_path = os.path.join(folder, f"{base_name}.en.srt")
    if not os.path.exists(pivot_srt_path):
        return None
    if is_link(pivot_srt_path):
        log(f"  [Translate] Refusing linked English pivot SRT: {pivot_srt_path}", "WARNING")
        return None
    return _read_bound_pivot_srt(pivot_srt_path, source_data)


def _build_pivot_config(worker_context, common_input, temp_files):
    """Build optional pivot job metadata for non-English sources."""
    if worker_context["src_lang"] == "en":
        return None, worker_context["src_code"], common_input

    folder = worker_context["folder"]
    base_name = worker_context["base_name"]
    missing_langs = worker_context["missing_langs"]
    pivot_output = os.path.join(workdir.work_dir_path(folder, base_name), f"{base_name}.pivot_pivoted.json")
    temp_files.append(pivot_output)

    reuse = worker_context.get("reuse_outputs", True)
    pivot_srt_data = _load_reusable_pivot_srt_data(folder, base_name, worker_context.get("source_data")) if reuse else None
    if pivot_srt_data:
        with atomic_text_writer(pivot_output) as file_handle:
            json.dump(pivot_srt_data, file_handle, ensure_ascii=False)
        log("  [Translate] Reusing existing English pivot SRT.", "INFO")
        return None, config.TARGET_LANGUAGES.get("en", {"code": "eng_Latn"})["code"], pivot_output

    pivot_src_code = worker_context["src_code"]
    pivot_tgt_code = config.TARGET_LANGUAGES.get("en", {"code": "eng_Latn"})["code"]

    pivot_config = {
        "input": common_input,
        "output": pivot_output,
        "src_code": pivot_src_code,
        "tgt_code": pivot_tgt_code,
        "emit_en_output": "en" in missing_langs,
    }

    if pivot_config["emit_en_output"]:
        en_output_file = _temp_output_path(folder, base_name, "en")
        temp_files.append(en_output_file)
        pivot_config["en_output"] = en_output_file
        _safe_remove(en_output_file)

    return pivot_config, pivot_tgt_code, pivot_output


def _build_manifest_jobs(worker_context, source_code_for_jobs, input_file, pivot_config, temp_files):
    """Build translation jobs for all target languages still pending."""
    jobs = []
    source_lang_for_jobs = config.nllb_to_iso(source_code_for_jobs)

    for lang in worker_context["missing_langs"]:
        if pivot_config and lang == "en":
            continue

        output_file = _temp_output_path(worker_context["folder"], worker_context["base_name"], lang)
        temp_files.append(output_file)
        _safe_remove(output_file)

        lang_info = config.TARGET_LANGUAGES[lang]
        jobs.append(
            {
                "lang": lang,
                "label": lang_info.get("label", lang),
                "tgt_code": lang_info["code"],
                "src_code": source_code_for_jobs,
                "src_lang": source_lang_for_jobs,
                "input": input_file,
                "output": output_file,
            }
        )

    return jobs


def _create_translation_manifest(worker_context):
    """Creates the job manifest and input files for the worker inside the per-video work directory."""
    folder = worker_context["folder"]
    base_name = worker_context["base_name"]
    work_dir = workdir.ensure_work_dir(folder, base_name)
    common_input = os.path.join(work_dir, f"{base_name}.common_input.json")
    temp_files = [common_input]

    with atomic_text_writer(common_input) as file_handle:
        json.dump(worker_context["source_data"], file_handle, ensure_ascii=False)

    pivot_config, source_code_for_jobs, input_file = _build_pivot_config(worker_context, common_input, temp_files)
    manifest_jobs = _build_manifest_jobs(
        worker_context,
        source_code_for_jobs,
        input_file,
        pivot_config,
        temp_files,
    )

    manifest_path = os.path.join(work_dir, f"{base_name}.manifest.json")
    temp_files.append(manifest_path)

    with atomic_text_writer(manifest_path) as file_handle:
        json.dump({"jobs": manifest_jobs, "pivot": pivot_config}, file_handle, ensure_ascii=False, indent=2)

    return manifest_path, temp_files


def _cleanup_worker_process(proc):
    """Safely terminates the worker process."""
    try:
        if proc.poll() is None:
            log("!   [Cleanup] Terminating orphaned translation worker...", "WARNING")
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            except OSError:
                pass
    finally:
        utils.unregister_subprocess(proc)


def _cleanup_temp_files(temp_files):
    """Removes the worker's temporary files after a successful run.

    They are deliberately kept when the worker fails or is interrupted: the
    pivot output in particular is expensive and is reused on the next run.
    """
    for tf in temp_files:
        if os.path.exists(tf):
            try:
                os.remove(tf)
            except OSError:
                pass


def _send_manifest_to_worker(proc, manifest_path):
    """Write the manifest to the worker's stdin and close it."""
    try:
        proc.stdin.write(_read_work_file(manifest_path))
    finally:
        proc.stdin.close()


def _run_worker_process(worker_context):
    """Spawns and manages the isolated translation worker process."""
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    worker_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "isolated_translator.py")
    manifest_path = worker_context["manifest_path"]
    work_dir = os.path.dirname(manifest_path)
    # The manifest travels on the worker's stdin rather than as a path on its
    # command line, so the worker never opens a filename it was handed.
    cmd = [sys.executable, worker_path, "--batch-stdin", work_dir]

    env = os.environ.copy()
    env["IS_SUBPROCESS"] = "1"
    if env.get(parent_watch.INTERFACE_ENV):
        # Under the text interface the worker watches this process: it must not outlive a run that crashed.
        env[parent_watch.INTERFACE_ENV] = parent_watch.token()
    env["PYTHONPATH"] = _build_worker_pythonpath(env, project_root)
    completed = False
    try:
        with subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE) as proc:
            utils.register_subprocess(proc)
            _send_manifest_to_worker(proc, manifest_path)
            _run_worker_and_collect_results(proc, worker_context)
        completed = True
        _cleanup_post_worker_memory()
    finally:
        _finish_worker_temp_files(worker_context, completed)


def _finish_worker_temp_files(worker_context, completed):
    """Remove worker temp files on success; keep them for resume otherwise."""
    if not completed:
        work_dir = workdir.work_dir_path(worker_context["folder"], worker_context["base_name"])
        log(f"  [Temp] Translation did not finish; keeping resumable files in {work_dir}", "WARNING")
        return
    try:
        _cleanup_temp_files(worker_context["temp_files"])
    except OSError:
        pass


def _run_worker_and_collect_results(proc, worker_context):
    """Poll worker outputs, wait for completion, and perform worker cleanup."""
    try:
        pending = _poll_translation_results(
            proc,
            worker_context["missing_langs"],
            worker_context["folder"],
            worker_context["base_name"],
            worker_context["segments"],
        )
        proc.wait()
        if proc.returncode != 0:
            log(f"!!! Translation worker failed with code {proc.returncode}", "ERROR")
            raise RuntimeError(f"Translation worker failed with code {proc.returncode}")
        if pending:
            unresolved = ", ".join(sorted(pending))
            raise RuntimeError(f"Translation worker exited with unresolved languages: {unresolved}")
    finally:
        _cleanup_worker_process(proc)


def _cleanup_post_worker_memory():
    """Run conservative memory cleanup after translation worker exits."""
    gc.collect()
    if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_worker_pythonpath(env, project_root):
    """Build worker PYTHONPATH that preserves any existing value."""
    existing_pythonpath = env.get("PYTHONPATH")
    if not existing_pythonpath:
        return project_root
    return project_root + os.pathsep + existing_pythonpath


def _execute_translation_workers(*worker_args):
    """Orchestrates the worker processes for each missing language."""
    if len(worker_args) == 1 and isinstance(worker_args[0], dict):
        worker_context = worker_args[0]
    else:
        worker_context = {
            "missing_langs": worker_args[0],
            "source_data": worker_args[1],
            "src_code": worker_args[2],
            "src_lang": config.nllb_to_iso(worker_args[2]),
            "folder": worker_args[3],
            "base_name": worker_args[4],
            "segments": worker_args[5],
        }

    log(f"  [System] Offloading remaining {len(worker_context['missing_langs'])} targets to Batch Worker...")

    manifest_path, temp_files = _create_translation_manifest(
        {
            **worker_context,
            "src_lang": worker_context.get("src_lang", config.nllb_to_iso(worker_context["src_code"])),
        }
    )
    worker_context = {
        **worker_context,
        "manifest_path": manifest_path,
        "temp_files": temp_files,
    }
    _run_worker_process(worker_context)


def translate_segments(segments, src_lang, model_mgr, target):
    """Translates transcription segments into missing target languages.

    ``target`` carries ``folder`` and ``base_name``; ``reuse_outputs`` (default
    True) is False when the SRT files beside the video belong to a different
    input of the same name and must all be regenerated.
    """
    folder, base_name = target["folder"], target["base_name"]
    reuse_outputs = target.get("reuse_outputs", True)
    # The source comes first so existing translations can be checked against its timings.
    valid_segments, source_data = _prepare_source_data(segments)
    missing_langs, _skipped_count = _identify_missing_targets(src_lang, folder, base_name, reuse_outputs, source_data or None)

    if not missing_langs:
        log("  [Skip] All targets completed. Moving to next step.")
        return {}

    # CRITICAL: Offload previous models to prevent VRAM Contention/Shared Memory usage
    # The isolated worker will load NLLB, so we need to clear space in the main process first.
    if model_mgr:
        log("  [System] Offloading Whisper/ASR/Separator to free VRAM for Translation Worker...", level="DEBUG")
        model_mgr.offload_whisper()
        model_mgr.offload_asr()
        model_mgr.offload_separator()

    # PREPARE DATA FOR ISOLATION
    src_code = config.get_nllb_code(src_lang)

    if not source_data:
        log("  [Skip] No valid text to translate.")
        return {}

    _execute_translation_workers(
        {
            "missing_langs": missing_langs,
            "source_data": source_data,
            "src_code": src_code,
            "src_lang": src_lang,
            "folder": folder,
            "base_name": base_name,
            "segments": valid_segments,
            "reuse_outputs": reuse_outputs,
        }
    )
    return {}
