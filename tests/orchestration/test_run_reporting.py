"""What the plain app tells the text interface, and several inputs at once (auto_subtitle.py)."""

import json
import os
import subprocess
import unittest
from argparse import Namespace
from unittest.mock import MagicMock

import pytest

import auto_subtitle
from modules.configuration import cli
from modules.media import file_utils, input_binding
from modules.runtime import run_report, run_status

CHECK = unittest.TestCase()


@pytest.fixture(name="videos")
def _videos(tmp_path):
    files = [tmp_path / "one" / "a.mp4", tmp_path / "two" / "b.mp4"]
    for file in files:
        file.parent.mkdir()
        file.write_bytes(b"0")
    yield files
    input_binding.set_input_root(None)


@pytest.mark.parametrize(
    ("status", "result", "state"),
    [
        ("succeeded", ([1], "en", "out"), run_report.DONE),
        ("no_speech", ([], None, None), run_report.NO_SPEECH),
        ("failed", (None, None, "out"), run_report.ALREADY),
        ("failed", (None, None, None), run_report.FAILED),
        ("failed", None, run_report.FAILED),
    ],
)
def test_the_state_of_a_finished_file(status, result, state):
    CHECK.assertEqual(auto_subtitle._report_state(status, result), state)


def test_a_batch_reports_each_file(videos, monkeypatch, tmp_path):
    report = tmp_path / "report.json"
    monkeypatch.setenv(run_report.REPORT_ENV, str(report))
    results = iter([([1], "en", "out"), (None, None, None)])
    monkeypatch.setattr(auto_subtitle, "process_video", lambda *_args: next(results))
    monkeypatch.setattr(auto_subtitle, "init_ai_engine", lambda: None)
    monkeypatch.setattr(auto_subtitle, "ModelManager", MagicMock())
    monkeypatch.setattr(auto_subtitle.utils, "build_file_summary", lambda *_args, **_options: ("done", 1.0, {}))
    monkeypatch.setattr(auto_subtitle.utils, "log_batch_summary", lambda *_args: None)
    files = [str(video) for video in videos]
    with run_status.tracked(files, False, 1):
        auto_subtitle._run_batch(files, None, None)
    data = json.loads(report.read_text(encoding="utf-8"))
    CHECK.assertEqual([item["state"] for item in data["files"]], ["done", "failed"])
    CHECK.assertEqual(data["fraction"], 1.0)


def test_several_inputs_keep_a_root_each(videos):
    args = cli.parse([str(videos[0]), str(videos[1].parent), str(videos[0])])
    files, _lang, _prompt = auto_subtitle.get_input_files(args)
    CHECK.assertEqual(files, [str(video) for video in videos])
    for video in videos:
        CHECK.assertEqual(input_binding._split_trusted(str(video)), (os.path.realpath(video.parent), [video.name]))


def test_the_interfaces_list_keeps_the_chosen_folder(videos, tmp_path):
    listed = tmp_path / "files.json"
    cli.write_list(listed, [Namespace(path=videos[0], root=tmp_path)])
    files, _lang, _prompt = auto_subtitle.get_input_files(cli.parse(["--files-from", str(listed)]))
    CHECK.assertEqual(files, [str(videos[0])])
    CHECK.assertEqual(input_binding._split_trusted(files[0])[1], ["one", "a.mp4"])


def test_one_missing_input_does_not_stop_the_others(videos, monkeypatch):
    said = []
    monkeypatch.setattr(file_utils, "log", lambda message, _level: said.append(message))
    files, _lang, _prompt = auto_subtitle.get_input_files(cli.parse(["gone.mp4", str(videos[0])]))
    CHECK.assertEqual(files, [str(videos[0])])
    CHECK.assertIn("gone.mp4", said[0])
    with pytest.raises(FileNotFoundError):
        auto_subtitle.get_input_files(cli.parse(["gone.mp4"]))


def test_several_files_dropped_on_the_prompt(videos, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _prompt: " ".join(f'"{video}"' for video in videos))
    files, _lang, _prompt = auto_subtitle.get_input_files(cli.parse([]))
    CHECK.assertEqual(files, [str(video) for video in videos])
    CHECK.assertEqual(file_utils.resolve_input_path(None), str(videos[0]))


def test_the_innermost_chosen_folder_is_the_trusted_one(tmp_path):
    inner = tmp_path / "inner"
    inner.mkdir()
    input_binding.set_input_root(tmp_path, inner, None)
    try:
        CHECK.assertEqual(input_binding._split_trusted(str(inner / "a.mp4")), (os.path.realpath(inner), ["a.mp4"]))
        CHECK.assertEqual(input_binding._split_trusted(str(tmp_path / "b" / "c.mp4"))[1], ["b", "c.mp4"])
    finally:
        input_binding.set_input_root(None)


def test_a_damaged_video_fails_alone_and_says_why(videos, monkeypatch):
    said = []

    def refuse(*_args, **_options):
        raise subprocess.CalledProcessError(183, ["ffmpeg"])

    monkeypatch.setattr("modules.media.ffmpeg_utils.run_ffmpeg_progress", refuse)
    monkeypatch.setattr("modules.media.ffmpeg_utils.get_audio_duration", lambda _path: 0.0)
    monkeypatch.setattr(auto_subtitle, "log", lambda message, *_args: said.append(message))
    monkeypatch.setattr(auto_subtitle.config, "load_config", lambda *_args: True)
    monkeypatch.setattr(auto_subtitle.config, "USE_VOCAL_SEPARATION", False)
    CHECK.assertEqual(auto_subtitle.process_video(str(videos[0]), MagicMock()), (None, None, None))
    CHECK.assertIn("FFmpeg could not read its sound (exit status 183)", "".join(said))


def test_a_failed_mux_is_no_crash(videos, monkeypatch):
    def refuse(*_args):
        raise subprocess.CalledProcessError(1, ["ffmpeg"])

    monkeypatch.setattr(auto_subtitle, "_run_mux", refuse)
    CHECK.assertIs(auto_subtitle.embed_subtitles(str(videos[0]), [("a.srt", "en", "English")]), None)
