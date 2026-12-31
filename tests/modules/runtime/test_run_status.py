"""What a run reports to the interface: steps, percentage, time left (run_phases.py, run_report.py, run_status.py)."""

import json
import unittest

import pytest

from modules.runtime import logging_utils, progress, run_phases, run_report, run_status
from modules.runtime.run_phases import MUX, PREPARE, SEPARATE, TRANSCRIBE, TRANSLATE

CHECK = unittest.TestCase()


class Clock:
    """Seconds the test moves on."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture(name="clock")
def _clock():
    return Clock()


def test_a_plan_has_the_steps_the_settings_ask_for():
    CHECK.assertEqual([step.name for step in run_phases.plan(True, 3)], [PREPARE, SEPARATE, TRANSCRIBE, TRANSLATE, MUX])
    CHECK.assertEqual([step.name for step in run_phases.plan(False, 0)], [PREPARE, TRANSCRIBE, MUX])


def test_a_skipped_step_is_left_out_and_steps_never_go_back(clock):
    phases = run_phases.Phases(100.0, run_phases.plan(True, 3), clock)
    clock.now = 2.0
    phases.begin(TRANSLATE)
    phases.begin(TRANSCRIBE)
    phases.begin("unknown")
    rows = {row["text"]: row["state"] for row in phases.overview()}
    CHECK.assertEqual(rows, {"Preparing": "done", "Translating the subtitles": "running", "Writing the video": "waiting"})


def test_the_time_left_follows_a_steps_own_progress(clock):
    phases = run_phases.Phases(100.0, run_phases.plan(False, 0), clock)
    phases.begin(TRANSCRIBE)
    clock.now = 50.0
    phases.own_progress(0.5)
    mux = phases.left() - 50.0
    CHECK.assertTrue(0.0 < mux < 5.0)
    clock.now = 60.0
    CHECK.assertEqual(phases.left() - 40.0, pytest.approx(mux, abs=2.0))


def test_a_slow_machine_makes_the_steps_to_come_longer(clock):
    phases = run_phases.Phases(100.0, run_phases.plan(True, 3), clock)
    before = phases.left()
    clock.now = 300.0
    CHECK.assertGreater(phases.pace(), 5.0)
    CHECK.assertGreater(phases.left(), before)
    phases.begin(TRANSCRIBE)
    CHECK.assertGreater(phases.pace(), 5.0)


def test_durations_in_words():
    CHECK.assertEqual([run_phases.format_duration(seconds) for seconds in (-1, 61.9, 3661)], ["0:00:00", "0:01:01", "1:01:01"])


@pytest.fixture(name="run")
def _run(tmp_path, monkeypatch):
    """A tracked run of two files; gives its report on asking."""
    files = [str(tmp_path / name) for name in ("a.mp4", "b.mp4")]
    for file in files:
        with open(file, "wb") as target:
            target.write(b"0" * 1000)
    report = tmp_path / "private" / "report.json"
    report.parent.mkdir()
    monkeypatch.setenv(run_report.REPORT_ENV, str(report))
    monkeypatch.setattr(run_status, "POLL_S", 30.0)
    with run_status.tracked(files, True, 3):

        def read():
            run_status._ACTIVE["run"].publish()
            return run_report.read(report)

        yield files, read


def test_a_file_from_start_to_end(run):
    files, read = run
    CHECK.assertEqual([item["state"] for item in read()["files"]], ["queued", "queued"])
    run_status.start_file(files[0])
    run_status.know_length(lambda: 60)
    run_status.enter(TRANSCRIBE)
    data = read()
    CHECK.assertEqual((data["activity"], data["file"]["length_s"], data["fraction"] < 0.99), ("Writing down the speech", 60.0, True))
    run_status.end_file(files[0], run_report.DONE)
    data = read()
    CHECK.assertEqual((data["file"], data["files"][0]["state"], data["left_s"] > 0), (None, "done", True))
    CHECK.assertGreaterEqual(data["files"][0]["took_s"], 0)


def test_an_error_is_the_reason_of_the_file_under_way(run):
    files, read = run
    logging_utils.log("nobody's", "ERROR", to_console=False)
    run_status.start_file(files[0])
    logging_utils.log("only a warning", "WARNING", to_console=False)
    logging_utils.log("no sound", "ERROR", to_console=False)
    CHECK.assertEqual([item["reason"] for item in read()["files"]], ["no sound", ""])


def test_a_length_that_cannot_be_measured_is_no_news(run):
    files, read = run
    run_status.know_length(lambda: 5)
    run_status.start_file(files[0])
    run_status.know_length(lambda: int("x"))
    run_status.know_length(lambda: 0)
    CHECK.assertIs(read()["file"]["length_s"], None)


def test_the_bars_of_the_run_measure_its_steps(run, capsys):
    files, read = run
    run_status.start_file(files[0])
    run_status.enter(TRANSCRIBE)
    current = run_status._ACTIVE["run"].current.phases
    progress.print_progress_bar(3, 4, prefix="  [Whisper] Transcribing")
    CHECK.assertEqual(current._own[0], 0.75)
    progress.print_progress_bar(1, 4, prefix="  [Finalizing] Muxing Video")
    progress.print_progress_bar(1, 4, prefix="  [Init]")
    CHECK.assertEqual(current._own[0], 0.75)
    CHECK.assertTrue(capsys.readouterr().out)
    CHECK.assertEqual(read()["activity"], "Writing down the speech")


def _as_worker(monkeypatch, prefix, done, total):
    """What the translation process does with its bar: it inherits the variable, and tracks no run itself."""
    with monkeypatch.context() as inner:
        inner.setattr(run_status, "_ACTIVE", {})
        run_status.note_bar(prefix, done, total)


def test_the_translation_process_says_which_language_it_is_at(run, monkeypatch):
    files, read = run
    run_status.start_file(files[0])
    run_status.enter(TRANSLATE)
    _as_worker(monkeypatch, "  [Translate Pivot] English", 1, 2)
    CHECK.assertEqual(read()["activity"], "Translating the subtitles")
    _as_worker(monkeypatch, "  [Translate 2/4] Chinese (Simplified) (zho_Hans)", 1, 2)
    CHECK.assertEqual(read()["activity"], "Translating the subtitles: Chinese, 2 of 4")
    CHECK.assertEqual(run_status._ACTIVE["run"].current.phases._own[0], 0.375)
    run_status.enter(MUX)
    CHECK.assertEqual(read()["activity"], "Writing the video")


def test_nothing_is_tracked_in_the_plain_console(monkeypatch, tmp_path):
    monkeypatch.delenv(run_report.REPORT_ENV, raising=False)
    monkeypatch.delenv(run_status.WORKER_ENV, raising=False)
    with run_status.tracked(["a.mp4"], True, 1):
        run_status.start_file("a.mp4")
        run_status.know_length(lambda: pytest.fail("measured"))
        run_status.enter(MUX)
        run_status.note_bar("Muxing", 1, 0)
        run_status.note_share(MUX, 1, 0)
        run_status.end_file("a.mp4", "done")
    CHECK.assertFalse(list(tmp_path.iterdir()))


def test_a_run_without_a_file_under_way(run):
    files, read = run
    run_status.enter(MUX)
    run_status.note_share(MUX, 1, None)
    run_status.end_file(files[1], run_report.FAILED)
    CHECK.assertIs(read()["file"], None)


def test_the_heartbeat_publishes(monkeypatch, tmp_path):
    published = []
    answers = iter([False, True])
    run = type("R", (), {"publish": lambda self: published.append(self)})()
    run_status._beat(run, type("E", (), {"wait": lambda self, _s: next(answers)})())
    CHECK.assertEqual(published, [run])
    CHECK.assertEqual(run_status._size(tmp_path / "gone"), 0)


def test_a_report_that_cannot_be_written_or_read(tmp_path):
    run_report.Report(tmp_path / "no" / "report.json", ["a"]).write()
    (tmp_path / "list.json").write_text(json.dumps([1]), encoding="utf-8")
    CHECK.assertTrue(run_report.read(tmp_path / "gone.json") == run_report.read(tmp_path / "list.json") == {})


def test_an_old_worker_file_that_stays_is_not_heard_again(run, monkeypatch):
    files, read = run
    run_status.start_file(files[0])
    _as_worker(monkeypatch, "  [Translate 2/4] French (fra_Latn)", 1, 2)

    def denied(_path, missing_ok):
        raise PermissionError(f"in use {missing_ok}")

    monkeypatch.setattr(run_status.Path, "unlink", denied)
    run_status.enter(TRANSLATE)
    CHECK.assertEqual(read()["activity"], "Translating the subtitles")
