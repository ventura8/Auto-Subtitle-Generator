"""What a run reports to the interface: steps, percentage, time left (run_phases.py, run_report.py, run_status.py)."""

import json

import pytest

from modules.runtime import progress, run_phases, run_report, run_status
from modules.runtime.run_phases import MUX, PREPARE, SEPARATE, TRANSCRIBE, TRANSLATE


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
    assert [step.name for step in run_phases.plan(True, 3)] == [PREPARE, SEPARATE, TRANSCRIBE, TRANSLATE, MUX]
    assert [step.name for step in run_phases.plan(False, 0)] == [PREPARE, TRANSCRIBE, MUX]


def test_a_skipped_step_is_left_out_and_steps_never_go_back(clock):
    phases = run_phases.Phases(100.0, run_phases.plan(True, 3), clock)
    clock.now = 2.0
    phases.begin(TRANSLATE)
    phases.begin(TRANSCRIBE)
    phases.begin("unknown")
    rows = {row["text"]: row["state"] for row in phases.overview()}
    assert rows == {"Preparing": "done", "Translating the subtitles": "running", "Writing the video": "waiting"}


def test_the_time_left_follows_a_steps_own_progress(clock):
    phases = run_phases.Phases(100.0, run_phases.plan(False, 0), clock)
    phases.begin(TRANSCRIBE)
    clock.now = 50.0
    phases.own_progress(0.5)
    mux = phases.left() - 50.0
    assert 0.0 < mux < 5.0
    clock.now = 60.0
    assert phases.left() - 40.0 == pytest.approx(mux, abs=2.0)


def test_a_slow_machine_makes_the_steps_to_come_longer(clock):
    phases = run_phases.Phases(100.0, run_phases.plan(True, 3), clock)
    before = phases.left()
    clock.now = 300.0
    assert phases.pace() > 5.0
    assert phases.left() > before
    phases.begin(TRANSCRIBE)
    assert phases.pace() > 5.0


def test_durations_in_words():
    assert [run_phases.format_duration(seconds) for seconds in (-1, 61.9, 3661)] == ["0:00:00", "0:01:01", "1:01:01"]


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
    assert [item["state"] for item in read()["files"]] == ["queued", "queued"]
    run_status.start_file(files[0])
    run_status.know_length(lambda: 60)
    run_status.enter(TRANSCRIBE)
    data = read()
    assert (data["activity"], data["file"]["length_s"], data["fraction"] < 0.99) == ("Writing down the speech", 60.0, True)
    run_status.end_file(files[0], run_report.DONE)
    data = read()
    assert (data["file"], data["files"][0]["state"], data["left_s"] > 0) == (None, "done", True)
    assert data["files"][0]["took_s"] >= 0


def test_a_length_that_cannot_be_measured_is_no_news(run):
    files, read = run
    run_status.know_length(lambda: 5)
    run_status.start_file(files[0])
    run_status.know_length(lambda: int("x"))
    run_status.know_length(lambda: 0)
    assert read()["file"]["length_s"] is None


def test_the_bars_of_the_run_measure_its_steps(run, capsys):
    files, read = run
    run_status.start_file(files[0])
    run_status.enter(TRANSCRIBE)
    current = run_status._ACTIVE["run"].current.phases
    progress.print_progress_bar(3, 4, prefix="  [Whisper] Transcribing")
    assert current._own[0] == 0.75
    progress.print_progress_bar(1, 4, prefix="  [Finalizing] Muxing Video")
    progress.print_progress_bar(1, 4, prefix="  [Init]")
    assert current._own[0] == 0.75
    assert capsys.readouterr().out
    assert read()["activity"] == "Writing down the speech"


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
    assert read()["activity"] == "Translating the subtitles"
    _as_worker(monkeypatch, "  [Translate 2/4] Chinese (Simplified) (zho_Hans)", 1, 2)
    assert read()["activity"] == "Translating the subtitles: Chinese, 2 of 4"
    assert run_status._ACTIVE["run"].current.phases._own[0] == 0.375
    run_status.enter(MUX)
    assert read()["activity"] == "Writing the video"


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
    assert not list(tmp_path.iterdir())


def test_a_run_without_a_file_under_way(run):
    files, read = run
    run_status.enter(MUX)
    run_status.note_share(MUX, 1, None)
    run_status.end_file(files[1], run_report.FAILED)
    assert read()["file"] is None


def test_the_heartbeat_publishes(monkeypatch, tmp_path):
    published = []
    answers = iter([False, True])
    run = type("R", (), {"publish": lambda self: published.append(self)})()
    run_status._beat(run, type("E", (), {"wait": lambda self, _s: next(answers)})())
    assert published == [run]
    assert run_status._size(tmp_path / "gone") == 0


def test_a_report_that_cannot_be_written_or_read(tmp_path):
    run_report.Report(tmp_path / "no" / "report.json", ["a"]).write()
    (tmp_path / "list.json").write_text(json.dumps([1]), encoding="utf-8")
    assert run_report.read(tmp_path / "gone.json") == run_report.read(tmp_path / "list.json") == {}
