"""The text interface without a screen: its list, colours, drop detection and the run's child process (modules/tui)."""

import subprocess
import sys
import time
import unittest
from pathlib import Path

import pytest
from textual.color import Color

from modules.runtime import run_report
from modules.tui import browse, file_queue, runner, theme
from modules.tui.drop_field import Burst

CHECK = unittest.TestCase()


@pytest.fixture(name="folder")
def _folder(tmp_path):
    for name in ("b.mp4", "a.mkv", "notes.txt", "a_multilang.mkv", ".hidden.mp4"):
        (tmp_path / name).write_bytes(b"0" * 10)
    (tmp_path / "sub").mkdir()
    return tmp_path


def test_a_folder_gives_its_videos_without_the_finished_copies(folder):
    queue = file_queue.Queue()
    CHECK.assertEqual(queue.add([folder]).new, 3)
    CHECK.assertNotIn(folder / "a_multilang.mkv", queue.entries)
    CHECK.assertEqual(queue.entries[folder / "b.mp4"].size, 10)


def test_what_came_of_adding(folder):
    queue = file_queue.Queue()
    text = queue.add([folder / "b.mp4", folder / "b.mp4", folder / "notes.txt", folder / "gone.mp4"]).text()
    CHECK.assertTrue(text.startswith("Added 1 file. 1 file already in the list. 1 file left out"))
    CHECK.assertIn("gone.mp4", text)
    CHECK.assertEqual(queue.add([folder / "sub"]).text(), "No video files there")


def test_a_failed_file_can_be_added_again_and_a_running_one_not_removed(folder):
    queue, tape = file_queue.Queue(), folder / "b.mp4"
    queue.add([tape])
    file_queue.apply({"files": [{"path": str(tape), "state": "running"}, {"path": "unknown", "state": "done"}]}, queue.entries.values())
    CHECK.assertIs(queue.remove(tape), False)
    file_queue.apply({"files": [{"path": str(tape), "state": "failed"}]}, queue.entries.values())
    CHECK.assertEqual(queue.add([tape]).new, 1)
    CHECK.assertIs(queue.remove(tape), True)
    CHECK.assertIs(queue.remove(tape), False)


def test_unreadable_places_are_empty(tmp_path):
    gone = tmp_path / "gone"
    CHECK.assertEqual(file_queue._size(gone), 0)
    CHECK.assertEqual(browse.contents(gone), ([], []))


def test_the_browser_lists_folders_then_videos(folder):
    CHECK.assertEqual(browse.contents(folder), ([folder / "sub"], [folder / "a.mkv", folder / "b.mp4"]))


def test_above_a_drive_is_the_list_of_drives(monkeypatch):
    top = Path(Path.cwd().anchor)
    monkeypatch.setattr(browse.os, "listdrives", lambda: ["C:\\"], raising=False)
    CHECK.assertIs(browse.parent_of(top), browse.DRIVES)
    CHECK.assertIs(browse.parent_of(browse.DRIVES), browse.DRIVES)
    CHECK.assertEqual(browse.contents(browse.DRIVES), ([Path("C:\\")], []))
    monkeypatch.delattr(browse.os, "listdrives")
    CHECK.assertEqual(browse.parent_of(top), top)


def test_an_item_that_cannot_be_read_is_no_folder():
    class Broken:
        def is_dir(self):
            raise PermissionError

    CHECK.assertIs(browse._is_folder(Broken()), False)


@pytest.mark.parametrize("accent", ["#637593", "#FFFF00", "#000080", "#FFFFFF", "#000000", None])
@pytest.mark.parametrize("dark", [True, False, None])
def test_every_accent_reads_on_its_background(accent, dark):
    built = theme.build(accent, dark)
    CHECK.assertGreaterEqual(theme.contrast(Color.parse(built.primary), Color.parse(built.background)), theme.MIN_CONTRAST)
    CHECK.assertGreaterEqual(
        theme.contrast(Color.parse(theme.text_on(Color.parse(built.primary))), Color.parse(built.primary)), theme.MIN_CONTRAST
    )


def test_a_readable_accent_is_kept_as_it_is(monkeypatch):
    monkeypatch.setattr(theme.os_accent, "read", lambda: ("#60CDFF", True))
    CHECK.assertEqual(theme.from_system().primary, "#60CDFF")


def _typed(gaps):
    burst, now = Burst(), 100.0
    for gap in gaps:
        now += gap
        burst.key(now)
    return burst


def test_a_drop_typed_by_the_terminal_is_told_from_a_person():
    CHECK.assertIs(_typed([1.0] + [0.001] * 20).dropped(), True)
    CHECK.assertIs(_typed([0.12] * 20).dropped(), False)
    CHECK.assertIs(_typed([1.0, 0.001]).dropped(), False)
    burst = _typed([0.001] * 9)
    burst.clear()
    CHECK.assertIs(burst.dropped(), False)


@pytest.mark.parametrize(
    ("raw", "line"),
    [
        (b"\x1b[32mgreen\x1b[0m \r", "green"),
        (b"10%\r20%\r30%\r", "30%"),
        (b"\x1b]0;title\x07tab\there\x08", "tab\there"),
        (b"\xff", "\ufffd"),
    ],
)
def test_output_lines_become_text(raw, line):
    CHECK.assertEqual(runner.clean_line(raw), line)


def test_an_unfinished_line_keeps_only_the_last_bar_state():
    CHECK.assertEqual(runner._unfinished(b"10%\r20%\r"), b"20%\r")
    CHECK.assertEqual(runner._unfinished(b"plain"), b"plain")


CHILD = """
import json, os, sys, time
listed = json.load(open(sys.argv[sys.argv.index("--files-from") + 1], encoding="utf-8"))
print("files", len(listed), bool(os.environ["ASG_INTERFACE_PARENT"]), flush=True)
if "wait" in listed[0]["path"]:
    time.sleep(60)
sys.exit(3)
"""


@pytest.fixture(name="child")
def _child(tmp_path, monkeypatch):
    script = tmp_path / "child.py"
    script.write_text(CHILD, encoding="utf-8")
    monkeypatch.setattr(runner, "APP", script)
    runs = []

    def start(*files):
        runs.append(runner.Run([file_queue.Entry(Path(file), Path()) for file in files]))
        runs[-1].start()
        return runs[-1]

    yield start
    for run in runs:
        run.kill()
        run.close()


def _until(answer, seconds=20):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = answer()
        if value not in (None, []):
            return value
        time.sleep(0.02)
    raise AssertionError("nothing came")


def test_a_run_gives_its_lines_and_exit_status_and_cleans_up(child):
    run = child("a.mp4", "b.mp4")
    CHECK.assertEqual(_until(run.exit_code), 3)
    CHECK.assertEqual(run.drain(), ["files 2 True"])
    run.close()
    CHECK.assertFalse(run.folder.exists())


def test_a_run_passes_on_its_report(child):
    run = child("a.mp4")
    CHECK.assertEqual(run.report(), {})
    run.report_file.write_text('{"fraction": 1}', encoding="utf-8")
    CHECK.assertEqual(run.report(), {"fraction": 1})


def test_a_run_stops_when_asked(child):
    run = child("wait")
    _until(run.drain)
    run.stop()
    CHECK.assertNotEqual(_until(run.exit_code), 0)


def test_asked_twice_or_too_long_ago_it_is_ended_by_force(child, monkeypatch):
    run = child("wait")
    killed = []
    monkeypatch.setattr(run, "kill", lambda: killed.append(1))
    run.stop_asked = time.monotonic() - 2 * runner.STOP_GRACE_S
    run.exit_code()
    run.stop()
    CHECK.assertEqual(killed, [1, 1])
    monkeypatch.setattr(run.process, "send_signal", lambda _signal: (_ for _ in ()).throw(OSError()))
    run.stop_asked = None
    run.stop()
    CHECK.assertEqual(killed, [1, 1, 1])
    monkeypatch.undo()


def test_closing_ends_a_child_that_will_not_stop(child, monkeypatch):
    run = child("wait")
    monkeypatch.setattr(run, "stop", lambda: None)
    monkeypatch.setattr(runner, "STOP_GRACE_S", 0.01)
    run.close()
    CHECK.assertIsNot(run.process.wait(timeout=20), None)


@pytest.mark.parametrize(("platform", "option"), [("win32", "creationflags"), ("linux", "start_new_session")])
def test_the_child_has_a_group_of_its_own(monkeypatch, platform, option):
    monkeypatch.setattr(runner.sys, "platform", platform)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False)
    CHECK.assertEqual(list(runner._group_options()), [option])


def test_the_interface_loads_no_torch():
    """It opens at once: only the run itself needs the models."""
    code = "import sys, auto_subtitle_tui; from modules.tui import app; print('torch' in sys.modules)"
    root = Path(__file__).resolve().parents[3]
    answer = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=60, check=True)
    CHECK.assertEqual(answer.stdout.strip(), "False")
    CHECK.assertTrue(run_report.REPORT_ENV)
