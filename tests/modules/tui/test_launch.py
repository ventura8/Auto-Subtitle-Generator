"""When the text interface opens, and how the plain console takes over (modules/tui/gate.py, launch.py)."""

import ctypes
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import auto_subtitle
import auto_subtitle_tui
from modules.configuration import asr_settings
from modules.tui import app as tui_app
from modules.tui import gate, launch


@pytest.fixture(name="person", autouse=True)
def _person(monkeypatch):
    """A person at a terminal of a usual size, no screen reader."""
    monkeypatch.setattr(gate.console_check, "person_present", lambda: True)
    monkeypatch.setattr(gate, "screen_reader_running", lambda: False)
    monkeypatch.setattr(gate.shutil, "get_terminal_size", lambda *_default: os.terminal_size((110, 34)))


@pytest.mark.parametrize(("argv", "environ"), [(["--no-tui"], {}), (["-h"], {}), (["--version"], {}), ([], {"ASG_TUI": "0"})])
def test_it_stays_shut_without_a_word(argv, environ, capsys):
    outcome = launch.run([*argv, "a.mp4"], environ)
    assert "a.mp4" in outcome.argv
    assert "--no-tui" not in outcome.argv
    assert capsys.readouterr().out == ""


def test_nobody_at_the_terminal_gets_the_plain_console(monkeypatch):
    monkeypatch.setattr(gate.console_check, "person_present", lambda: False)
    assert launch.run(["a.mp4"], {}) == launch.PlainConsole(["a.mp4"])


def test_a_dumb_or_small_terminal(monkeypatch):
    assert gate.obstacle({}) is None
    assert "TERM=dumb" in gate.obstacle({"TERM": "dumb"})
    monkeypatch.setattr(gate.shutil, "get_terminal_size", lambda *_default: os.terminal_size((40, 10)))
    assert "40x10" in gate.obstacle({})
    assert gate.obstacle({"ASG_TUI": "1"}) is None


def test_a_screen_reader(monkeypatch):
    monkeypatch.setattr(gate, "screen_reader_running", lambda: True)
    assert "screen reader" in gate.obstacle({})


def test_without_textual_the_reason_is_printed(monkeypatch, capsys):
    monkeypatch.setattr(gate.importlib.util, "find_spec", lambda _name: None)
    assert launch.run(["a.mp4"], {}) == launch.PlainConsole(["a.mp4"])
    assert "Textual is not installed" in capsys.readouterr().out


def _screen_reader_answer(monkeypatch, windll):
    monkeypatch.undo()
    monkeypatch.setattr(gate.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)
    return gate.screen_reader_running()


def test_the_screen_reader_question(monkeypatch):
    def says_yes(_what, _size, flag, _update):
        flag._obj.value = 1
        return 1

    assert _screen_reader_answer(monkeypatch, SimpleNamespace(user32=SimpleNamespace(SystemParametersInfoW=says_yes))) is True
    assert _screen_reader_answer(monkeypatch, SimpleNamespace()) is False
    monkeypatch.setattr(gate.sys, "platform", "linux")
    assert gate.screen_reader_running() is False


class _App:
    """Stands in for the interface: ends as `ending` says."""

    ending = 0

    def __init__(self, paths, close_when_done, options):
        self.paths, self.close_when_done, self.options, self.closed = paths, close_when_done, options, False
        self.outcome, self.phase, self.queue = None, "results", self
        type(self).last = self

    def __len__(self):
        return 1

    def run(self):
        if isinstance(self.ending, Exception):
            raise self.ending
        self.outcome = self.ending

    def shut_down(self):
        self.closed = True

    def unfinished(self):
        return self.paths

    def summary(self):
        return "Finished: 1 done."

    def having(self, *_states):
        return [SimpleNamespace(output="a_multilang.mp4")]


@pytest.fixture(name="fake")
def _fake(monkeypatch):
    monkeypatch.setattr(tui_app, "SubtitleApp", _App)
    monkeypatch.setattr(_App, "ending", 0)
    yield _App
    asr_settings.set_cli_override(None)


def test_a_finished_run_leaves_its_summary_and_the_mark_for_start_bat(fake, tmp_path, capsys):
    marker = tmp_path / "closed.txt"
    assert launch.run(["--no-pause", "a.mp4"], {launch.CLOSED_ENV: str(marker)}) == 0
    assert (marker.exists(), fake.last.closed, fake.last.close_when_done) == (True, True, True)
    assert "a_multilang.mp4" in capsys.readouterr().out


def test_no_pause_closes_it_when_done_and_a_mark_that_cannot_be_left_is_no_error(fake, tmp_path):
    assert launch.run(["--no-pause", "a.mp4"], {}) == 0
    assert fake.last.close_when_done is True
    assert launch.run([], {launch.CLOSED_ENV: str(tmp_path / "no" / "folder")}) == 0


@pytest.mark.parametrize("ending", [None, RuntimeError("broken")])
def test_a_breakdown_hands_the_files_to_the_plain_console(fake, monkeypatch, ending, capsys):
    monkeypatch.setattr(fake, "ending", ending)
    assert launch.run(["--no-pause", "a.mp4", "--lang", "ro", "--cpu"], {}) == launch.PlainConsole(["a.mp4", "--cpu", "--lang=ro"])
    assert fake.last.closed
    assert "Going on in the plain console" in capsys.readouterr().out


def test_an_interface_that_does_not_load(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "modules.tui.app", None)
    assert launch.run(["a.mp4"], {}) == launch.PlainConsole(["a.mp4"])
    assert "could not be loaded" in capsys.readouterr().out


def test_the_entry_point(monkeypatch):
    monkeypatch.setattr(launch, "run", lambda _argv: 1)
    assert auto_subtitle_tui.main() == 1
    seen = []
    monkeypatch.setattr(auto_subtitle_tui.sys, "argv", ["auto_subtitle_tui.py", "--no-tui", "a.mp4"])
    monkeypatch.setattr(launch, "run", lambda _argv: launch.PlainConsole(["a.mp4"]))
    monkeypatch.setattr(auto_subtitle, "main", lambda: seen.append(list(auto_subtitle_tui.sys.argv)) or 2)
    assert auto_subtitle_tui.main() == 2
    assert seen == [["auto_subtitle_tui.py", "a.mp4"]]


def test_both_launchers_open_it():
    root = Path(__file__).resolve().parents[3]
    assert "auto_subtitle_tui.py" in (root / "start.sh").read_text(encoding="utf-8")
    installer = (root / "install_dependencies.ps1").read_text(encoding="utf-8")
    assert "auto_subtitle_tui.py" in installer
    assert launch.CLOSED_ENV in installer


def test_the_file_run_as_a_program_exits_with_the_status(monkeypatch):
    monkeypatch.setattr(launch, "run", lambda _argv: 3)
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(auto_subtitle_tui.__file__, run_name="__main__")
    assert stop.value.code == 3
