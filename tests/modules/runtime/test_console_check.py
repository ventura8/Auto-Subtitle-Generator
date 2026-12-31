"""Whether a person sits at the terminal (modules/runtime/console_check.py)."""

import ctypes
import io
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from modules.runtime import console_check

CHECK = unittest.TestCase()


def _stream(tty):
    return SimpleNamespace(isatty=lambda: tty, fileno=lambda: 0)


@pytest.mark.parametrize(
    ("platform", "tty", "console", "expected"),
    [("win32", True, False, False), ("win32", True, True, True), ("linux", True, False, True), ("linux", False, True, False)],
)
def test_the_windows_console_is_asked_only_on_windows(monkeypatch, platform, tty, console, expected):
    monkeypatch.setattr(console_check.sys, "platform", platform)
    monkeypatch.setattr(console_check, "windows_console", lambda _fd: console)
    CHECK.assertIs(console_check.is_terminal(_stream(tty)), expected)


def test_a_missing_or_closed_stream_is_no_terminal():
    closed = io.StringIO()
    closed.close()
    CHECK.assertEqual([console_check.is_terminal(stream) for stream in (None, closed, object())], [False] * 3)


def test_windows_console_reads_the_console_mode_of_the_handle(monkeypatch):
    msvcrt, windll = MagicMock(), MagicMock()
    windll.kernel32.GetConsoleMode.return_value = 1
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)
    monkeypatch.setattr(console_check.importlib, "import_module", lambda _name: msvcrt)
    CHECK.assertIs(console_check.windows_console(3), True)
    msvcrt.get_osfhandle.assert_called_once_with(3)


@pytest.mark.parametrize(
    ("hwnd", "owner", "visible", "expected"),
    [(0, 0, set(), False), (5, 0, set(), False), (5, 0, {5}, True), (5, 9, {9}, True), (5, 9, set(), False)],
)
def test_the_window_check_reads_the_console_window_and_its_owner(monkeypatch, hwnd, owner, visible, expected):
    monkeypatch.setattr(console_check.sys, "platform", "win32")
    user32 = SimpleNamespace(GetWindow=lambda _h, _kind: owner, IsWindowVisible=lambda h: h in visible)
    kernel32 = SimpleNamespace(GetConsoleWindow=lambda: hwnd)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel32, user32=user32), raising=False)
    CHECK.assertIs(console_check.console_window_visible(), expected)


def test_a_failing_window_check_reads_as_nobody_watching(monkeypatch):
    monkeypatch.setattr(console_check.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(), raising=False)
    CHECK.assertIs(console_check.console_window_visible(), False)


def test_a_person_needs_both_streams_and_a_window(monkeypatch):
    monkeypatch.setattr(console_check.sys, "platform", "linux")
    monkeypatch.setattr(console_check.sys, "stdin", _stream(True))
    monkeypatch.setattr(console_check.sys, "stdout", _stream(True))
    CHECK.assertIs(console_check.person_present(), True)
    monkeypatch.setattr(console_check.sys, "stdout", _stream(False))
    CHECK.assertIs(console_check.person_present(), False)
