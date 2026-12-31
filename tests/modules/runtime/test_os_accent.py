"""The accent colour of Windows, macOS and the Linux desktops (modules/runtime/os_accent.py)."""

import subprocess
import unittest
from types import SimpleNamespace

import pytest

from modules.runtime import os_accent

CHECK = unittest.TestCase()


def _outputs(monkeypatch, answers):
    """`_output` answers by the last word of the command."""
    monkeypatch.setattr(os_accent, "_output", lambda *command: answers.get(command[-1], ""))


def _registry(monkeypatch, values):
    class Key:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    def query(_key, name):
        if name not in values:
            raise FileNotFoundError(name)
        return values[name], 3

    fake = SimpleNamespace(HKEY_CURRENT_USER=0, OpenKey=lambda *_: Key(), QueryValueEx=query)
    monkeypatch.setattr(os_accent.importlib, "import_module", lambda _name: fake)


def test_windows_reads_the_palette_entry_settings_shows(monkeypatch):
    palette = bytes.fromhex("D5E6EC00B4C5D200798BA400637593004D5B7A00323B5A001216350088179800")
    _registry(monkeypatch, {"AccentPalette": palette, "AppsUseLightTheme": 0})
    CHECK.assertEqual(os_accent.read("win32"), ("#637593", True))


@pytest.mark.parametrize("values", [{}, {"AccentPalette": b"short"}])
def test_windows_without_a_palette(monkeypatch, values):
    _registry(monkeypatch, values)
    CHECK.assertEqual(os_accent.read("win32"), (None, None))


@pytest.mark.parametrize(("answer", "accent"), [("", "#007AFF"), ("5", "#A550A7"), ("-1", "#8C8C8C"), ("99", None), ("what", None)])
def test_macos_accents(monkeypatch, answer, accent):
    _outputs(monkeypatch, {"AppleAccentColor": answer, "AppleInterfaceStyle": "Dark"})
    CHECK.assertEqual(os_accent.read("darwin"), (accent, True))


def test_linux_portal(monkeypatch):
    _outputs(monkeypatch, {"accent-color": "(<(0.2, 0.4, 1.0)>,)", "color-scheme": "(<uint32 2>,)"})
    CHECK.assertEqual(os_accent.read("linux"), ("#3366FF", False))


@pytest.mark.parametrize("answer", ["(<(-1.0, -1.0, -1.0)>,)", "(<(e, e, e)>,)", ""])
def test_linux_portal_without_an_accent(monkeypatch, answer):
    _outputs(monkeypatch, {"accent-color": answer})
    CHECK.assertIs(os_accent._portal_accent(), None)
    CHECK.assertIs(os_accent._linux_dark(), None)


def test_gnome_named_accent(monkeypatch):
    _outputs(monkeypatch, {"accent-color": "'purple'"})
    CHECK.assertEqual(os_accent._linux_accent(), "#9141AC")


@pytest.mark.parametrize(
    ("text", "accent"),
    [
        ("[General]\nAccentColor=97,115,145\n", "#617391"),
        ("[General]\n", None),
        ("AccentColor=1\n", None),
        ("[General]\nAccentColor=a,b,c\n", None),
    ],
)
def test_kde_accent(tmp_path, text, accent):
    (tmp_path / ".config").mkdir()
    (tmp_path / ".config" / "kdeglobals").write_text(text, encoding="utf-8")
    CHECK.assertEqual(os_accent._kde_accent(tmp_path), accent)


def test_a_program_that_is_missing_fails_or_hangs_says_nothing(monkeypatch):
    def answer(result):
        def run(*_args, **_kwargs):
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(os_accent.subprocess, "run", run)
        return os_accent._output("x")

    CHECK.assertEqual(answer(FileNotFoundError()), "")
    CHECK.assertEqual(answer(subprocess.TimeoutExpired("x", 2)), "")
    CHECK.assertEqual(answer(SimpleNamespace(returncode=1, stdout="no")), "")
    CHECK.assertEqual(answer(SimpleNamespace(returncode=0, stdout=" yes\n")), "yes")
