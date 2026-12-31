"""What terminals type for dropped files (modules/media/path_drop.py)."""

import re

import pytest

from modules.media import path_drop
from modules.media.path_drop import paths_in


@pytest.fixture(name="videos")
def _videos(tmp_path):
    folder = tmp_path / "my videos"
    folder.mkdir()
    files = [folder / "clip one.mp4", folder / "it's two.mkv", folder / "100% & more #3.avi"]
    for file in files:
        file.write_bytes(b"0")
    return files


def test_windows_terminal_quotes_several_paths(videos):
    assert paths_in(" ".join(f'"{path}"' for path in videos), windows=True) == videos
    assert paths_in("".join(f'"{path}"' for path in videos), windows=True) == videos


def test_an_unquoted_path_with_spaces_is_one_path(videos):
    assert paths_in(str(videos[0]), windows=True) == [videos[0]]
    assert paths_in(str(videos[1]), windows=False) == [videos[1]]


def test_powershell_form(videos):
    assert paths_in(f"& '{videos[0]}'", windows=True) == [videos[0]]
    doubled = str(videos[1]).replace("'", "''")
    assert paths_in(f"& '{doubled}'", windows=True) == [videos[1]]


def test_shell_escaped_and_single_quoted_paths(videos):
    escaped = " ".join(re.sub(r"([ '&#%\\])", r"\\\1", str(path)) for path in videos)
    assert paths_in(escaped + " ", windows=False) == videos
    assert paths_in(f"'{videos[0]}' '{videos[2]}'", windows=False) == [videos[0], videos[2]]


def test_file_addresses_one_a_line(videos):
    assert paths_in("\r\n".join(path.as_uri() for path in videos)) == videos


@pytest.mark.parametrize(
    ("address", "path"),
    [
        ("file://C:/a%20b.mp4", "C:/a b.mp4"),
        ("file:///C:/a.mp4", "C:/a.mp4"),
        ("file://localhost/t/a.mp4", "/t/a.mp4"),
        ("file://nas/t/a.mp4", "//nas/t/a.mp4"),
        ("plain", "plain"),
    ],
)
def test_addresses_become_paths(address, path):
    assert path_drop._from_uri(address) == path


def test_a_missing_path_is_reported_whole():
    assert [str(path) for path in paths_in("no such clip.mp4", windows=True)] == ["no such clip.mp4"]
    assert [str(path) for path in paths_in("it's missing", windows=False)] == ["it's missing"]


def test_nothing_and_repeats(videos):
    assert paths_in("  \n ") == []
    assert paths_in(f"{videos[0]}\n{videos[0]}") == [videos[0]]


def test_an_unknown_system_is_asked_and_quotes_that_do_not_close_are_text(videos, monkeypatch):
    monkeypatch.setattr(path_drop.sys, "platform", "linux")
    assert paths_in(f"{videos[0]}") == videos[:1]


def test_text_no_path_can_hold_does_not_exist():
    assert path_drop._exists("a\0b") is False
