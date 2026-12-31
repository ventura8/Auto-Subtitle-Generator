"""The command line both entry points share (modules/configuration/cli.py)."""

from pathlib import Path

import pytest

from modules.configuration import cli
from modules.configuration.cli import Selected
from modules.tui.file_queue import Entry


def test_several_files_and_the_options_of_a_run():
    args = cli.parse(["--lang", "ro", "--cpu", "a.mp4", "b c.mp4", "--no-pause", "--no-tui"])
    assert [item.path for item in cli.selected(args)] == ["a.mp4", "b c.mp4"]
    assert cli.option_args(args) == ["--cpu", "--lang=ro"]
    assert cli.option_args(cli.parse([])) == []


def test_options_survive_being_handed_on():
    args = cli.parse(["--prompt=--loud words", "--asr", "canary"])
    again = cli.parse(cli.option_args(args))
    assert (again.prompt, again.asr, again.lang) == ("--loud words", "canary", None)


def test_a_list_of_files(tmp_path):
    listed = tmp_path / "list.txt"
    listed.write_text("one.mp4\n\ntwo words.mp4\n", encoding="utf-8")
    args = cli.parse(["first.mp4", "--files-from", str(listed)])
    assert cli.selected(args) == [Selected(name, None) for name in ("first.mp4", "one.mp4", "two words.mp4")]


def test_the_interface_keeps_the_chosen_folder_and_odd_names(tmp_path):
    listed = tmp_path / "list.json"
    cli.write_list(listed, [Entry(Path("/v/sub/a\nb.mp4"), Path("/v"))])
    assert cli.read_list(listed) == [Selected(str(Path("/v/sub/a\nb.mp4")), str(Path("/v")))]


def test_an_unknown_engine_is_refused(capsys):
    with pytest.raises(SystemExit):
        cli.parse(["--asr", "x"])
    assert "invalid choice" in capsys.readouterr().err
