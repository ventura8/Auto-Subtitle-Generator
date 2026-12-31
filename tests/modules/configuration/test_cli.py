"""The command line both entry points share (modules/configuration/cli.py)."""

import unittest
from pathlib import Path

import pytest

from modules.configuration import cli
from modules.configuration.cli import Selected
from modules.tui.file_queue import Entry

CHECK = unittest.TestCase()


def test_several_files_and_the_options_of_a_run():
    args = cli.parse(["--lang", "ro", "--cpu", "a.mp4", "b c.mp4", "--no-pause", "--no-tui"])
    CHECK.assertEqual([item.path for item in cli.selected(args)], ["a.mp4", "b c.mp4"])
    CHECK.assertEqual(cli.option_args(args), ["--cpu", "--lang=ro"])
    CHECK.assertEqual(cli.option_args(cli.parse([])), [])


@pytest.mark.parametrize("argv", [["a.mp4", "--cpu", "b.mp4"], ["a.mp4", "b.mp4", "--cpu"], ["--cpu", "a.mp4", "b.mp4"]])
def test_options_may_stand_between_files(argv):
    args = cli.parse(argv)
    CHECK.assertEqual(([item.path for item in cli.selected(args)], args.cpu), (["a.mp4", "b.mp4"], True))


def test_options_survive_being_handed_on():
    args = cli.parse(["--prompt=--loud words", "--asr", "canary"])
    again = cli.parse(cli.option_args(args))
    CHECK.assertEqual((again.prompt, again.asr, again.lang), ("--loud words", "canary", None))


def test_a_list_of_files(tmp_path):
    listed = tmp_path / "list.txt"
    listed.write_text("one.mp4\n\ntwo words.mp4\n", encoding="utf-8")
    args = cli.parse(["first.mp4", "--files-from", str(listed)])
    CHECK.assertEqual(cli.selected(args), [Selected(name, None) for name in ("first.mp4", "one.mp4", "two words.mp4")])


def test_the_interface_keeps_the_chosen_folder_and_odd_names(tmp_path):
    listed = tmp_path / "list.json"
    cli.write_list(listed, [Entry(Path("/v/sub/a\nb.mp4"), Path("/v"))])
    CHECK.assertEqual(cli.read_list(listed), [Selected(str(Path("/v/sub/a\nb.mp4")), str(Path("/v")))])


def test_an_unknown_engine_is_refused(capsys):
    with pytest.raises(SystemExit):
        cli.parse(["--asr", "x"])
    CHECK.assertIn("invalid choice", capsys.readouterr().err)
