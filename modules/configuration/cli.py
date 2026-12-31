"""The command line, shared by the plain console (``auto_subtitle.py``) and the text interface (``auto_subtitle_tui.py``).

It imports nothing heavy: the interface parses the same arguments and hands the options on to the run it starts.
"""

import argparse
import json
from collections import namedtuple
from pathlib import Path

from . import asr_settings
from .version import __version__

# A chosen file or folder, and the folder below which nothing may be opened through a link (None: decided from the path).
Selected = namedtuple("Selected", "path root")
FLAGS = ("cpu",)
VALUES = ("lang", "prompt", "asr")


# What the interface leaves to the plain console of this same process, each with its folder.
_HANDED_OVER: list[Selected] = []


def build_parser():
    """The parser of both entry points."""
    parser = argparse.ArgumentParser(description="Auto Subtitle Generator")
    parser.add_argument("--version", action="version", version=f"Auto-Subtitle-Generator v{__version__}")
    parser.add_argument("input_path", nargs="?", help="Video file or folder path")
    parser.add_argument("more_paths", nargs="*", metavar="input_path", help="More files or folders")
    parser.add_argument("--lang", help="Force source language (e.g., 'en', 'ro')")
    parser.add_argument("--prompt", help="Custom initial prompt for Whisper")
    parser.add_argument("--cpu", action="store_true", help="Force CPU usage")
    parser.add_argument(
        "--asr",
        choices=asr_settings.ENGINES,
        help="Speech recognition engine (overrides asr.engine): whisper, canary, parakeet, or auto (route by language)",
    )
    parser.add_argument("--files-from", metavar="LIST", help="Read more paths from the text file LIST, one a line")
    parser.add_argument(
        "--no-tui", action="store_true", help="Plain console instead of the text interface of start.bat and start.sh (also ASG_TUI=0)"
    )
    parser.add_argument("--no-pause", action="store_true", help="Close the text interface when the run is done")
    return parser


def parse(argv=None):
    """The parsed arguments; options may stand between the files."""
    return build_parser().parse_intermixed_args(argv)


def option_args(args):
    """The options of a run as arguments again, without its files and the interface's own switches."""
    named = ((name, getattr(args, name)) for name in (*FLAGS, *VALUES))
    return [_as_option(name, value) for name, value in named if value]


def _as_option(name, value):
    """``--cpu``, or ``--lang=ro``."""
    return f"--{name}" if value is True else f"--{name}={value}"


def hand_over(entries):
    """The next run in this process subtitles these too: an interface that broke down leaves them to the plain console."""
    _HANDED_OVER[:] = [Selected(str(entry.path), str(entry.root)) for entry in entries]


def selected(args):
    """Every file and folder named on the command line, those in ``--files-from``, and those handed over."""
    given = vars(args)
    named = [Selected(path, None) for path in (args.input_path, *(given.get("more_paths") or ())) if path]
    return named + (read_list(given["files_from"]) if given.get("files_from") else []) + _HANDED_OVER


def read_list(path):
    """The entries of a list: one path a line, or the interface's JSON, which also keeps the folder each was found in."""
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix == ".json":
        return [Selected(entry["path"], entry["root"]) for entry in json.loads(text)]
    return [Selected(line, None) for line in text.splitlines() if line.strip()]


def write_list(path, entries):
    """Writes the interface's list: JSON, because a POSIX file name may hold a line break."""
    Path(path).write_text(json.dumps([{"path": str(entry.path), "root": str(entry.root)} for entry in entries]), encoding="utf-8")
