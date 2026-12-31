"""The files to subtitle: what was added, what each one's state is, and what was left out and why."""

import os
from dataclasses import dataclass
from pathlib import Path

from modules.media import file_utils, path_drop
from modules.runtime import run_report

WAITING, RUNNING, DONE, FAILED = run_report.QUEUED, run_report.RUNNING, run_report.DONE, run_report.FAILED
ALREADY, NO_SPEECH, STOPPED = run_report.ALREADY, run_report.NO_SPEECH, "stopped"
LABELS = {
    WAITING: "Waiting",
    RUNNING: "Subtitling",
    DONE: "Done",
    ALREADY: "Already done",
    NO_SPEECH: "No speech",
    FAILED: "Failed",
    STOPPED: "Stopped",
}
FINISHED = (DONE, ALREADY, NO_SPEECH)
WITH_OUTPUT = (DONE, ALREADY)


@dataclass
class Entry:
    """One file of the queue, and the chosen folder it was found in."""

    path: Path
    root: Path
    size: int = 0
    state: str = WAITING
    length_s: float | None = None
    took_s: float | None = None

    @property
    def output(self):
        """Where the video with its subtitles goes: beside its source."""
        return self.path.with_name(f"{self.path.stem}_multilang{self.path.suffix}")


@dataclass
class Added:
    """What came of adding some paths."""

    new: int = 0
    known: int = 0
    skipped: int = 0
    missing: tuple = ()

    def text(self):
        """One sentence on it."""
        parts = {
            f"Added {_files(self.new)}": self.new,
            f"{_files(self.known)} already in the list": self.known,
            f"{_files(self.skipped)} left out (not a video, a link, or made by this app)": self.skipped,
            f"Not found: {', '.join(map(str, self.missing))}": self.missing,
        }
        return ". ".join(part for part, holds in parts.items() if holds) or "No video files there"


def _files(count):
    """``1 file``, ``2 files``."""
    return "1 file" if count == 1 else f"{count} files"


def is_source(path):
    """A video this app subtitles, and not one it has written."""
    return file_utils.is_video_file(path.name)


def _videos_at(path):
    """The videos ``path`` stands for, a folder with everything below it, and how many files were none."""
    videos = sorted(map(Path, file_utils.collect_video_files(str(path))))
    return videos, 0 if videos or path.is_dir() else 1


def _size(path):
    """The file's size, 0 when it cannot be read."""
    try:
        return path.stat().st_size
    except OSError:
        return 0


class Queue:
    """The list, in the order the files were added."""

    def __init__(self):
        self.entries = {}

    def __len__(self):
        return len(self.entries)

    def add(self, paths, roots=None):
        """Adds every video in ``paths`` (files or folders); returns what came of it.

        ``roots`` names the folder a path was chosen by, where that is known.
        """
        added = Added(missing=tuple(path for path in paths if not path_drop.exists(path)))
        for path in filter(path_drop.exists, paths):
            self._add_chosen(Path(os.path.abspath(path)), (roots or {}).get(path), added)
        return added

    def _add_chosen(self, chosen, root, added):
        """Adds what one chosen file or folder stands for."""
        videos, skipped = _videos_at(chosen)
        added.skipped += skipped
        self._add_videos(videos, root or (chosen if chosen.is_dir() else chosen.parent), added)

    def _add_videos(self, videos, root, added):
        """Adds the new ones; one that failed or was stopped may be added again."""
        for video in videos:
            if video in self.entries and self.entries[video].state not in (FAILED, STOPPED):
                added.known += 1
            else:
                self.entries[video] = Entry(video, root, _size(video))
                added.new += 1

    def remove(self, path):
        """Takes a file out of the list, unless it is being subtitled; returns whether it did."""
        entry = self.entries.get(path)
        if entry is None or entry.state == RUNNING:
            return False
        del self.entries[path]
        return True

    def having(self, *states):
        """The entries in any of these states."""
        return [entry for entry in self.entries.values() if entry.state in states]

    def move(self, before, after):
        """Every entry in one of the states ``before`` goes to ``after``."""
        for entry in self.having(*before):
            entry.state = after

    def timed(self):
        """Whether a run has said how long a file plays or took."""
        return any(entry.length_s or entry.took_s for entry in self.entries.values())


def apply(report, entries):
    """Gives the ``entries`` of a run the states it reported; the same file added again since is another entry."""
    known = {entry.path: entry for entry in entries}
    for item in report.get("files", ()):
        entry = known.get(Path(item["path"]))
        if entry is not None and entry.state not in FINISHED:
            entry.state, entry.length_s, entry.took_s = item["state"], item.get("length_s"), item.get("took_s")
