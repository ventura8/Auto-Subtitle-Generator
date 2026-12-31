"""One run of the plain app as a child process: its files, its log lines, its report and how it is stopped.

The child is ``auto_subtitle.py`` as anyone would start it, so the subtitles made from here are the ones the console
makes. It watches this process (``parent_watch``) and stops when it is gone, as when the window is closed.
"""

import contextlib
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import psutil

from modules.configuration import cli
from modules.runtime import parent_watch, run_report

APP = Path(__file__).resolve().parents[2] / "auto_subtitle.py"
STOP_GRACE_S = 10.0
KEPT_LINES = 5000
CHUNK = 65536
_ANSI = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_CONTROL = {code: None for code in (*range(0x20), 0x7F) if code != 0x09}


def clean_line(raw):
    """A line of the child's output as text: a progress bar redrawn with carriage returns counts once, as it ended."""
    text = raw.decode("utf-8", errors="replace").rstrip("\r").rsplit("\r", 1)[-1]
    return _ANSI.sub("", text).translate(_CONTROL).rstrip()


def _unfinished(rest):
    """The start of a line still being written, without the bar states already drawn over."""
    body = rest.rstrip(b"\r")
    return body.rsplit(b"\r", 1)[-1] + b"\r" * (len(rest) - len(body))


def _group_options():
    """The child in a group of its own, so Ctrl+C in the terminal reaches this program and not the run."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def kill_tree(pid):
    """Ends a process and everything it started, at once."""
    with contextlib.suppress(psutil.Error):
        parent = psutil.Process(pid)
        for process in (*parent.children(recursive=True), parent):
            with contextlib.suppress(psutil.Error):
                process.kill()


class Output:
    """The child's log lines, read in the background."""

    def __init__(self):
        self.lines = deque(maxlen=KEPT_LINES)
        self.reader = None

    def follow(self, stream):
        """Starts reading ``stream``."""
        self.reader = threading.Thread(target=self.read, args=(stream,), name="tui-run-output", daemon=True)
        self.reader.start()

    def read(self, stream):
        """Reads to the end."""
        rest = b""
        while chunk := stream.read1(CHUNK):
            *lines, rest = (rest + chunk).split(b"\n")
            self._keep(lines)
            rest = _unfinished(rest)
        self._keep([rest])

    def _keep(self, raw_lines):
        self.lines.extend(line for line in map(clean_line, raw_lines) if line)

    def drain(self):
        """The lines that came since the last call."""
        return [self.lines.popleft() for _ in range(len(self.lines))]

    def finish(self):
        """Waits a moment for the last lines of a child that has ended; returns whether they are all here."""
        self.reader.join(timeout=1.0)
        return not self.reader.is_alive()


class Run:
    """A child process subtitling ``entries`` (each with a path and the folder it was chosen by)."""

    def __init__(self, entries, options=()):
        self.entries, self.options = list(entries), list(options)
        self.folder = Path(tempfile.mkdtemp(prefix="asg-ui-"))
        self.output = Output()
        self.stop_asked = None
        self.process, self.held = None, contextlib.ExitStack()

    @property
    def files(self):
        """The paths of this run."""
        return [entry.path for entry in self.entries]

    @property
    def report_file(self):
        """Where the child reports."""
        return self.folder / "report.json"

    def start(self):
        """Starts the child; OSError when the system cannot."""
        listed = self.folder / "files.json"
        cli.write_list(listed, self.entries)
        self.process = self.held.enter_context(
            subprocess.Popen(
                [sys.executable, str(APP), "--files-from", str(listed), *self.options],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=self._environment(),
                **_group_options(),
            )
        )
        self.output.follow(self.process.stdout)

    def _environment(self):
        """This process's own, and what makes the child report here; it must never ask for a login."""
        return {
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
            "IS_SUBPROCESS": "1",
            parent_watch.INTERFACE_ENV: parent_watch.token(),
            run_report.REPORT_ENV: str(self.report_file),
        }

    def drain(self):
        """The log lines that came since the last call."""
        return self.output.drain()

    def report(self):
        """What the child last reported; empty at first."""
        return run_report.read(self.report_file)

    def exit_code(self):
        """The child's exit status once it has ended, else None. A child asked to stop is ended by force after a while."""
        if self.stop_asked and time.monotonic() - self.stop_asked > STOP_GRACE_S:
            self.kill()
        code = self.process.poll()
        if code is not None:
            self.output.finish()
        return code

    def stop(self):
        """Asks the child to stop; it ends its own commands first. Asked twice, it is ended at once."""
        if self.stop_asked:
            self.kill()
            return
        self.stop_asked = time.monotonic()
        try:
            self.process.send_signal(getattr(signal, "CTRL_BREAK_EVENT") if sys.platform == "win32" else signal.SIGTERM)
        except OSError:
            self.kill()

    def kill(self):
        """Ends the child and everything it started."""
        kill_tree(self.process.pid)

    def close(self):
        """Makes sure the child is gone and removes the run's own folder."""
        if self.process is not None:
            self._end()
        shutil.rmtree(self.folder, ignore_errors=True)

    def _end(self):
        """Stops a child that still runs, and lets go of its output."""
        if self.process.poll() is None:
            self.stop()
            try:
                self.process.wait(timeout=STOP_GRACE_S)
            except subprocess.TimeoutExpired:
                self.kill()
                self.process.wait()
        # A stray program that still holds the pipe keeps the reader busy; closing under it would wait for that program.
        if self.output.finish():
            self.held.close()
