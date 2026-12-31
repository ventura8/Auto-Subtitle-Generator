"""How far the whole run is, for the text interface: the pipeline says which step starts, this module reports the rest.

Only a run whose environment names a report file (``run_report.REPORT_ENV``) is tracked; in the plain console every call
returns at once. The translation runs in a process of its own (``isolated_translator.py``), so its progress bar is
written to ``WORKER_ENV``, a file beside the report, and read back here.
"""

import contextlib
import json
import os
import re
import threading
import time
from pathlib import Path

from . import run_phases, run_report

WORKER_ENV = "ASG_WORKER_PROGRESS_FILE"
POLL_S = 1.0
# A run still going never shows more than this.
MAX_RUNNING = 0.99
# The length of a file not opened yet is guessed from its size: 1 MB a second until a file has shown better.
BYTES_PER_SECOND = 1_000_000.0
# The progress bars that measure a whole step; others, as FFmpeg's short extraction, say nothing about its end.
OWN_BARS = {run_phases.TRANSCRIBE: "Transcribing", run_phases.MUX: "Muxing"}
_LANGUAGE_BAR = re.compile(r"\[Translate (\d+)/(\d+)\] ([^(]+)")

_ACTIVE: dict[str, "Run"] = {}


class Backlog:
    """The files still waiting, and what one of them is expected to need."""

    def __init__(self, paths, steps):
        self.sizes = {str(path): _size(path) for path in paths}
        self.steps, self.pace, self.bytes_per_second = steps, 1.0, BYTES_PER_SECOND

    def take(self, path):
        """``path`` is waiting no more; returns the seconds it is guessed to play."""
        return self.sizes.pop(str(path), 0) / self.bytes_per_second

    def learn(self, path, seconds):
        """``path`` plays this long: the ones still waiting are judged by it."""
        self.bytes_per_second = max(1.0, _size(path) / seconds)

    def left(self, pace):
        """The seconds all of them need at this pace."""
        return sum(run_phases.whole(size / self.bytes_per_second, self.steps, pace) for size in self.sizes.values())


class Current:
    """The file under way: its steps, and what the running one says of itself."""

    def __init__(self, path, phases):
        self.path, self.phases = str(path), phases
        self.detail, self.heard = "", {}

    def step(self):
        """The name of the running step."""
        return self.phases.running().name

    def enter(self, step):
        """``step`` starts."""
        self.detail, self.heard = "", {}
        self.phases.begin(step)

    def hear(self, said):
        """Takes over what the translation process last wrote, once."""
        if said and said != self.heard:
            self.heard, self.detail = said, said["detail"]
            self.phases.own_progress(said["share"])

    def activity(self):
        """What happens now, in words."""
        text = self.phases.running().text
        return f"{text}: {self.detail}" if self.detail else text


class Run:
    """The files of a run, the one under way, and the report on them."""

    def __init__(self, target, paths, steps):
        self.report, self.backlog = run_report.Report(target, paths), Backlog(paths, steps)
        self.worker_file = Path(target).with_name("translation.json")
        self.current: Current | None = None
        self.started, self.shown = time.monotonic(), 0.0
        self.lock = threading.RLock()

    def start_file(self, path):
        """``path`` is under way."""
        with self.lock:
            self.current = Current(path, run_phases.Phases(self.backlog.take(path), self.backlog.steps))
            self.report.enter(path, run_report.RUNNING)

    def know_length(self, seconds):
        """The file under way plays this long."""
        with self.lock:
            if self.current is not None and seconds > 0:
                self.current.phases.media_s = seconds
                self.backlog.learn(self.current.path, seconds)
                self.report.length(self.current.path, seconds)

    def enter(self, step):
        """The file under way reached ``step``."""
        with self.lock:
            if self.current is not None:
                self.current.enter(step)
                try:
                    self.worker_file.unlink(missing_ok=True)
                except OSError:
                    # Still there: what it says is old, and is not to be heard again.
                    self.current.heard = run_report.read(self.worker_file)

    def own_progress(self, step, share):
        """``step`` is this far; no news unless it is the one under way."""
        with self.lock:
            if self.current is not None and self.current.step() == step:
                self.current.phases.own_progress(share)

    def note_error(self, text):
        """An error of the file under way."""
        with self.lock:
            if self.current is not None:
                self.report.reason(self.current.path, text)

    def end_file(self, path, state):
        """``path`` is finished."""
        with self.lock:
            if self.current is not None:
                self.backlog.pace = self.current.phases.pace()
            self.current = None
            self.report.enter(path, state)

    def left_s(self):
        """The seconds the run still needs: the file under way, then the ones after it at the same pace."""
        if self.current is None:
            return self.backlog.left(self.backlog.pace)
        return self.current.phases.left() + self.backlog.left(self.current.phases.pace())

    def publish(self):
        """Writes the report. The percentage goes by time, and never back."""
        with self.lock:
            self._hear_worker()
            elapsed, left = time.monotonic() - self.started, self.left_s()
            self.shown = max(self.shown, min(MAX_RUNNING, elapsed / (elapsed + left)) if left > 0 else 1.0)
            activity = self.current.activity() if self.current else ""
            self.report.show(fraction=self.shown, left_s=left, elapsed_s=elapsed, activity=activity, file=self._file())

    def _hear_worker(self):
        """Reads the translation process's progress while it runs."""
        if self.current is not None and self.current.step() == run_phases.TRANSLATE:
            self.current.hear(run_report.read(self.worker_file))

    def _file(self):
        """The file under way: its length, its times and its steps."""
        if self.current is None:
            return None
        path, phases = self.current.path, self.current.phases
        elapsed = time.monotonic() - self.report.started.get(path, self.started)
        length = self.report.files[path]["length_s"]
        return {"length_s": length, "elapsed_s": elapsed, "left_s": phases.left(), "steps": phases.overview()}


def _size(path):
    """The file's size, 0 when it cannot be read."""
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


@contextlib.contextmanager
def tracked(paths, separation, languages):
    """Reports the run of ``paths`` while the block runs, when the environment asks for it."""
    target = os.environ.get(run_report.REPORT_ENV)
    if not target:
        yield
        return
    run, stop = Run(target, paths, run_phases.plan(separation, languages)), threading.Event()
    _ACTIVE["run"] = run
    os.environ[WORKER_ENV] = str(run.worker_file)
    heartbeat = threading.Thread(target=_beat, args=(run, stop), name="run-report", daemon=True)
    heartbeat.start()
    try:
        yield
    finally:
        stop.set()
        heartbeat.join(timeout=5 * POLL_S)
        run.publish()
        os.environ.pop(WORKER_ENV, None)
        _ACTIVE.clear()


def _beat(run, stop):
    """Publishes the run every second, whatever a step says."""
    while not stop.wait(POLL_S):
        run.publish()


def start_file(path):
    """``path`` is under way."""
    if "run" in _ACTIVE:
        _ACTIVE["run"].start_file(path)


def know_length(measure):
    """The file under way plays ``measure()`` seconds; not asked in the plain console, and an error is no news."""
    if "run" in _ACTIVE:
        with contextlib.suppress(OSError, ValueError, RuntimeError, TypeError):
            _ACTIVE["run"].know_length(float(measure()))


def enter(step):
    """The file under way reached ``step``."""
    if "run" in _ACTIVE:
        _ACTIVE["run"].enter(step)


def note_share(step, done, total):
    """``step`` did ``done`` of ``total`` parts."""
    if "run" in _ACTIVE:
        _ACTIVE["run"].own_progress(step, _share(done, total))


def end_file(path, state):
    """``path`` is finished."""
    if "run" in _ACTIVE:
        _ACTIVE["run"].end_file(path, state)


def note_log(level, message):
    """A line was logged; an error is the reason of the file under way, should it fail."""
    if level == "ERROR" and "run" in _ACTIVE:
        _ACTIVE["run"].note_error(str(message))


def note_bar(prefix, done, total):
    """A progress bar stands at ``done`` of ``total``: of a step of this process, or of the translation process."""
    if "run" in _ACTIVE:
        for step, words in OWN_BARS.items():
            if words in prefix:
                note_share(step, done, total)
    elif os.environ.get(WORKER_ENV):
        _write_worker(os.environ[WORKER_ENV], prefix, _share(done, total))


def _share(done, total):
    """``done`` of ``total`` from 0 to 1."""
    try:
        return min(1.0, max(0.0, float(done) / float(total)))
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _write_worker(target, prefix, share):
    """The translation process's bar: this language's share within all of them."""
    match = _LANGUAGE_BAR.search(prefix)
    if match is None:
        return
    number, count, language = int(match[1]), int(match[2]), match[3].strip()
    said = {"share": (number - 1 + share) / count, "detail": f"{language}, {number} of {count}"}
    partial = Path(target).with_suffix(".partial")
    with contextlib.suppress(OSError):
        partial.write_text(json.dumps(said), encoding="utf-8")
        os.replace(partial, target)
