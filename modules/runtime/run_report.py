"""What a run tells the program that started it: ``$ASG_REPORT_FILE``, one JSON object replaced whole.

The text interface (``modules/tui``) runs the plain app as a child and reads this file. It lies in a private folder the
interface made under the temp directory, never in the input folder. Nothing here changes a run: without the variable
every call returns at once, and a report that cannot be written is skipped.

    {"files": [{"path": ..., "state": "queued|running|done|already|no_speech|failed", "length_s": ..., "took_s": ..., "reason": ...}],
     "file": {"length_s": ..., "elapsed_s": ..., "left_s": ..., "steps": [{"text", "state", "took_s", "left_s"}]},
     "fraction": 0.37, "left_s": 511.0, "elapsed_s": 302.0, "activity": "Writing down the speech"}
"""

import contextlib
import json
import os
import threading
import time
from pathlib import Path

REPORT_ENV = "ASG_REPORT_FILE"
QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"
ALREADY, NO_SPEECH = "already", "no_speech"


class Report:
    """The run's state and where it is written."""

    def __init__(self, target, paths):
        self.target = Path(target)
        self.files = {str(path): {"state": QUEUED, "length_s": None, "took_s": None, "reason": ""} for path in paths}
        self.progress = {"fraction": 0.0, "left_s": None, "elapsed_s": 0.0, "activity": "", "file": None}
        self.started = {}
        self.lock = threading.RLock()

    def text(self):
        """The report as JSON."""
        return json.dumps({"files": [{"path": path, **facts} for path, facts in self.files.items()], **self.progress})

    def enter(self, path, state):
        """``path`` is now ``state``; a file that ends took the time since it started."""
        with self.lock:
            facts = self.files[str(path)]
            facts["state"] = state
            if state == RUNNING:
                self.started[str(path)] = time.monotonic()
            elif str(path) in self.started:
                facts["took_s"] = time.monotonic() - self.started.pop(str(path))
            self.write()

    def length(self, path, seconds):
        """How long ``path`` plays."""
        with self.lock:
            self.files[str(path)]["length_s"] = seconds

    def reason(self, path, text):
        """Why ``path`` fails, if it does: its last error."""
        with self.lock:
            self.files[str(path)]["reason"] = text

    def show(self, **progress):
        """How far the whole run is."""
        with self.lock:
            self.progress = progress
            self.write()

    def write(self):
        """Replaces the file; a reader that has it open on Windows makes the replace fail, and the next write says more."""
        partial = self.target.with_suffix(".partial")
        with contextlib.suppress(OSError):
            partial.write_text(self.text(), encoding="utf-8")
            os.replace(partial, self.target)


def read(path):
    """The report at ``path``; an empty dict before the first one, or while it is being replaced."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}
