"""A run started by the text interface stops when the interface is gone, as when its window is closed.

The interface hands the run its identity (``INTERFACE_ENV``: the process id and its start, so a reused id never passes
for it) and the run watches it from a daemon thread. Once the interface no longer exists, the run ends its own
subprocesses and itself, and leaves its work directory for a resume, as any interrupted run does.
"""

import importlib
import os
import sys
import threading
from pathlib import Path

INTERFACE_ENV = "ASG_INTERFACE_PARENT"
EXIT_PARENT_GONE = 3
POLL_SECONDS = 5.0
# A process's start, read so that it never moves while the process lives. psutil's create_time() on Linux adds the boot
# time, which it derives from the wall clock: a clock step moves it. The kernel's count of clock ticks from boot to the
# start (field 22 of /proc/<pid>/stat, counted after the ")" that closes field 2) does not.
_STARTTIME_FIELD = 19


def _psutil():
    """psutil, loaded only when a run is watched: the plain console works without it."""
    return importlib.import_module("psutil")


def _linux_start_ticks(pid, proc=Path("/proc")):
    """The process's start in clock ticks from boot; FileNotFoundError once it is gone."""
    stat = (proc / str(pid) / "stat").read_text(encoding="ascii", errors="replace")
    return stat.rsplit(")", 1)[1].split()[_STARTTIME_FIELD]


def _start_identity(process):
    """A start identity that a clock step leaves alone, compared exactly."""
    if sys.platform.startswith("linux"):
        return f"ticks{_linux_start_ticks(process.pid)}"
    return repr(process.create_time())


def token():
    """This process as a parent: ``<pid>:<start identity>``."""
    me = _psutil().Process()
    return f"{me.pid}:{_start_identity(me)}"


def alive(parent):
    """Whether the process ``parent`` (a ``token``) still runs; an unreadable token reads alive."""
    psutil = _psutil()
    try:
        pid, started = parent.split(":", 1)
        process = psutil.Process(int(pid))
        return process.status() != psutil.STATUS_ZOMBIE and _start_identity(process) == started
    except (psutil.NoSuchProcess, FileNotFoundError):
        return False
    except (ValueError, IndexError, OSError, psutil.Error):
        return True


def _watch(parent, stop, event, interval):
    """Looks at the parent every ``interval`` seconds; calls ``stop`` once when it is gone."""
    while not event.wait(interval):
        if not alive(parent):
            stop()
            return


def start_watchdog(stop, environ=None, interval=POLL_SECONDS):
    """Calls ``stop`` once the interface the environment names is gone.

    Returns the thread's stop event, or None for a run nobody's interface started.
    """
    parent = (os.environ if environ is None else environ).get(INTERFACE_ENV, "").strip()
    if not parent:
        return None
    event = threading.Event()
    threading.Thread(target=_watch, args=(parent, stop, event, interval), name="interface-watchdog", daemon=True).start()
    return event
