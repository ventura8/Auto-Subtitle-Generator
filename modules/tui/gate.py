"""Whether the text interface can run here; every no is a reason, and the plain console takes over."""

import ctypes
import importlib.util
import os
import shutil
import sys

from modules.runtime import console_check

TUI_ENV = "ASG_TUI"
NO_TUI_FLAG = "--no-tui"
MIN_COLUMNS, MIN_ROWS = 60, 18
_PLAIN_FLAGS = frozenset((NO_TUI_FLAG, "-h", "--help", "--version"))
_OFF = ("0", "false", "no", "off")
_ON = ("1", "true", "yes", "on")
_SPI_GETSCREENREADER = 0x0046


def _setting(environ):
    """What the variable says."""
    return environ.get(TUI_ENV, "").strip().lower()


def screen_reader_running():
    """Whether Windows says a screen reader is on: it reads lines, not a screen that redraws itself."""
    if sys.platform != "win32":
        return False
    flag = ctypes.c_int(0)
    try:
        user32 = getattr(ctypes, "windll").user32
        return bool(user32.SystemParametersInfoW(_SPI_GETSCREENREADER, 0, ctypes.byref(flag), 0) and flag.value)
    except (AttributeError, OSError):
        return False


def _too_small():
    """The window's size when it is too small."""
    size = shutil.get_terminal_size((80, 24))
    if size.columns < MIN_COLUMNS or size.lines < MIN_ROWS:
        return f"the window is {size.columns}x{size.lines}; it needs {MIN_COLUMNS}x{MIN_ROWS}"
    return None


def _missing_library():
    """An install from before the interface has no Textual."""
    return "Textual is not installed; run the installer again to get it" if importlib.util.find_spec("textual") is None else None


def _dumb_terminal(environ):
    """A terminal that only prints lines."""
    return "this terminal cannot draw it (TERM=dumb)" if environ.get("TERM", "").lower() == "dumb" else None


def _screen_reader():
    """A screen reader has nothing to read here."""
    return f"a screen reader is running ({TUI_ENV}=1 opens it anyway)" if screen_reader_running() else None


def silent_no(argv, environ):
    """A no nobody needs explained: asked for, a help screen, or no person at the terminal."""
    if not _PLAIN_FLAGS.isdisjoint(argv) or _setting(environ) in _OFF:
        return True
    return not console_check.person_present()


def obstacle(environ=None):
    """Why this terminal cannot show the interface, in words, or None."""
    environ = os.environ if environ is None else environ
    checks = [_missing_library(), _dumb_terminal(environ)]
    if _setting(environ) not in _ON:
        checks += [_screen_reader(), _too_small()]
    return next(filter(None, checks), None)
