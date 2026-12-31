"""Opens the text interface where it can run, and says what the plain console has to do where it cannot."""

import contextlib
import importlib
import os
import tempfile
from collections import namedtuple
from pathlib import Path

from modules.configuration import asr_settings, cli, config
from modules.configuration.config_edit import ConfigFile, Refused, judged

from . import gate

# start.bat keeps the window open after the app; it leaves that out when this file exists: the person closed the
# interface themselves.
CLOSED_ENV = "ASG_TUI_CLOSED_FILE"
# The plain console takes over, with these arguments and these entries of the queue.
PlainConsole = namedtuple("PlainConsole", "argv entries", defaults=((),))


class Trouble(contextlib.AbstractContextManager):
    """Keeps an error of the interface from ending the app: the plain console can still do the work."""

    def __init__(self):
        self.error = None

    def __exit__(self, _kind, error, _traceback):
        self.error = error if isinstance(error, Exception) else None
        return self.error is not None

    def happened(self):
        """Whether there was one."""
        return self.error is not None

    def text(self):
        """The error in words."""
        return f"{type(self.error).__name__}: {self.error}"


def _without_switches(argv):
    """The arguments without the one that only this program reads."""
    return [arg for arg in argv if arg != gate.NO_TUI_FLAG]


def run(argv, environ=None):
    """The exit status of a run in the interface, or a ``PlainConsole``."""
    environ = os.environ if environ is None else environ
    if gate.silent_no(argv, environ):
        return PlainConsole(_without_switches(argv))
    args = cli.parse(argv)
    reason = gate.obstacle(environ)
    if reason:
        print(f">> Plain console: {reason}.")
        return PlainConsole(argv)
    with Trouble() as trouble:
        app_class = importlib.import_module("modules.tui.app").SubtitleApp
    if trouble.happened():
        print(f">> Plain console: the text interface could not be loaded ({trouble.text()}).")
        return PlainConsole(argv)
    return _open(app_class, argv, args, environ)


@contextlib.contextmanager
def console_argv(plain):
    """The arguments of the plain console; the entries go in a private list, which keeps the folder each was chosen by."""
    if not plain.entries:
        yield plain.argv
        return
    with tempfile.TemporaryDirectory(prefix="asg-ui-") as folder:
        listed = Path(folder) / "files.json"
        cli.write_list(listed, plain.entries)
        yield [*plain.argv, "--files-from", str(listed)]


def _take_settings(args):
    """The app's settings as a run will read them: the file types, and the engine that is shown."""
    asr_settings.set_cli_override(args.asr)
    config.try_settings({}, None, lambda *_said, **_options: None)
    with contextlib.suppress(Refused):
        judged(ConfigFile().content)


def _create(app_class, args):
    """The interface with the files of the command line."""
    chosen = cli.selected(args)
    roots = {Path(item.path): Path(item.root) for item in chosen if item.root}
    return app_class([Path(item.path) for item in chosen], roots=roots, close_when_done=args.no_pause, options=cli.option_args(args))


def _open(app_class, argv, args, environ):
    """Shows the interface until it is closed."""
    _take_settings(args)
    app = _create(app_class, args)
    with Trouble() as trouble:
        try:
            app.run()
        finally:
            app.shut_down()
    if trouble.happened():
        print(f">> The text interface stopped: {trouble.text()}")
    if app.outcome is None:
        return _take_over(app, argv, args)
    _say_goodbye(app, environ)
    return app.outcome


def _take_over(app, argv, args):
    """The interface broke down: the plain console goes on with the files that are not finished yet."""
    left = app.unfinished()
    if len(app.queue) and not left:
        print(">> The text interface stopped working; every file was finished already.")
        return app.status()
    print(f">> The text interface stopped working. Going on in the plain console ({gate.TUI_ENV}=0 always uses it).")
    return PlainConsole(cli.option_args(args), tuple(left)) if left else PlainConsole(argv)


def _say_goodbye(app, environ):
    """What was done, left in the terminal after the interface is gone."""
    if len(app.queue) and app.phase != "queue":
        print(app.summary().replace(" See the log (Ctrl+L) for the reason.", f" The reasons are in {config.LOG_FILE}."))
        for entry in app.queue.having("done", "already"):
            print(f"  {entry.output}")
    marker = environ.get(CLOSED_ENV)
    if marker:
        with contextlib.suppress(OSError):
            Path(marker).write_text("closed\n", encoding="utf-8")
