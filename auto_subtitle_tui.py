#!/usr/bin/env python3
"""What start.bat and start.sh open: the full-screen interface, or the plain console where it cannot run.

``auto_subtitle.py`` is the plain console and does all the work, the interface's too (as a child). It is loaded only
when it is needed here: it brings PyTorch, and this process stays open for as long as the run takes.
"""

import importlib
import sys

from modules.configuration import cli
from modules.tui import launch


def main():
    """Run the app and return the process exit status."""
    outcome = launch.run(sys.argv[1:])
    if not isinstance(outcome, launch.PlainConsole):
        return outcome
    cli.hand_over(outcome.entries)
    sys.argv[1:] = outcome.argv
    return importlib.import_module("auto_subtitle").main()


if __name__ == "__main__":
    sys.exit(main())
