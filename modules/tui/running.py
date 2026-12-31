"""A run seen from the interface: starting it, following it, stopping it, and leaving with its result."""

from functools import partial
from pathlib import Path

from . import dialogs, wording
from .file_queue import FAILED, FINISHED, RUNNING, STOPPED, WAITING, apply
from .log_card import LogCard
from .run_card import RunCard
from .runner import Run
from .shell import QUEUE, RESULTS, RUN, Shell

ENDS_WHEN_STOPPED = {WAITING: STOPPED, RUNNING: STOPPED}
ENDS_WHEN_LOST = {WAITING: FAILED, RUNNING: FAILED}
EXIT_OK, EXIT_FAILED, EXIT_NOTHING_RAN = 0, 1, 2


class RunningShell(Shell):
    """The screen with a run behind it."""

    def __init__(self, close_when_done=False, run_class=Run, options=()):
        super().__init__()
        self.close_when_done, self.start_run = close_when_done, partial(run_class, options=options)
        self.run_child, self.last_report = None, {}
        self.outcome = None

    def _retry(self):
        self.queue.move((FAILED, STOPPED), WAITING)
        self.action_start()

    def action_start(self):
        """Subtitles the waiting files."""
        if self.phase != RUN and self.queue.having(WAITING):
            self._start()

    def _start(self):
        self.run_child, self.last_report = self.start_run(self.queue.having(WAITING)), {}
        self.query_one(LogCard).error = ""
        self.notes = {path: note for path, note in self.notes.items() if path not in self.run_child.files}
        try:
            self.run_child.start()
        except OSError as exc:
            self._finish_run()
            self.phase = QUEUE
            self._refresh_all()
            self.say(f"Could not start: {exc}", warn=True)
            return
        self.phase = RUN
        self.query_one(RunCard).begin(self.engine)
        self.say("")
        self._refresh_all()
        self._show_progress()

    def removable(self):
        """Not the files of the run under way either: its child has them already."""
        running = self.run_child.entries if self.run_child is not None else ()
        return [entry for entry in super().removable() if not any(entry is own for own in running)]

    def tick(self):
        """Four times a second: the child's lines, its report, and whether it has ended."""
        if self.phase != RUN:
            return
        code = self.run_child.exit_code()
        self._take_lines(self.run_child.drain())
        self._take_report(self.run_child.report())
        if code is not None:
            self._run_ended(code)

    def _take_lines(self, lines):
        for line in lines:
            self.query_one(LogCard).note(line)
            self.query_one(RunCard).note(line)

    def _note_failures(self):
        """A file that has just failed gets its reason: the one the child reported for it, else the last error of the log.

        A child that crashed left neither; its last line then says what happened.
        """
        log = self.query_one(LogCard)
        reported = wording.reasons(self.last_report)
        failed = [entry.path for entry in self.queue.having(FAILED) if entry.path not in self.notes]
        for path in failed:
            self.notes[path] = reported.get(path) or log.error_or_latest()

    def _take_report(self, report):
        if not report or report == self.last_report:
            return
        changed = report.get("files") != self.last_report.get("files")
        self.last_report = report
        if changed:
            apply(report, self.run_child.entries)
            self._note_failures()
            self._refresh_table()
        self._show_progress()

    def _show_progress(self):
        report = self.last_report
        stopping = self.run_child is not None and self.run_child.stop_asked
        doing = "Stopping..." if stopping else report.get("activity") or "Starting..."
        self.query_one(RunCard).show(report, self._now_text(doing))

    def _now_text(self, doing):
        files = self.last_report.get("files", ())
        running = [Path(item["path"]).name for item in files if item["state"] == RUNNING]
        if not running:
            return doing
        ended = sum(item["state"] in (FAILED, *FINISHED) for item in files)
        return f"{doing}\nFile {min(len(files), ended + 1)} of {len(files)}: {', '.join(running)}"

    def _run_ended(self, code):
        stopped = self.run_child.stop_asked
        self._drop_question()
        self._settle(self.run_child, stopped)
        self._note_failures()
        self._finish_run()
        if self.queue.having(WAITING) and not stopped:
            self._start()
            return
        self.phase = RESULTS
        self.bell()
        self._refresh_all()
        self.say(self.summary(), warn=code != 0 or bool(self.queue.having(FAILED)))
        self._focus_results()
        if self.close_when_done:
            self.exit_with_result()

    def _drop_question(self):
        """Nothing is left to stop: the question still on screen goes unanswered."""
        if isinstance(self.screen, dialogs.Question):
            self.pop_screen()

    def _settle(self, run, stopped):
        """Every file of the run gets its last state: one the child never finished was stopped, or lost with it."""
        ends = ENDS_WHEN_STOPPED if stopped else ENDS_WHEN_LOST
        for entry in run.entries:
            entry.state = ends.get(entry.state, entry.state)

    def _finish_run(self):
        if self.run_child is not None:
            self.run_child.close()
            self.run_child = None

    def _focus_results(self):
        self.query_one("#retry" if self.queue.having(FAILED, STOPPED) else "#quit").focus()

    def summary(self):
        """How many files ended how."""
        return wording.summary(self.queue)

    # Leaving

    def action_help_quit(self):
        """Ctrl+C of the base class."""
        self.action_interrupt()

    def action_interrupt(self):
        """Ctrl+C: asks before it stops a run, and stops at once when pressed again; without a run it quits."""
        if self.phase != RUN:
            self.exit_with_result()
        elif len(self.screen_stack) > 1 or self.run_child.stop_asked:
            self._stop_run()
        else:
            self._ask_to_stop(lambda yes: self._stop_run() if yes else None)

    def _ask_to_stop(self, answered):
        text = "The files already done stay. The one in progress goes on from its last finished step when you start it again."
        self.push_screen(dialogs.Question("Stop the run?", text, "Stop", "Keep going"), answered)

    def _stop_run(self):
        while len(self.screen_stack) > 1:
            self.pop_screen()
        if self.phase == RUN:
            self.run_child.stop()
            self._show_progress()

    async def action_quit(self):
        """Ctrl+Q: asks first while a run is on."""
        if self.phase != RUN:
            self.exit_with_result()
        elif len(self.screen_stack) == 1:
            self._ask_to_stop(lambda yes: self.exit_with_result() if yes else None)

    def exit_with_result(self):
        """Leaves with the exit status the plain console would give."""
        if self.phase == RUN:
            self._settle(self.run_child, True)
        self.outcome = self.status()
        self.exit(self.outcome)

    def status(self):
        """The exit status the plain console would give."""
        if self.queue.having(FAILED, STOPPED):
            return EXIT_FAILED
        return EXIT_OK if self.queue.having(*FINISHED) else EXIT_NOTHING_RAN

    def unfinished(self):
        """The files the plain console has to take over when this interface breaks down."""
        return [entry for entry in self.queue.entries.values() if entry.state not in FINISHED]

    def shut_down(self):
        """Leaves no child behind, however the interface ended."""
        self._finish_run()
