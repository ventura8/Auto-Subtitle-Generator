"""How far one file is, read from the time its steps take, for the text interface's percentage and time left.

The steps are nothing like equal: with every language on, nearly all of the time goes into the translation. Counting
steps would say little, so each has an expected cost: a fixed part (loading its model) and seconds per second of video.
What is left is the cost of the steps to come at this machine's measured pace. The costs are only a starting point:
every finished step corrects the pace, and a step that reports its own progress is timed by that.
"""

import time
from collections import namedtuple

WAITING, RUNNING, DONE = "waiting", "running", "done"
PREPARE, SEPARATE, TRANSCRIBE, TRANSLATE, MUX = "prepare", "separate", "transcribe", "translate", "mux"
Step = namedtuple("Step", "name text fixed_s rate")
# The expected costs weigh as much as this many measured seconds.
PRIOR_S = 30.0
# A step past its expected time is taken to need this share of the time it already took.
OVERRUN_SHARE = 0.25
# A step's own progress is believed once it ran this long and reached this share.
OWN_MIN_S = 5.0
OWN_MIN_SHARE = 0.02


def plan(separation, languages):
    """The steps of a file, with or without vocal separation, translated into ``languages`` languages."""
    steps = [
        Step(PREPARE, "Preparing", 2.0, 0.002),
        Step(SEPARATE, "Separating the voice", 15.0, 0.05) if separation else None,
        Step(TRANSCRIBE, "Writing down the speech", 20.0, 0.05),
        Step(TRANSLATE, "Translating the subtitles", 15.0 + 2.0 * languages, 0.004 * languages) if languages else None,
        Step(MUX, "Writing the video", 1.0, 0.002),
    ]
    return [step for step in steps if step]


class Phases:
    """One file's steps: what each one took, which is running, and the seconds left. Its caller holds the lock."""

    def __init__(self, media_s, steps, clock=time.monotonic):
        self.media_s, self.steps, self.clock = media_s, steps, clock
        self.at, self.took = 0, {}
        self._since, self._own = clock(), (0.0, clock())

    def begin(self, name):
        """The step ``name`` starts and the running one ends; a step not in the plan, or passed already, is no news."""
        names = [step.name for step in self.steps]
        if name not in names[self.at + 1 :]:
            return
        now = self.clock()
        self.took[names[self.at]] = now - self._since
        self.at, self._since, self._own = names.index(name), now, (0.0, now)

    def own_progress(self, share):
        """The running step says it is this far, 0 to 1."""
        self._own = (min(1.0, max(0.0, share)), self.clock())

    def running(self):
        """The step under way."""
        return self.steps[self.at]

    def _due(self, step):
        """What the step is expected to take on the machine the costs were set for."""
        return step.fixed_s + step.rate * self.media_s

    def _spent(self):
        """The seconds the running step took so far."""
        return self.clock() - self._since

    def pace(self):
        """This machine's time over the expected time, from the finished steps and a running one past its time."""
        finished = [step for step in self.steps if step.name in self.took]
        took, due = sum(self.took.values()), sum(map(self._due, finished))
        running_due, spent = self._due(self.running()), self._spent()
        if spent > running_due:
            took, due = took + spent, due + running_due
        return (PRIOR_S + took) / (PRIOR_S + due)

    def _running_left(self, pace):
        """The seconds the running step still needs: by its own progress where it has some."""
        spent, (share, seen) = self._spent(), self._own
        ran = seen - self._since
        if share >= OWN_MIN_SHARE and ran >= OWN_MIN_S:
            return max(0.0, ran * (1.0 - share) / share - (self.clock() - seen))
        return max(self._due(self.running()) * pace - spent, OVERRUN_SHARE * spent)

    def left(self):
        """The seconds this file still needs."""
        pace = self.pace()
        return self._running_left(pace) + pace * sum(map(self._due, self.steps[self.at + 1 :]))

    def overview(self):
        """Every step in order as the interface shows it; one that was skipped (a resumed file) is left out."""
        pace = self.pace()
        rows = [self._row(index, step, pace) for index, step in enumerate(self.steps)]
        return [row for row in rows if row]

    def _row(self, index, step, pace):
        """One step's state and times."""
        if index == self.at:
            return _row_of(step, RUNNING, self._spent(), self._running_left(pace))
        if index > self.at:
            return _row_of(step, WAITING, 0.0, pace * self._due(step))
        return _row_of(step, DONE, self.took[step.name], 0.0) if step.name in self.took else None


def _row_of(step, state, took_s, left_s):
    """A step as the report carries it."""
    return {"text": step.text, "state": state, "took_s": took_s, "left_s": left_s}


def whole(media_s, steps, pace):
    """The seconds a file that has not started needs at this pace."""
    return pace * sum(step.fixed_s + step.rate * media_s for step in steps)


def format_duration(seconds):
    """``H:MM:SS``."""
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
