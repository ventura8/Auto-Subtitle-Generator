"""The card of a run: small, expanded, and what it says (modules/tui/run_card.py)."""

import asyncio
import unittest
from unittest.mock import Mock

import pytest
from textual.widgets import Static

from modules.tui import app as tui
from modules.tui import log_card, run_card, shell, theme, wording
from tests.modules.tui.tui_pilot import PatientPilot

CHECK = unittest.TestCase()

STEPS = [
    {"text": "Separating the voice", "state": "done", "took_s": 102.0, "left_s": 0.0},
    {"text": "Writing down the speech", "state": "running", "took_s": 60.0, "left_s": 90.0},
    {"text": "Translating the subtitles", "state": "waiting", "took_s": 0.0, "left_s": 300.0},
]
FILE = {"length_s": 1200.0, "elapsed_s": 150.0, "left_s": 450.0, "steps": STEPS}
REPORT = {"fraction": 0.25, "elapsed_s": 150.0, "left_s": 450.0, "activity": "Writing", "file": FILE}


def _text(app, name):
    return str(app.query_one(name, Static).content)


def drive(steps, monkeypatch, size=(120, 30)):
    """Runs `steps(app, pilot, card)` on a screen that shows a run."""
    monkeypatch.setattr(theme.os_accent, "read", lambda: (None, None))

    async def session():
        app = tui.SubtitleApp()
        async with app.run_test(size=size) as pilot:
            app.phase = shell.RUN
            app.run_child = Mock(stop_asked=None, **{"exit_code.return_value": None, "drain.return_value": [], "report.return_value": {}})
            app._refresh_all()
            card = app.query_one(run_card.RunCard)
            card.begin("auto")
            card.show(REPORT, "Writing\nFile 1 of 1: clip.mp4")
            await pilot.pause()
            await steps(app, PatientPilot(app, pilot), card)
            app.phase = shell.QUEUE

    asyncio.run(session())


def _starts(app):
    """The first step's name and every fact, as the card shows them."""
    return {_text(app, "#steps")[:24], *_text(app, "#facts").splitlines()}


def test_it_opens_small_and_expands_with_a_key_and_a_click(monkeypatch):
    async def steps(app, pilot, card):
        CHECK.assertEqual((app.query_one("#details").display, _text(app, "#more")), (False, "[+] Show details (F3)"))
        small = card.size.height
        await pilot.press("f3")
        await pilot.pause()
        CHECK.assertGreater(card.size.height, small)
        CHECK.assertLessEqual({"[x] Separating the voice", "Speed        2.0 times playing speed"}, _starts(app))
        await pilot.click("#more")
        CHECK.assertFalse(card.expanded)

    drive(steps, monkeypatch)


def test_the_log_and_the_details_take_turns(monkeypatch):
    async def steps(app, pilot, card):
        await pilot.press("f3", "ctrl+l")
        CHECK.assertEqual((card.expanded, app.query_one("#log").display), (False, True))
        await pilot.press("f3")
        CHECK.assertEqual((card.expanded, app.query_one("#log").display), (True, False))

    drive(steps, monkeypatch, size=(80, 24))


def test_the_log_card_shows_the_newest_line_and_opens_on_a_click(monkeypatch):
    async def steps(app, pilot, _card):
        log = app.query_one(log_card.LogCard)
        app._take_lines(["one line", "the newest line", "  "])
        CHECK.assertEqual((_text(app, "#log-more"), _text(app, "#latest")), ("[+] Show log (Ctrl+L)", "the newest line"))
        await pilot.click("#log-more")
        await pilot.pause()
        CHECK.assertEqual((log.expanded, len(app.query_one("#log").lines)), (True, 3))
        await pilot.click("#log")
        CHECK.assertEqual((log.expanded, _text(app, "#log-more"), _text(app, "#latest")), (True, "[-] Hide log (Ctrl+L)", ""))
        await pilot.press("ctrl+l")
        CHECK.assertEqual((log.expanded, _text(app, "#latest")), (False, "the newest line"))

    drive(steps, monkeypatch)


def test_before_a_run_there_is_no_log_card(monkeypatch):
    async def steps(app, pilot, _card):
        app.phase = shell.QUEUE
        app._refresh_all()
        await pilot.pause()
        CHECK.assertEqual((app.query_one(log_card.LogCard).display, app.check_action("log", ())), (False, False))

    drive(steps, monkeypatch)


def test_the_engine_auto_chose(monkeypatch):
    async def steps(app, _pilot, card):
        card.note("  [Canary] 14 speech spans in 'ro'")
        card.expand(True)
        CHECK.assertIn("canary (auto)", _text(app, "#facts"))
        card.note("  [Whisper] Config: No Input Prompt")
        CHECK.assertEqual(card.engine, "whisper (auto)")
        card.begin("parakeet")
        card.note("  [Whisper] Config: No Input Prompt")
        CHECK.assertEqual(card.engine, "parakeet")

    drive(steps, monkeypatch)


@pytest.mark.parametrize(("step", "ending"), [(STEPS[0], "0:01:42"), (STEPS[1], "0:01:00, 0:01:30 left"), (STEPS[2], "about 0:05:00")])
def test_a_step_says_its_time(step, ending):
    CHECK.assertTrue(run_card.step_line(step).endswith(ending))


def test_facts_that_are_not_known_are_left_out():
    unknown = run_card.file_facts({**FILE, "length_s": None, "elapsed_s": 0.0, "left_s": 0.0})
    CHECK.assertEqual(run_card.facts_text(unknown).splitlines(), ["This file    0%, about 0:00:00 left"])
    CHECK.assertEqual(run_card.file_facts(None), {})
    CHECK.assertEqual(run_card.speed_text(10.0, 0.0), "")
    CHECK.assertEqual(wording.time_text(None), "")
