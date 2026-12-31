"""The settings screen (modules/tui/settings.py)."""

import asyncio
import unittest
from pathlib import Path

import pytest
from textual.widgets import Input, OptionList, Static

from modules.configuration.config_edit import RULES, ConfigFile, Setting, problem
from modules.tui import app as tui
from modules.tui import settings, shell, theme
from tests.modules.tui.tui_pilot import PatientPilot

CHECK = unittest.TestCase()

SHIPPED = Path(__file__).resolve().parents[3] / "config.yaml"


@pytest.fixture(name="file")
def _file(tmp_path, monkeypatch):
    target = tmp_path / "config.yaml"
    target.write_bytes(SHIPPED.read_bytes())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(theme.os_accent, "read", lambda: (None, None))
    return target


def drive(steps):
    """Runs `steps(app, pilot)` with the settings open."""

    async def session():
        app = tui.SubtitleApp()
        async with app.run_test(size=(110, 34)) as pilot:
            patient = PatientPilot(app, pilot)
            await patient.press("f2")
            await steps(app, patient)

    asyncio.run(session())


def _value(file, key):
    return ConfigFile(file).get(key).value


def _said(app):
    return str(app.screen.query_one("#said", Static).content)


def test_the_engine_is_picked_and_shown_and_names_the_output(file):
    async def steps(app, pilot):
        CHECK.assertEqual([setting.key for setting in app.screen.shown], list(settings.EVERYDAY))
        await pilot.press("enter")
        await pilot.press("down", "down", "enter")
        CHECK.assertIn("Speech engine is now canary", _said(app))
        await pilot.press("escape")
        CHECK.assertEqual((app.engine, str(app.query_one("#engine", Static).content)), ("canary", "Engine: canary"))

    drive(steps)
    CHECK.assertEqual(_value(file, "asr.engine"), "canary")


def test_a_switch_turns_over_and_back(file):
    async def steps(app, pilot):
        await pilot.press("down", "down", "down", "enter")
        CHECK.assertIs(_value(file, "whisper.use_vocal_separation"), False)
        CHECK.assertEqual(app.screen.query_one("#settings", OptionList).highlighted, 3)
        await pilot.press("enter")
        await pilot.click("#close")

    drive(steps)
    CHECK.assertEqual(file.read_bytes(), SHIPPED.read_bytes())


def test_any_setting_is_found_by_name_and_a_wrong_value_is_refused(file):
    async def steps(app, pilot):
        app.screen.query_one("#search").focus()
        await pilot.press(*"length pen", "enter")
        CHECK.assertEqual([setting.key for setting in app.screen.shown], ["nllb.length_penalty"])
        CHECK.assertIn("ength", str(app.screen.query_one("#about", Static).content))
        await pilot.press("enter")
        app.screen.query_one(Input).value = "loud"
        await pilot.press("enter")
        CHECK.assertIn("nllb.length_penalty takes a number", _said(app))
        await pilot.press("enter")
        app.screen.query_one(Input).value = "0.5"
        await pilot.press("enter")
        await pilot.press("enter", "escape")
        app.screen.query_one("#search", Input).value = "no such thing"
        await pilot.pause()
        CHECK.assertEqual(app.screen.shown, [])
        await pilot.press("down")

    drive(steps)
    CHECK.assertEqual(_value(file, "nllb.length_penalty"), 0.5)


def test_leaving_a_pick_changes_nothing(file):
    async def steps(_app, pilot):
        await pilot.press("enter", "escape", "escape")

    drive(steps)
    CHECK.assertEqual(file.read_bytes(), SHIPPED.read_bytes())


def test_a_file_that_cannot_be_read_says_so(file):
    file.write_text("- nothing\n", encoding="utf-8")

    async def steps(app, _pilot):
        CHECK.assertIn("not a valid settings file", app.said)
        CHECK.assertEqual(len(app.screen_stack), 1)
        app.phase = shell.RUN
        allowed = app.check_action("settings", ())
        app.phase = shell.QUEUE
        CHECK.assertIs(allowed, False)

    drive(steps)


def test_the_words_for_values():
    CHECK.assertEqual(settings.value_text(Setting("a", "")), "(empty)")
    CHECK.assertEqual(settings.value_text(Setting("whisper.language", None)), "(automatic)")
    CHECK.assertEqual(settings.options_of(Setting("debug_logging", True)), settings.ON_OFF)
    CHECK.assertEqual(settings.options_of(Setting("models.nllb", "auto")), {})


def test_every_everyday_setting_offers_values_the_app_takes():
    for key, everyday in settings.EVERYDAY.items():
        CHECK.assertFalse([value for value in everyday.options if problem(Setting(key, RULES[key].default), value)])


def test_a_language_is_typed_and_taken_back(file):
    async def steps(app, pilot):
        await pilot.press("down", "down", "enter")
        await pilot.press("n", "o", "enter")
        CHECK.assertEqual(_value(file, "whisper.language"), "no")
        await pilot.press("enter", "backspace", "backspace", "enter")
        CHECK.assertIn("Spoken language is now (automatic)", _said(app))

    drive(steps)
    CHECK.assertIs(_value(file, "whisper.language"), None)
