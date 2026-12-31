"""The text interface on Textual's test terminal: adding files every way, a run, stopping and leaving (modules/tui/app.py)."""

import asyncio
import unittest

import pytest
from textual import events
from textual.widgets import Button, DataTable, OptionList

from modules.tui import app as tui
from modules.tui import dialogs, running, shell, theme, wording
from modules.tui.browse import DRIVES, Browser
from tests.modules.tui.tui_pilot import PatientPilot

CHECK = unittest.TestCase()


class FakeRun:
    """A run the test moves on by hand."""

    refuses = False

    def __init__(self, entries, options=()):
        self.entries, self.options, self.stop_asked = list(entries), options, None
        self.files = [entry.path for entry in self.entries]
        self.code, self.lines, self.said, self.closed = None, [], {}, False

    def start(self):
        if self.refuses:
            raise OSError("no more processes")

    def drain(self):
        lines, self.lines = self.lines, []
        return lines

    def report(self):
        return self.said

    def exit_code(self):
        return self.code

    def stop(self):
        self.stop_asked, self.code = 1.0, 1

    def close(self):
        self.closed = True

    def states(self, *states, **more):
        self.said = {"files": [{"path": str(path), "state": state} for path, state in zip(self.files, states)], **more}


@pytest.fixture(name="videos")
def _videos(tmp_path, monkeypatch):
    monkeypatch.setattr(theme.os_accent, "read", lambda: ("#637593", True))
    monkeypatch.setattr(tui, "INPUT_DIR", tmp_path / "input")
    files = [tmp_path / "clip one.mp4", tmp_path / "clip two.mkv"]
    for file in files:
        file.write_bytes(b"0" * 2000)
    return files


def drive(steps, paths=(), size=(110, 34), **options):
    """Runs `steps(app, pilot)` in the interface; returns the app."""

    async def session():
        app = tui.SubtitleApp(paths, run_class=options.pop("run_class", FakeRun), **options)
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.2 if paths else 0)
            await steps(app, PatientPilot(app, pilot))
        return app

    return asyncio.run(session())


async def turn(app, pilot):
    """One tick of the clock."""
    app.tick()
    await pilot.pause()


def test_files_dropped_as_a_paste(videos):
    async def steps(app, pilot):
        app.post_message(events.Paste(" ".join(f'"{path}"' for path in videos)))
        await pilot.pause()
        CHECK.assertEqual(list(app.queue.entries), videos)
        CHECK.assertEqual(app.said, "Added 2 files")
        CHECK.assertEqual(app.query_one("#path").value, "")

    drive(steps)


def test_a_drop_typed_by_the_terminal_needs_no_enter(videos, monkeypatch):
    monkeypatch.setattr(tui.Burst, "dropped", lambda _self: True)

    async def steps(app, pilot):
        app.query_one("#browse").focus()
        for character in f'"{videos[0]}"':
            app.post_message(events.Key(character, character))
        await pilot.pause(tui.QUIET_S + 0.3)
        CHECK.assertEqual(list(app.queue.entries), videos[:1])

    drive(steps)


def test_a_typed_path_waits_for_enter_and_a_wrong_one_stays_to_be_corrected(videos, monkeypatch):
    monkeypatch.setattr(tui.Burst, "dropped", lambda _self: False)

    async def steps(app, pilot):
        app.query_one("#path").value = str(videos[0]) + "x"
        await pilot.pause(tui.QUIET_S + 0.2)
        CHECK.assertFalse(len(app.queue))
        await pilot.press("enter")
        CHECK.assertIn("Not found", app.said)
        CHECK.assertTrue(app.query_one("#path").value.endswith("mp4x"))
        await pilot.press("backspace", "enter")
        CHECK.assertEqual(list(app.queue.entries), videos[:1])

    drive(steps)


def test_the_input_folder(videos):
    async def steps(app, pilot):
        await pilot.press("enter")
        CHECK.assertEqual(app.said, "No video files there")
        tui.INPUT_DIR.rmdir()
        tui.INPUT_DIR.write_bytes(b"")
        app._use_input_folder()
        CHECK.assertIn("Could not open", app.said)

    drive(steps)
    CHECK.assertTrue(videos)


def test_browsing_marks_videos_and_opens_folders(videos):
    async def steps(app, pilot):
        app.queue.add(videos[:1])
        await pilot.press("ctrl+o")
        browser = app.screen
        listing = browser.query_one(OptionList)
        listing.highlighted = 2
        await pilot.press("enter", "enter", "enter")
        CHECK.assertEqual((type(browser), browser.marked), (Browser, videos[1:]))
        await pilot.press("backspace")
        folders = [browser.folder]
        listing.highlighted = 0
        await pilot.press("enter")
        CHECK.assertEqual([*folders, browser.folder], list(videos[0].parents[1:3]))
        browser.folder = DRIVES
        browser._show()
        browser.action_whole_folder()
        await pilot.press("escape")
        await pilot.press("ctrl+o")
        app.screen.marked = videos[1:]
        app.screen._show()
        await pilot.click("#add")
        CHECK.assertEqual(list(app.queue.entries), videos)
        await pilot.press("ctrl+o", "ctrl+a")
        CHECK.assertIn("already in the list", app.said)

    drive(steps)


def test_a_run_from_start_to_results(videos):
    async def steps(app, pilot):
        run = app.run_child
        run.states("already", "running", fraction=0.5, left_s=60.0, elapsed_s=61.0, activity="Translating")
        run.lines = ["one line", "!!! Processing failed for /v/clip two.mkv: No audio track in this file, so there is nothing to do"]
        await turn(app, pilot)
        CHECK.assertIn("File 2 of 2: clip two.mkv", app._now_text("Translating"))
        run.states("already", "failed", fraction=1.0)
        run.code = 1
        await turn(app, pilot)
        CHECK.assertEqual((app.phase, run.closed, "1 already done, 1 failed" in app.said), (shell.RESULTS, True, True))
        reason = wording.state_text(app.queue.entries[videos[1]], app.notes[videos[1]])
        CHECK.assertEqual((reason, [entry.path for entry in app.unfinished()]), ("Failed: No audio track in this file, ...", videos[1:]))
        app.action_log()
        await pilot.click("#retry")
        CHECK.assertEqual(app.run_child.files, videos[1:])
        app.run_child.states("done")
        app.run_child.code = 0
        await turn(app, pilot)
        await pilot.click("#quit")

    CHECK.assertEqual(drive(steps, videos).outcome, running.EXIT_OK)


def test_files_added_during_a_run_are_subtitled_after_it(videos):
    async def steps(app, pilot):
        first = app.run_child
        app.add_paths(videos)
        first.states("done")
        first.code = 0
        await turn(app, pilot)
        CHECK.assertIsNot(app.run_child, first)
        CHECK.assertEqual(app.run_child.files, videos[1:])
        app.run_child.states("done")
        app.run_child.code = 0
        await turn(app, pilot)
        app.queue.remove(videos[1])
        app.add_paths(videos)
        CHECK.assertEqual(app.phase, shell.QUEUE)

    drive(steps, videos[:1])


def test_the_stop_question(videos):
    async def steps(app, pilot):
        await pilot.press("ctrl+c")
        CHECK.assertEqual((type(app.screen), app.focused.id), (dialogs.Question, "no"))
        await pilot.press("enter")
        CHECK.assertIs(app.run_child.stop_asked, None)
        await pilot.press("ctrl+q", "escape", "ctrl+c")
        run = app.run_child
        await pilot.press("ctrl+c")
        CHECK.assertTrue(run.stop_asked)
        await turn(app, pilot)
        CHECK.assertIn("Stopped: 2 stopped", app.said)
        await pilot.press("ctrl+c")

    CHECK.assertEqual(drive(steps, videos).outcome, running.EXIT_FAILED)


def test_stopping_with_a_question_open_and_a_run_that_ends_under_it(videos):
    async def steps(app, pilot):
        app.action_help()
        await pilot.pause()
        app.action_help_quit()
        await pilot.pause()
        CHECK.assertEqual(len(app.screen_stack), 1)
        await turn(app, pilot)
        app._retry()
        await pilot.press("ctrl+c")
        app.run_child.states("done", "done")
        app.run_child.code = 0
        await turn(app, pilot)
        CHECK.assertEqual((len(app.screen_stack), app.phase), (1, shell.RESULTS))

    drive(steps, videos)


def test_quitting_during_a_run(videos):
    async def steps(_app, pilot):
        await pilot.press("ctrl+q")
        await pilot.click("#yes")

    app = drive(steps, videos)
    CHECK.assertEqual(app.outcome, running.EXIT_FAILED)
    child = app.run_child
    app.shut_down()
    CHECK.assertTrue(child.closed)


def test_a_run_that_cannot_start(videos, monkeypatch):
    monkeypatch.setattr(FakeRun, "refuses", True)

    async def steps(app, _pilot):
        CHECK.assertIn("Could not start: no more processes", app.said)
        CHECK.assertEqual(app.phase, shell.QUEUE)

    drive(steps, videos)


def test_no_pause_leaves_by_itself(videos):
    async def steps(app, pilot):
        app.run_child.states("done", "done")
        app.run_child.code = 0
        await turn(app, pilot)

    CHECK.assertEqual(drive(steps, videos, close_when_done=True).outcome, running.EXIT_OK)


def test_help_removing_and_leaving_without_a_run(videos):
    async def steps(app, pilot):
        await pilot.press("f1")
        await pilot.press("escape")
        app.action_start()
        app.action_remove()
        app.add_paths(videos)
        app.query_one(DataTable).focus()
        await pilot.press("delete")
        CHECK.assertEqual(list(app.queue.entries), videos[1:])
        CHECK.assertTrue(videos[0].exists())
        app.on_button_pressed(Button.Pressed(Button(id="other")))
        await pilot.press("ctrl+q")

    CHECK.assertEqual(drive(steps).outcome, running.EXIT_NOTHING_RAN)


def test_a_narrow_window_drops_the_folder_column_and_the_accent_follows(videos, monkeypatch):
    async def steps(app, pilot):
        app.add_paths(videos)
        CHECK.assertEqual(len(app.query_one(DataTable).columns), 3)
        monkeypatch.setattr(theme.os_accent, "read", lambda: ("#FF8C00", False))
        app.on_app_focus()
        await app.workers.wait_for_complete()
        await pilot.pause()
        CHECK.assertEqual(app.theme, "system-" + theme.build("#FF8C00", False).name.split("-", 1)[1])
        CHECK.assertIs(app.current_theme.dark, False)

    drive(steps, size=(70, 20))


def test_sizes_and_times_in_words():
    CHECK.assertEqual([wording.size_text(size) for size in (12, 2048, 1536 * 1024, 5 * 1024**5)], ["12 B", "2 KB", "1.5 MB", "5120.0 TB"])
    CHECK.assertIn("working it out", wording.progress_text({}))
    CHECK.assertIn("left", wording.progress_text({"fraction": 0.5, "left_s": 60.0, "elapsed_s": 60.0}))
    CHECK.assertEqual(wording.error_in("a line"), "")


def test_the_options_of_the_command_line_go_to_every_run(videos):
    async def steps(app, _pilot):
        CHECK.assertEqual(app.run_child.options, ["--lang=ro"])

    drive(steps, videos, options=["--lang=ro"])


def test_a_file_of_the_run_stays_in_the_list_and_a_later_one_may_go(videos):
    async def steps(app, pilot):
        CHECK.assertIs(app.query_one("#remove").display, False)
        app.action_remove()
        CHECK.assertIn("belongs to the run", app.said)
        app.add_paths(videos)
        CHECK.assertIs(app.query_one("#remove").display, True)
        app.query_one(DataTable).move_cursor(row=1)
        app.action_remove()
        await pilot.pause()
        CHECK.assertEqual(list(app.queue.entries), videos[:1])

    drive(steps, videos[:1])


def test_a_failed_file_added_again_during_the_run_waits_for_the_next(videos):
    async def steps(app, pilot):
        first = app.run_child
        first.states("failed", "running")
        await turn(app, pilot)
        app.add_paths(videos[:1])
        first.states("failed", "done", fraction=0.9)
        await turn(app, pilot)
        CHECK.assertEqual(app.queue.entries[videos[0]].state, "queued")
        first.code = 1
        await turn(app, pilot)
        CHECK.assertEqual((app.run_child is first, app.run_child.files), (False, videos[:1]))

    drive(steps, videos)


def test_a_failed_file_can_be_taken_out_before_the_retry(videos):
    async def steps(app, pilot):
        app.run_child.states("failed", "failed")
        app.run_child.code = 1
        await turn(app, pilot)
        await pilot.click("#remove")
        CHECK.assertEqual(list(app.queue.entries), videos[1:])

    drive(steps, videos)


def test_a_second_run_that_cannot_start_leaves_a_working_screen(videos, monkeypatch):
    async def steps(app, pilot):
        app.add_paths(videos)
        app.run_child.states("done")
        app.run_child.code = 0
        monkeypatch.setattr(FakeRun, "refuses", True)
        await turn(app, pilot)
        await turn(app, pilot)
        CHECK.assertEqual((app.phase, app.run_child, "Could not start" in app.said), (shell.QUEUE, None, True))

    drive(steps, videos[:1])


def test_each_failed_file_has_its_own_reason(videos):
    async def steps(app, pilot):
        app.run_child.states("failed", "failed")
        app.run_child.said["files"][0]["reason"] = f"Processing failed for {videos[0]}: no sound"
        app.run_child.lines = ["!!! the last one"]
        await turn(app, pilot)
        CHECK.assertEqual([app.notes[video] for video in videos], ["no sound", "the last one"])

    drive(steps, videos)


def test_enter_in_the_settings_starts_nothing(videos, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("nllb:\n  num_beams: 3\n", encoding="utf-8")

    async def steps(app, pilot):
        app.add_paths(videos)
        await pilot.press("f2")
        app.screen.query_one("Input").focus()
        await pilot.press("enter")
        CHECK.assertEqual((app.phase, app.run_child), (shell.QUEUE, None))
        app.screen.query_one("Input").focus()
        await pilot.press(*"length_pen", "enter", "enter")
        app.screen.query_one("Input").value = "1.4"
        await pilot.press("enter")
        CHECK.assertEqual((app.phase, app.query_one("#path").value), (shell.QUEUE, ""))
        CHECK.assertIn("length_penalty: 1.4", (tmp_path / "config.yaml").read_text(encoding="utf-8"))

    drive(steps)


def test_a_path_the_system_cannot_look_at_is_not_found(videos):
    async def steps(app, _pilot):
        app.post_message(events.Paste("/" + "a" * 300))
        await _pilot.pause()
        CHECK.assertIn("Not found", app.said)

    drive(steps)
    CHECK.assertTrue(videos)


def test_a_run_without_a_temporary_folder_does_not_start(videos):
    def refuse(_entries, options):
        raise OSError(f"no space left {options}")

    async def steps(app, _pilot):
        CHECK.assertEqual((app.phase, app.run_child, "Could not start" in app.said), (shell.QUEUE, None, True))

    drive(steps, videos, run_class=refuse)
