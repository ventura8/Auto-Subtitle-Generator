"""A run ends with the interface that started it (modules/runtime/parent_watch.py)."""

import subprocess
import sys
import threading
import unittest
from types import SimpleNamespace

import psutil
import pytest

from modules.pipeline import translation
from modules.runtime import logging_utils, parent_watch

CHECK = unittest.TestCase()


def test_this_process_is_alive_and_an_ended_one_is_not():
    CHECK.assertTrue(parent_watch.alive(parent_watch.token()))
    with subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE) as child:
        token = f"{child.pid}:{parent_watch._start_identity(psutil.Process(child.pid))}"
        CHECK.assertTrue(parent_watch.alive(token))
        child.stdin.close()
        child.wait(timeout=30)
        CHECK.assertFalse(parent_watch.alive(token))


def test_a_reused_process_id_is_not_the_parent_and_nonsense_is_no_reason_to_stop():
    pid = parent_watch.token().split(":")[0]
    CHECK.assertFalse(parent_watch.alive(f"{pid}:other"))
    CHECK.assertTrue(parent_watch.alive("nonsense"))


def test_the_start_identity_off_linux(monkeypatch):
    monkeypatch.setattr(parent_watch.sys, "platform", "darwin")
    CHECK.assertEqual(parent_watch._start_identity(SimpleNamespace(create_time=lambda: 12.5)), "12.5")


def test_the_ticks_are_read_past_a_name_with_brackets(tmp_path):
    (tmp_path / "7").mkdir()
    (tmp_path / "7" / "stat").write_text("7 (a) b) " + " ".join(str(number) for number in range(3, 30)), encoding="ascii")
    CHECK.assertEqual(parent_watch._linux_start_ticks(7, tmp_path), "22")


def test_the_run_is_stopped_once_the_parent_is_gone(monkeypatch):
    stopped = threading.Event()
    answers = iter([True, False])
    monkeypatch.setattr(parent_watch, "alive", lambda _parent: next(answers))
    parent_watch.start_watchdog(stopped.set, {parent_watch.INTERFACE_ENV: "1:x"}, interval=0.01)
    CHECK.assertTrue(stopped.wait(10))


def test_a_run_nobody_watches_has_no_watchdog():
    CHECK.assertIs(parent_watch.start_watchdog(pytest.fail, {}), None)
    event = parent_watch.start_watchdog(pytest.fail, {parent_watch.INTERFACE_ENV: parent_watch.token()}, interval=30)
    event.set()


def test_a_lost_parent_ends_the_subprocesses_and_the_run(monkeypatch):
    done = []
    monkeypatch.setattr(logging_utils, "_cleanup_active_subprocesses", lambda: done.append("children"))
    monkeypatch.setattr(logging_utils.os, "_exit", done.append)
    logging_utils.stop_for_lost_parent()
    CHECK.assertEqual(done, ["children", parent_watch.EXIT_PARENT_GONE])


def test_an_output_that_is_gone_keeps_no_worker_alive(monkeypatch):
    ended = []

    def gone(*_args, **_options):
        raise BrokenPipeError

    with subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE) as child:
        monkeypatch.setattr(logging_utils, "active_subprocesses", [child])
        monkeypatch.setattr("builtins.print", gone)
        monkeypatch.setattr(logging_utils.os, "_exit", ended.append)
        logging_utils.stop_for_lost_parent()
        monkeypatch.undo()
        CHECK.assertEqual((child.poll() is None, ended), (False, [parent_watch.EXIT_PARENT_GONE]))


def test_the_translation_worker_watches_the_run_that_started_it(monkeypatch, tmp_path):
    seen = {}

    def refuse(_command, env, **_options):
        seen.update(env)
        raise OSError("not started")

    monkeypatch.setenv(parent_watch.INTERFACE_ENV, "1:interface")
    monkeypatch.setattr(translation.subprocess, "Popen", refuse)
    with pytest.raises(OSError, match="not started"):
        translation._run_worker_process({"manifest_path": str(tmp_path / "m.json"), "folder": str(tmp_path), "base_name": "a"})
    CHECK.assertEqual(seen[parent_watch.INTERFACE_ENV], parent_watch.token())
