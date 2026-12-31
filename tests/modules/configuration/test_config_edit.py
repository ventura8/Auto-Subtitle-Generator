"""Changing a setting in place (modules/configuration/config_edit.py)."""

import difflib
from pathlib import Path

import pytest

from modules.configuration import config, config_edit
from modules.configuration.config_edit import RULES, ConfigFile, Refused, Setting

SHIPPED = Path(__file__).resolve().parents[3] / "config.yaml"


@pytest.fixture(name="shipped")
def _shipped(tmp_path):
    target = tmp_path / "config.yaml"
    target.write_bytes(SHIPPED.read_bytes())
    yield target
    config_edit.judged({})


@pytest.fixture(name="write")
def _write(tmp_path):
    def write(text):
        target = tmp_path / "small.yaml"
        target.write_bytes(text.encode("utf-8"))
        return ConfigFile(target)

    return write


def _changed_lines(before, after):
    return [line[1:].strip() for line in difflib.ndiff(before.splitlines(), after.splitlines()) if line.startswith("+ ")]


@pytest.mark.parametrize(
    ("key", "value", "line"),
    [
        ("whisper.model_size", "tiny", 'model_size: "tiny"'),
        ("whisper.language", "no", 'language: "no"'),
        ("whisper.language", "ro", "language: ro"),
        ("whisper.use_vocal_separation", False, "use_vocal_separation: false"),
        ("whisper.custom_prompt", 'Mă "x": #1', 'custom_prompt: "Mă \\"x\\": #1"'),
        ("performance.nllb_batch", 4, "nllb_batch: 4"),
        ("nllb.length_penalty", 0.5, "length_penalty: 0.5"),
        ("debug_logging", True, "debug_logging: true"),
    ],
)
def test_one_line_changes_and_the_value_reads_back(shipped, key, value, line):
    file = ConfigFile(shipped)
    before = file.text
    file.change(key, value)
    assert _changed_lines(before, shipped.read_text(encoding="utf-8")) == [line]
    assert ConfigFile(shipped).get(key).value == value


def test_a_value_set_back_leaves_the_file_as_it_was(shipped):
    file = ConfigFile(shipped)
    file.change("asr.engine", "canary")
    file.change("asr.engine", "auto")
    assert shipped.read_bytes() == SHIPPED.read_bytes()


def test_the_shipped_file_has_every_setting_and_no_complaint(shipped):
    file = ConfigFile(shipped)
    assert {setting.key for setting in file.all()} == set(RULES)
    assert not config_edit.judged(file.content)
    assert not [setting for setting in file.all() if config_edit.problem(setting, setting.value)]


@pytest.mark.parametrize(
    ("key", "value", "words"),
    [
        ("asr.engine", "loud", "one of whisper, canary"),
        ("whisper.language", "english", "a language code"),
        ("whisper.use_prompt", "yes", "on or off"),
        ("nllb.num_beams", 2.5, "a whole number"),
        ("nllb.num_beams", 0, "from 1 to 20"),
        ("nllb.length_penalty", "loud", "takes a number"),
        ("vad.min_silence_duration_ms", -1, "0 or more"),
        ("models.nllb", "", "cannot be empty"),
    ],
)
def test_a_wrong_value_is_refused_in_words(shipped, key, value, words):
    with pytest.raises(Refused, match=words):
        ConfigFile(shipped).change(key, value)
    assert shipped.read_bytes() == SHIPPED.read_bytes()


def test_the_loader_has_the_last_word(shipped, monkeypatch):
    file = ConfigFile(shipped)
    monkeypatch.setattr(config_edit, "judged", lambda content: ["[Config] no"] if content is not file.content else [])
    with pytest.raises(Refused, match="^no$"):
        file.change("nllb.num_beams", 3)


def test_the_loader_judges_with_its_errors_and_never_asks_for_a_login(monkeypatch):
    monkeypatch.setattr(config, "_configure_hf_runtime", lambda _data: pytest.fail("asked"))
    assert "positive" in config_edit.judged({"translation": {"engine": "translategemma"}, "performance": {"asr_batch": -1}})[0]
    assert "asr.engine" in config_edit.judged({"asr": {"engine": "x"}})[0]
    assert not config_edit.judged({})


def test_a_missing_setting_is_added_to_its_section_or_at_the_end(write):
    file = write("whisper:\r\n  # said\r\n  language:\r\nnllb:\r\nvad: {a: 1}")
    file.change("whisper.language", "ro")
    file.change("whisper.model_size", "tiny")
    file.change("nllb.num_beams", 3)
    file.change("asr.engine", "whisper")
    file.change("debug_logging", True)
    assert file.path.read_bytes().decode().split("\r\n") == [
        "whisper:",
        "  model_size: tiny",
        "  # said",
        "  language: ro",
        "nllb:",
        "  num_beams: 3",
        "vad: {a: 1}",
        "asr:",
        "  engine: whisper",
        "debug_logging: true",
        "",
    ]
    with pytest.raises(Refused, match="edit the file instead"):
        file.change("vad.min_silence_duration_ms", 3)


@pytest.mark.parametrize("text", ["whisper:\n  custom_prompt: |\n    a\n    b\n", "x: &p a\nwhisper:\n  custom_prompt: *p\n"])
def test_a_value_written_in_a_special_way_is_left_to_an_editor(write, text):
    file = write(text)
    with pytest.raises(Refused, match="edit the file instead"):
        file.change("whisper.custom_prompt", "new")
    assert file.path.read_text(encoding="utf-8") == text


def test_the_login_is_never_listed_and_an_unknown_setting_keeps_its_type(write):
    file = write("hf_token: secret\nmine: 3\nmore: {a: x}\n")
    known = {setting.key: setting for setting in file.all()}
    assert ("hf_token" in known, known["mine"].value, known["more.a"].value) == (False, 3, "x")
    assert config_edit.problem(known["mine"], "x") == "mine takes a number"
    assert config_edit.typed(known["mine"], " 4 ") == 4


def test_comments(shipped, write):
    file = ConfigFile(shipped)
    assert file.comment("whisper.model_size").startswith("Model Size: Determines accuracy")
    assert "---" not in file.comment("debug_logging")
    small = write("# About it\nnllb:\n  num_beams: 3\n")
    assert small.comment("nllb.num_beams") == "About it"
    assert small.comment("nllb.length_penalty") == "About it"


@pytest.mark.parametrize(
    ("key", "text", "value"),
    [
        ("whisper.language", " ", None),
        ("whisper.language", "no", "no"),
        ("nllb.num_beams", "4", 4),
        ("nllb.num_beams", "x", "x"),
        ("nllb.length_penalty", "1.5", 1.5),
    ],
)
def test_what_is_typed(key, text, value):
    assert config_edit.typed(Setting(key, RULES[key].default), text) == value


@pytest.mark.parametrize("content", [b"- a\n", b"a: [\n", b"\xff\xfe"])
def test_a_file_that_is_no_settings_file(tmp_path, content):
    (tmp_path / "c.yaml").write_bytes(content)
    with pytest.raises(Refused):
        ConfigFile(tmp_path / "c.yaml")
    with pytest.raises(Refused, match="Could not read"):
        ConfigFile(tmp_path / "gone.yaml")


@pytest.mark.parametrize("step", ["mkstemp", "replace"])
def test_a_file_that_cannot_be_written(shipped, monkeypatch, step):
    file = ConfigFile(shipped)

    def fail(*_args, **_options):
        raise OSError(13, "denied")

    monkeypatch.setattr(config_edit.tempfile if step == "mkstemp" else config_edit.os, step, fail)
    with pytest.raises(Refused, match="Could not save .*denied"):
        file.change("nllb.num_beams", 3)
    assert [entry.name for entry in shipped.parent.iterdir()] == ["config.yaml"]
