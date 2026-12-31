"""Changing one setting of ``config.yaml`` in place: its comments, its order and every other byte stay.

A setting is named ``section.key`` (``whisper.model_size``), or by its key alone at the top level. Lists and tables, such
as ``target_languages``, are left to an editor, and the Hugging Face token is never shown. ``RULES`` says what a setting
takes, then the app's own loader judges the changed file: one it would complain about is never written.
"""

import contextlib
import itertools
import json
import os
import re
import tempfile
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import yaml

from . import asr_settings, config

Setting = namedtuple("Setting", "key value")
Rule = namedtuple("Rule", "kind default low high options nullable", defaults=(None, None, (), False))
WHISPER_SIZES = ("tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en", "large-v3")
TRANSLATORS = ("nllb", "translategemma")
_SWITCH, _WHOLE, _NUMBER, _TEXT, _LANGUAGE = "switch", "whole number", "number", "text", "language"
_ANY = 1e9
_AUTO_COUNT = Rule(_WHOLE, None, 1, _ANY, nullable=True)
RULES = {
    "whisper.model_size": Rule(_TEXT, "large-v3", options=WHISPER_SIZES),
    "whisper.language": Rule(_LANGUAGE, None, nullable=True),
    "whisper.use_prompt": Rule(_SWITCH, True),
    "whisper.custom_prompt": Rule(_TEXT, ""),
    "whisper.custom_prompt_priority": Rule(_SWITCH, False),
    "whisper.force_detected_language": Rule(_SWITCH, False),
    "whisper.use_vocal_separation": Rule(_SWITCH, True),
    "whisper.separation_chunk_minutes": Rule(_WHOLE, 30, 0, _ANY),
    "asr.engine": Rule(_TEXT, "auto", options=asr_settings.ENGINES),
    "asr.max_segment_seconds": Rule(_NUMBER, 15.0, asr_settings.MIN_SEGMENT_SECONDS, asr_settings.MAX_SEGMENT_SECONDS),
    "hallucinations.silence_threshold": Rule(_NUMBER, 0.9, 0, 1),
    "hallucinations.repetition_threshold": Rule(_WHOLE, 15, 1, _ANY),
    "translation.engine": Rule(_TEXT, "nllb", options=TRANSLATORS),
    "nllb.num_beams": Rule(_WHOLE, 5, 1, 20),
    "nllb.length_penalty": Rule(_NUMBER, 1.0, -10, 10),
    "nllb.no_repeat_ngram_size": Rule(_WHOLE, 0, 0, 20),
    "nllb.repetition_penalty": Rule(_NUMBER, 1.0, 0.1, 10),
    "models.translategemma": Rule(_TEXT, "google/translategemma-12b-it"),
    "models.nllb": Rule(_TEXT, "auto"),
    "models.canary": Rule(_TEXT, asr_settings.DEFAULT_MODELS["canary"]),
    "models.parakeet": Rule(_TEXT, asr_settings.DEFAULT_MODELS["parakeet"]),
    "models.audio_separator": Rule(_TEXT, "model_bs_roformer_ep_317_sdr_12.9755.ckpt"),
    "performance.max_vram_usage_gb": Rule(_NUMBER, None, 0.5, _ANY, nullable=True),
    "performance.whisper_workers": _AUTO_COUNT,
    "performance.whisper_beam": _AUTO_COUNT,
    "performance.nllb_batch": _AUTO_COUNT,
    "performance.asr_batch": _AUTO_COUNT,
    "performance.ffmpeg_threads": _AUTO_COUNT,
    "vad.min_silence_duration_ms": Rule(_WHOLE, 500, 0, _ANY),
    "debug_logging": Rule(_SWITCH, False),
}
# An empty text where the app needs one: only the prompt may be empty.
_MAY_BE_EMPTY = ("whisper.custom_prompt",)
_NEVER_SHOWN = ("hf_token",)
_RULER = re.compile(r"^[-=]{5,}\s*$")
_LANGUAGE_CODE = re.compile(r"[a-z]{2,3}")


class Refused(ValueError):
    """A value the app would not take, or a file that cannot be changed; the text says which."""


def rule_of(setting):
    """What a setting takes; one the table does not know keeps the type it has."""
    if setting.key in RULES:
        return RULES[setting.key]
    kinds = {bool: _SWITCH, int: _NUMBER, float: _NUMBER}
    return Rule(kinds.get(type(setting.value), _TEXT), setting.value, -_ANY, _ANY)


def typed(setting, text):
    """What a person typed as the setting's value: a number where it takes one, None for nothing where it may be unset."""
    text, rule = text.strip(), rule_of(setting)
    if not text and rule.nullable:
        return None
    return _number(text) if rule.kind in (_WHOLE, _NUMBER) else text


def _number(text):
    """The number in ``text``, or the text where it is none."""
    for kind in (int, float):
        with contextlib.suppress(ValueError):
            return kind(text)
    return text


def problem(setting, value):
    """Why the setting cannot take ``value``, in words, or None."""
    rule = rule_of(setting)
    if value is None and rule.nullable:
        return None
    if rule.options:
        return None if value in rule.options else f"{setting.key} is one of {', '.join(rule.options)}"
    checks = {
        _SWITCH: _switch_problem,
        _WHOLE: _whole_problem,
        _NUMBER: _number_problem,
        _LANGUAGE: _language_problem,
        _TEXT: _text_problem,
    }
    return checks[rule.kind](setting.key, value, rule)


def _switch_problem(key, value, _rule):
    """A switch is on or off."""
    return None if isinstance(value, bool) else f"{key} is on or off"


def _whole_problem(key, value, rule):
    """A whole number within the rule's range."""
    if isinstance(value, float) or not isinstance(value, int):
        return f"{key} takes a whole number"
    return _number_problem(key, value, rule)


def _number_problem(key, value, rule):
    """A number within the rule's range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{key} takes a number"
    if rule.low <= value <= rule.high:
        return None
    return f"{key} takes {rule.low:g} or more" if rule.high >= _ANY else f"{key} takes a number from {rule.low:g} to {rule.high:g}"


def _language_problem(key, value, _rule):
    """A language code."""
    return None if _LANGUAGE_CODE.fullmatch(str(value)) else f"{key} takes a language code such as en or ro, or nothing"


def _text_problem(key, value, _rule):
    """Any text; most settings need one."""
    return None if value or key in _MAY_BE_EMPTY else f"{key} cannot be empty"


def judged(content):
    """The complaints the app's loader has about a parsed file."""
    said = []

    def note(message, level="INFO", **_options):
        if level != "INFO":
            said.append(message)

    try:
        config.try_settings(content, SimpleNamespace(config={}), note)
    except (TypeError, ValueError, AttributeError) as exc:
        said.append(str(exc))
    return said


def _parsed(text):
    """The file as Python values; None when it is no YAML."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return None


def _written(value, quoted):
    """``value`` as YAML, quoted when the text it replaces is, or when it would read as something else."""
    if isinstance(value, str) and (quoted or _parsed(value) != value):
        return json.dumps(value, ensure_ascii=False)
    return value if isinstance(value, str) else json.dumps(value)


def _flat(content):
    """Every value with its dotted name, sections opened."""
    for key, value in content.items():
        if isinstance(value, dict):
            yield from ((f"{key}.{name}", inner) for name, inner in value.items())
        else:
            yield str(key), value


def _child(node, name):
    """The key and value nodes of ``name`` in a mapping node, or None."""
    pairs = node.value if isinstance(node, yaml.MappingNode) else ()
    return next((pair for pair in pairs if pair[0].value == name), None)


def _is_listed(setting):
    """Whether the settings screen lists it: one value, and not the login."""
    return setting.key not in _NEVER_SHOWN and (setting.key in RULES or isinstance(setting.value, (bool, int, float, str)))


class ConfigFile:
    """The configuration file the app reads."""

    def __init__(self, path="config.yaml"):
        self.path = Path(path).resolve()
        self.text, self.content = self._read()

    def _read(self):
        """The file's text and settings as they are now."""
        try:
            text = self.path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise Refused(f"Could not read {self.path}: {exc}") from exc
        content = _parsed(text)
        if not isinstance(content, dict):
            raise Refused(f"{self.path} is not a valid settings file")
        return text, content

    def all(self):
        """Every setting with one value, the file's own first and in its order, then those it leaves out."""
        found = {setting.key: setting.value for setting in itertools.starmap(Setting, _flat(self.content)) if _is_listed(setting)}
        defaults = {key: rule.default for key, rule in RULES.items()}
        return [Setting(key, value) for key, value in (found | {**defaults, **found}).items()]

    def get(self, key):
        """One setting; Refused when the file no longer has it."""
        found = next((setting for setting in self.all() if setting.key == key), None)
        if found is None:
            raise Refused(f"{key} is no longer in {self.path.name}")
        return found

    def comment(self, key):
        """What the file says about a setting: the comment above it, else the one above its section."""
        pairs = self._pairs(key)
        comments = (self._comment_above(pair[0].start_mark.line) for pair in reversed(pairs))
        return next(filter(None, comments), "")

    def _comment_above(self, line):
        """The comment block that ends right above ``line``."""
        above = (row.strip() for row in reversed(self.text.splitlines()[:line]))
        block = [row.lstrip("#").removeprefix(" ") for row in itertools.takewhile(lambda row: row.startswith("#"), above)]
        return "\n".join(itertools.filterfalse(_RULER.match, reversed(block))).strip()

    def _pairs(self, key):
        """The nodes on the way to ``key``, as far as the file has them."""
        node, pairs = yaml.compose(self.text, Loader=yaml.SafeLoader), []
        for name in key.split(".", 1):
            pair = _child(node, name)
            if pair is None:
                break
            pairs.append(pair)
            node = pair[1]
        return pairs

    def change(self, key, value):
        """Writes a new value; Refused when the app would not take it or the file cannot be written.

        The file is read again first: an editor may have changed other settings since.
        """
        self.text, self.content = self._read()
        reason = problem(self.get(key), value)
        if reason:
            raise Refused(reason)
        text = self._changed(key, value)
        content = _parsed(text)
        if content != self._expected(key, value):
            raise Refused(f"Could not change {key} in {self.path.name}; edit the file instead")
        self._judge(content)
        try:
            self._write(text)
        except Refused:
            judged(self.content)
            raise
        self.text, self.content = text, content

    def _judge(self, content):
        """Refused when the loader complains about the changed file and did not about the one before."""
        before = judged(self.content)
        new = [line for line in judged(content) if line not in before]
        if new:
            judged(self.content)
            raise Refused(new[0].removeprefix("[Config] "))

    def _expected(self, key, value):
        """The file's content with nothing but this value changed."""
        section, _dot, name = key.rpartition(".")
        if not section:
            return {**self.content, name: value}
        return {**self.content, section: {**(self.content.get(section) or {}), name: value}}

    def _changed(self, key, value):
        """The text with the new value in the place of the old one, or added."""
        pairs, names = self._pairs(key), key.split(".")
        if len(pairs) < len(names):
            return self._added(names, pairs, value)
        node = pairs[-1][1]
        if not isinstance(node, yaml.ScalarNode) or node.style in ("|", ">"):
            raise Refused(f"{key} is written over several lines in {self.path.name}; edit the file instead")
        start, end = node.start_mark.index, node.end_mark.index
        gap = "" if self.text[start - 1].isspace() else " "
        return f"{self.text[:start]}{gap}{_written(value, bool(node.style))}{self.text[end:]}"

    def _added(self, names, pairs, value):
        """The text with a setting it did not have: in its section, or at the end."""
        ending = "\r\n" if "\r\n" in self.text else "\n"
        line = f"{names[-1]}: {_written(value, False)}{ending}"
        if pairs:
            return self._inserted(pairs[0], line)
        gap = "" if self.text.endswith("\n") else ending
        return f"{self.text}{gap}" + (f"{names[0]}:{ending}  {line}" if len(names) > 1 else line)

    def _inserted(self, pair, line):
        """The text with ``line`` right under its section's own line."""
        header, body = pair
        at = self.text.find("\n", header.end_mark.index) + 1
        if not at or getattr(body, "flow_style", False):
            raise Refused(f"Could not add a setting to {header.value} in {self.path.name}; edit the file instead")
        indent = body.value[0][0].start_mark.column if isinstance(body, yaml.MappingNode) else 2
        return f"{self.text[:at]}{' ' * indent}{line}{self.text[at:]}"

    def _write(self, text):
        """Replaces the file in one step, so a crash leaves the old one or the new one."""
        name = ""
        try:
            handle, name = tempfile.mkstemp(prefix=self.path.name, suffix=".tmp", dir=self.path.parent)
            with os.fdopen(handle, "wb") as target:
                target.write(text.encode("utf-8"))
            os.chmod(name, self.path.stat().st_mode)
            os.replace(name, self.path)
        except OSError as exc:
            with contextlib.suppress(OSError):
                os.unlink(name)
            raise Refused(f"Could not save {self.path}: {exc.strerror or exc}") from exc
