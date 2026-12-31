"""The settings: the everyday ones in plain words, every other one by searching for its name."""

from collections import namedtuple

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, OptionList, Static
from textual.widgets.option_list import Option

from modules.configuration.config_edit import Refused, rule_of, typed

Everyday = namedtuple("Everyday", "label about options")
ON_OFF = {True: "On", False: "Off"}
EVERYDAY = {
    "asr.engine": Everyday(
        "Speech engine",
        "Writes down what is said. Canary and Parakeet cover 25 European languages.",
        {
            "auto": "Picks the engine for each language (recommended)",
            "whisper": "Every language",
            "canary": "NVIDIA Canary, European languages",
            "parakeet": "NVIDIA Parakeet, European languages, fastest",
        },
    ),
    "whisper.model_size": Everyday(
        "Whisper model",
        "A larger one understands more and needs more memory.",
        {
            "tiny": "Fastest, least accurate, 1 GB",
            "base": "For clear speech, 1 to 2 GB",
            "small": "General purpose, 2 to 3 GB",
            "medium": "Accurate, 5 GB",
            "large-v3": "Most accurate, 10 GB (recommended)",
        },
    ),
    "whisper.language": Everyday(
        "Spoken language", "The code of the language spoken in the videos, such as en or ro. Empty: detected in each video.", {}
    ),
    "whisper.use_vocal_separation": Everyday(
        "Separate the voice first",
        "Takes music and noise away before the speech is written down. Slower, and better on noisy videos.",
        ON_OFF,
    ),
    "translation.engine": Everyday(
        "Translation engine",
        "TranslateGemma needs a Hugging Face login with its licence accepted, and a card with about 24 GB.",
        {"nllb": "NLLB-200, every language (recommended)", "translategemma": "TranslateGemma, slower"},
    ),
    "nllb.num_beams": Everyday(
        "Translation care",
        "How many versions NLLB compares for each line. More is better and slower.",
        {1: "1, fastest", 5: "5, good", 10: "10, best"},
    ),
}


def options_of(setting):
    """The values to pick from, each with its words; empty when the value is typed."""
    if setting.key in EVERYDAY:
        return EVERYDAY[setting.key].options
    if isinstance(setting.value, bool):
        return ON_OFF
    return {value: value for value in rule_of(setting).options}


def label_of(setting):
    """The setting's name for people, or its key."""
    return EVERYDAY[setting.key].label if setting.key in EVERYDAY else setting.key


def value_text(setting):
    """The value in a word or two."""
    if rule_of(setting).nullable and not setting.value:
        return "(automatic)"
    if isinstance(setting.value, bool):
        return ON_OFF[setting.value]
    return "(empty)" if setting.value == "" else str(setting.value)


def matching(settings, text):
    """The everyday settings, or with a search every setting whose name or label holds each word."""
    words = _spaced(text).split()
    return [setting for setting in settings if _holds(setting, words)] if words else _everyday(settings)


def _everyday(settings):
    """The everyday settings in their own order."""
    known = {setting.key: setting for setting in settings}
    return [known[key] for key in EVERYDAY if key in known]


def _spaced(text):
    """The text in lower case, a dotted name as its words."""
    return text.lower().replace("_", " ").replace(".", " ")


def _holds(setting, words):
    """Whether the setting's name or label holds every word."""
    name = _spaced(f"{setting.key} {label_of(setting)}")
    return all(word in name for word in words)


class Settings(ModalScreen[bool]):
    """The list of settings; each change is saved at once. Closes with whether anything changed."""

    BINDINGS = [Binding("escape,ctrl+c", "close", "Close"), Binding("down", "to_list", show=False)]

    def __init__(self, file):
        super().__init__()
        self.file, self.shown, self.changed = file, [], False

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog settings"):
            yield Static("Settings", classes="dialog-title")
            yield Input(placeholder=f"Search all {len(self.file.all())} settings by name", id="search")
            yield OptionList(id="settings", markup=False)
            with VerticalScroll(id="about-box", can_focus=False):
                yield Static(id="about", markup=False)
            yield Static("Enter changes a setting and saves it at once.", id="said", classes="hint", markup=False)
            with Horizontal(classes="dialog-buttons"):
                yield Button("Close", id="close", variant="primary")

    def on_mount(self):
        """The everyday settings, the first one selected."""
        self._show()
        self.query_one("#settings").focus()

    def _show(self, at=0):
        self.shown = matching(self.file.all(), self.query_one("#search", Input).value)
        width = max((len(label_of(setting)) for setting in self.shown), default=0)
        listing = self.query_one("#settings", OptionList)
        listing.clear_options()
        listing.add_options([Option(f"{label_of(setting):<{width}}   {value_text(setting)}") for setting in self.shown])
        listing.highlighted = at if self.shown else None
        if not self.shown:
            self.query_one("#about", Static).update("No setting has that name.")

    def on_input_changed(self):
        """Searches while typing."""
        self._show()

    def on_input_submitted(self, event):
        """Enter in the search goes to what it found; the screen below must not take it for its own."""
        event.stop()
        self.action_to_list()

    def action_to_list(self):
        """Into the list."""
        self.query_one("#settings").focus()

    def on_option_list_option_highlighted(self, event):
        """What the selected setting is about."""
        setting = self.shown[event.option_index]
        about = EVERYDAY[setting.key].about if setting.key in EVERYDAY else self.file.comment(setting.key)
        name = f"{setting.key} in {self.file.path.name}"
        self.query_one("#about", Static).update(f"{about}\n{name}" if setting.key in EVERYDAY else about or name)
        self.query_one("#about-box").scroll_home(animate=False)

    def on_option_list_option_selected(self, event):
        """Turns a switch over, or asks for the new value."""
        setting, row = self.shown[event.option_index], event.option_index
        if isinstance(setting.value, bool):
            self._save(setting, row, not setting.value)
            return
        options = options_of(setting)
        dialog = Pick(setting, options) if options else Type(setting)
        self.app.push_screen(dialog, lambda taken: self._save(setting, row, taken.value) if taken else None)

    def _save(self, setting, row, value):
        try:
            self.file.change(setting.key, value)
        except Refused as exc:
            self._say(str(exc), warn=True)
            return
        self.changed = True
        self._show(row)
        self._say(f"Saved: {label_of(setting)} is now {value_text(setting._replace(value=value))}. Used from the next run.")

    def _say(self, text, warn=False):
        said = self.query_one("#said", Static)
        said.update(text)
        said.set_class(warn, "warn")

    def action_close(self):
        """Back to the files."""
        self.dismiss(self.changed)

    def on_button_pressed(self):
        """Back to the files."""
        self.dismiss(self.changed)


class Pick(ModalScreen):
    """One of a few values: closes with the setting as chosen, or None when left."""

    BINDINGS = [Binding("escape,ctrl+c", "leave", "Back")]

    def __init__(self, setting, options):
        super().__init__()
        self.setting, self.options = setting, options

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Static(label_of(self.setting), classes="dialog-title", markup=False)
            yield OptionList(*(Option(self._row(value, words)) for value, words in self.options.items()), id="values", markup=False)
            yield Static("Enter takes the selected one. Escape leaves it as it is.", classes="hint")

    def _row(self, value, words):
        mark = "(o)" if value == self.setting.value else "( )"
        plain = isinstance(value, bool) or words.startswith(str(value))
        return f"{mark} {words}" if plain else f"{mark} {value}: {words}"

    def on_mount(self):
        """The present value is selected."""
        values = list(self.options)
        listing = self.query_one("#values", OptionList)
        listing.highlighted = values.index(self.setting.value) if self.setting.value in values else 0
        listing.focus()

    def on_option_list_option_selected(self, event):
        """Takes it."""
        self.dismiss(self.setting._replace(value=list(self.options)[event.option_index]))

    def action_leave(self):
        """Changes nothing."""
        self.dismiss(None)


class Type(ModalScreen):
    """A number or a text: closes with the setting as typed, or None when left."""

    BINDINGS = [Binding("escape,ctrl+c", "leave", "Back")]

    def __init__(self, setting):
        super().__init__()
        self.setting = setting

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Static(label_of(self.setting), classes="dialog-title", markup=False)
            yield Input("" if self.setting.value is None else str(self.setting.value), id="value")
            yield Static("Enter saves it. Escape leaves it as it is.", classes="hint")

    def on_input_submitted(self, event):
        """Takes it; the screen below must not take it for a path."""
        event.stop()
        self.dismiss(self.setting._replace(value=typed(self.setting, event.value)))

    def action_leave(self):
        """Changes nothing."""
        self.dismiss(None)
