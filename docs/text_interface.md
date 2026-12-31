# Text Interface

`start.bat` and `./start.sh` open a full-screen interface in the terminal (since
v1.5.0). It works on Windows, Linux and macOS, and over SSH. Where it cannot
run, the plain console takes over by itself.

![The empty interface with its drop field](../assets/screenshots/tui_empty.png)

## Adding Files

- **Drop** video files or folders anywhere in the window, one or many, also
  while a run is on: they are subtitled after the ones in the list.
- **Paste or type** a path, then press Enter.
- **Browse** with Ctrl+O, the way that needs no mouse and works over SSH.
- **Drop them onto `start.bat`**, or name them on the command line: the run
  starts at once.

The older Windows console hands over only the first of several files dropped
together. Drop their folder there, or use Windows Terminal.

![Three files waiting in the list](../assets/screenshots/tui_files.png)

![The file browser with one video marked](../assets/screenshots/tui_browse.png)

## A Run

The card shows the present activity, the file, the percentage, the time so far
and the time left. The list has each file's length and, once it is done, the
time it took.

![A run at 37 percent](../assets/screenshots/tui_running.png)

F3 or a click on the card shows the details: every step with its time or what it
still needs, the engine `auto` chose, this file's share, its speed against
playing time, and how busy the computer is. The times left are estimates,
corrected as steps finish.

![The card with its details](../assets/screenshots/tui_details.png)

The log has its own card. Closed, it shows the newest line; Ctrl+L or a click on
its first row opens it. In a window of the usual size the details and the log
take turns:

![The log card, open](../assets/screenshots/tui_log.png)

Stopping asks first, with the safe answer selected. A stopped file keeps its
finished steps; **Retry failed** goes on from there:

![The question before a stop](../assets/screenshots/tui_stop.png)

At the end each file has its result, a failed one with the reason:

![Two files subtitled and one failed](../assets/screenshots/tui_results.png)

## Settings

F2 opens the settings: the speech engine and the other everyday ones, each with
what it does. Enter changes one, and it is saved at once in `config.yaml`. The
next run uses it. Settings cannot be opened during a run.

![The everyday settings](../assets/screenshots/tui_settings.png)

![The engines to pick from](../assets/screenshots/tui_engine.png)

The search finds every setting that holds one value, by its name in
`config.yaml`, and shows the comment the file has on it. Lists and tables, such
as `target_languages` and `asr.routes`, are changed in the file itself. The
Hugging Face token is never shown.

![A search for the voice-detection setting](../assets/screenshots/tui_settings_search.png)

- Only the value changes. The comments and every other line stay as they are.
- A value the app would not take is refused with the reason, and nothing is
  written.
- The file is the one the app reads: `config.yaml` in the current folder, which
  the launchers set to the app folder.

## Keys

| Key | Does | | --- | --- | | F5 or Ctrl+R | Creates the subtitles | | Ctrl+O |
Browses for files | | F2 | Settings | | Tab, Shift+Tab | Next or previous field
or button | | Delete | Takes the selected file out of the list | | F3 | Shows or
hides the details of a run | | Ctrl+L | Opens or closes the log card | | Ctrl+C
| Asks to stop the run; pressed again, stops at once; quits when idle | | Ctrl+Q
| Quits, and asks first during a run | | F1 | Help |

![The help page](../assets/screenshots/tui_help.png)

## When the Plain Console Is Used

| Case | Says why | | --- | --- | | `--no-tui`, `--help` or `ASG_TUI=0` | No | |
No person at the terminal: a pipe, a script, a scheduled task | No | | Textual
is not installed | Yes | | `TERM=dumb` | Yes | | A Windows screen reader is
running | Yes | | The window is smaller than 60x18 | Yes | | The interface
breaks down, also in the middle of a run | Yes |

After a breakdown the plain console subtitles the files that were not finished.
`ASG_TUI=1` opens the interface in a small window or beside a screen reader.
`auto_subtitle.py` is always the plain console, so scripts that call it see no
change.

## What a Run Reports

The child tells the interface only through `ASG_REPORT_FILE`, a small JSON file
in a private temporary folder. The translation process adds its language and
share through `ASG_WORKER_PROGRESS_FILE`. Nothing of it is sent anywhere, and
the interface itself starts no telemetry exporter; the child does, as before
(see [observability](observability.md)).

## Colours

The interface takes the accent colour and the light or dark preference of the
system, and reads them again when the window gets the focus. The accent is moved
towards white or black only as far as 4.5:1 contrast needs.

| System | Accent from | | --- | --- | | Windows | Entry 3 of `AccentPalette` in
`HKCU`, the one Settings shows | | macOS | `AppleAccentColor` | | Linux | The
desktop portal, then GNOME, then KDE | | None found | `#0078D4` |

![The list in the light colours](../assets/screenshots/tui_files_light.png)

![A run in the light colours](../assets/screenshots/tui_running_light.png)

## How It Works

`auto_subtitle_tui.py` starts `modules/tui/launch.py`. The interface never
subtitles anything itself: it starts `auto_subtitle.py` as a child, so the
subtitles are the same as from the plain console, and it opens without loading
PyTorch. The child writes each file's state, the percentage and the time left to
the file `ASG_REPORT_FILE` names (`modules/runtime/run_report.py`), and stops
when the interface is gone (`ASG_INTERFACE_PARENT`).

| Module | Holds | | --- | --- | | `modules/media/path_drop.py` | The paths in
what a terminal types for a drop | | `modules/runtime/os_accent.py` | The accent
and the light or dark preference | | `modules/tui/gate.py` | Whether the
interface can run here | | `modules/tui/shell.py`, `running.py`, `app.py` | The
screen, a run, the input | | `modules/configuration/config_edit.py` | One
setting changed in place in `config.yaml` | | `modules/tui/settings.py` | The
settings screen | | `modules/tui/run_card.py` | The card of a run and its
details | | `modules/tui/runner.py` | The child process | |
`modules/tui/drop_field.py` | A drop typed as key presses |

## What the Design Rests On

- Percentage, time left and the present activity for a long wait:
  [progress indicators](https://www.nngroup.com/articles/progress-indicators/).
- A keyboard way beside every drop:
  [drag and drop](https://www.nngroup.com/articles/drag-drop/).
- States in words, never colour alone, and a plain mode for screen readers:
  [CLI accessibility](https://primer.style/accessibility/foundations/cli-accessibility/).
- The safe answer has the focus in the stop question, and a second Ctrl+C always
  stops: [command line guidelines](https://clig.dev/).
- Terminals disagree on what a drop is. Windows Terminal sends a
  [bracketed paste](https://github.com/microsoft/terminal/pull/9034); VS Code
  [types the path](https://github.com/microsoft/vscode/issues/347647).
