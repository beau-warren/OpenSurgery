# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

import asyncio
import queue
import subprocess
import textwrap
import threading
import time
from itertools import zip_longest

from prompt_toolkit.application import Application, get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import fragment_list_width
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.bindings.mouse import load_mouse_bindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Dimension, HSplit, Layout, Window
from prompt_toolkit.layout.containers import ConditionalContainer, Float, FloatContainer
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.margins import ScrollbarMargin
from prompt_toolkit.layout.processors import (
    BeforeInput,
    ConditionalProcessor,
    PasswordProcessor,
)
from prompt_toolkit.mouse_events import MouseEventType
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

from . import layers, team
from ._version import __version__
from .cloud import budget_usd
from .menu import ChoiceMenu, menu_label

IDLE_WARNING = 30 * 60
IDLE_SHUTDOWN = 60 * 60
ACTIVITY = "class:activity"
SURGEON = "class:surgeon"
PATIENT = "class:patient"
COMPARISON = "class:comparison"
LOGO = """
 ▄████▄ █████▄ ██████ ██▄  ██ ▄█████ ██  ██ █████▄ ▄██████ ██████ █████▄ ██  ██
 ██  ██ ██  ██ ██     ███▄ ██ ██     ██  ██ ██  ██ ██      ██     ██  ██ ██  ██
 ██  ██ █████▀ █████  ██▀█▄██ ▀████▄ ██  ██ █████▀ ██ ▄███ █████  █████▀ ▀████▀
 ██  ██ ██     ██     ██ ▀███     ██ ██  ██ ██ ▀█▄ ██   ██ ██     ██ ▀█▄   ██
 ▀████▀ ██     ██████ ██  ▀██ █████▀ ▀████▀ ██  ██ ▀█████▀ ██████ ██  ██   ██
""".strip("\n")
COMPACT_LOGO = """
 ▄██▄ ███▄ ████ █▄  █ ▄███ █  █ ███▄ ▄████ ████ ███▄ █   █
 █  █ █  █ █    ██▄ █ █    █  █ █  █ █     █    █  █ █▄ ▄█
 █  █ ███▀ ███  █▀█▄█ ▀██▄ █  █ ███▀ █ ▄██ ███  ███▀  ▀█▀
 █  █ █    █    █ ▀██    █ █  █ █ █▄ █   █ █    █ █▄   █
 ▀██▀ █    ████ █  ▀█ ███▀ ▀██▀ █  █ ▀███▀ ████ █  █   █
""".strip("\n")
BLURB = f"OpenSurgery {__version__} · A mechanistic interpretability workbench for open-weight models."
GPU_DOTS = {
    "Booting": ("ansibrightyellow", "● "),
    "Running": ("ansibrightgreen", "● "),
    "Terminating": ("ansibrightred", "● "),
}
MENU = [
    "/start new surgery",
    "/surgeon",
    "/settings",
    "/surgeon model",
    "/chat with surgeon",
    "/resume surgery session",
    "/publish checkpoint",
    "/evaluate patient",
    "/chat with patient",
    "/compare patients",
    "/report",
    "/recover GPU",
    "/desktop shortcut",
    "/history",
    "/delete session",
    "/open research paper",
    "/updates",
    "/update engine",
    "/help",
    "/quit",
]


def status_rows(patient, surgeon, gpu, mode, percent, *, downloading=False, agents=None):
    """Keep the session fields in one left-aligned stack at every width."""
    def field(label, value, marker=None):
        row = [(layers.PINK, f" {label:<7}  ")]
        if marker:
            row.append(marker)
        row.append((layers.WHITE, value))
        return row

    patient_row = field("Patient", patient)
    if percent is not None:
        columns = get_app().output.get_size().columns
        direction = "DOWNLOADING" if downloading else "UPLOADING"
        filled = percent * 8 // 100
        bar = f"{direction} {percent}% [{'|' * filled:<8}]"
        # Reserve the full width so the bar doesn't jump rows at 100%.
        bar = bar.ljust(len(direction) + len(" 100% [||||||||]"))
        gap = "  " if fragment_list_width(patient_row) + 2 + len(bar) <= columns else "\n "
        patient_row.extend([("", gap), ("ansibrightgreen", bar)])

    rows = field("Surgeon", surgeon)
    rows.extend([("", "\n"), *field("Mode", mode)])
    rows.extend([("", "\n"), *patient_row])
    rows.extend([("", "\n"), *field("GPU", gpu, GPU_DOTS.get(gpu))])
    if agents is not None:
        rows.extend([("", "\n"), *field("Agents", agents)])
    return rows


def shadowed_logo(logo=LOGO):
    lines = logo.splitlines()
    fragments = []
    for row, face in enumerate([*lines, ""]):
        shadow = " " + lines[row - 1] if row else ""
        for letter, shade in zip_longest(face, shadow, fillvalue=" "):
            if letter == " ":
                fragments.append(("class:title-shadow", shade))
            else:
                fragments.append(("", letter))
        if row < len(lines):
            fragments.append(("", "\n"))
    return fragments


LOGOS = [(max(map(get_cwidth, logo.splitlines())) + 1, shadowed_logo(logo))
         for logo in (LOGO, COMPACT_LOGO)]


def header_logo():
    columns = get_app().output.get_size().columns
    for width, logo in LOGOS:
        if width <= columns:
            break
    else:
        logo = [("", " OPENSURGERY"[:columns])]
    return [("", "\n"), *logo, ("", "\n")]


class InputCancelled(ValueError):
    pass


def transcript_text(rows, say=None):
    """Keep plain text available for callers outside the terminal."""
    if say is not None:
        for style, text in rows:
            say(text, style=style)
    return "\n".join(text for _, text in rows)


def wrap_transcript(line, width):
    """Break on words, then fit wide characters into the available terminal cells."""
    for part in textwrap.wrap(line, width) or [""]:
        if get_cwidth(part) <= width:
            yield part
            continue
        start = used = 0
        for i, char in enumerate(part):
            cells = get_cwidth(char)
            if used + cells > width:
                yield part[start:i]
                start, used = i, 0
            used += cells
        yield part[start:]


def comparison_rows(pair, width):
    """Reflow both answers from the original text whenever the terminal resizes."""
    def column(text, size):
        for line in (text or "…").splitlines():
            clean = "".join(char if char.isprintable() else " " for char in line)
            yield from wrap_transcript(clean, size)

    labels = ("ORIGINAL", "EDITED")
    if width < 43:
        for label, text in zip(labels, pair, strict=True):
            yield COMPARISON, label
            for row in column(text, width):
                yield PATIENT, row
        return
    left = (width - 3) // 2
    right = width - left - 3

    def join(a, b):
        return a + " " * (left - get_cwidth(a)) + " │ " + b

    yield COMPARISON, join(*labels).ljust(width)
    for a, b in zip_longest(column(pair[0], left), column(pair[1], right), fillvalue=""):
        yield PATIENT, join(a, b)


class Transcript(FormattedTextControl):
    def __init__(self, terminal):
        super().__init__(lambda: terminal.visible(fill=True))
        self.terminal = terminal

    def mouse_handler(self, event):
        if event.event_type == MouseEventType.SCROLL_UP:
            self.terminal.move_history(3)
        elif event.event_type == MouseEventType.SCROLL_DOWN:
            self.terminal.move_history(-3)
        else:
            return NotImplemented
        return None


class LayerPanel(FormattedTextControl):
    """A read-only overlay, independent of the transcript and pending input."""

    def __init__(self, terminal):
        self.terminal = terminal
        self.offset = 0
        super().__init__(self.content)

    def content(self):
        ui = self.terminal
        size = ui.app.output.get_size()
        width = size.columns
        body = ui.layers.details(width)
        candidates = ui.layers.candidate_details(width)
        heading = (" ID   State  Scan  Test Trials Saved Last   Tested components"
                   if width >= 40 else " ID   State    Tested")
        if candidates:
            body = [*candidates, ("class:layer-band", heading.ljust(width)), *body]
        height = max(1, size.rows - 5)
        if self.offset is None:
            # Show the shortlist first, otherwise open at the active layer.
            first = next((i for i, (style, _) in enumerate(body)
                          if style in (layers.GREEN, layers.YELLOW)), 0)
            self.offset = 0 if candidates else max(0, first - height // 3)
        self.offset = min(self.offset, max(0, len(body) - height))
        title = f" Layer activity  ·  {len(ui.layers.numbers)} layers"
        top = [(layers.WHITE, title[:width])]
        if key := layers.legend(width - len(title) - 3):
            top.extend([("", "   "), *key])
        lines = [
            (layers.DIM, " P pass   L layer   N neuron   H head   C column"),
            (layers.DIM, " Test includes group and notebook trials. Last shows the latest matched round."),
            ("class:layer-band", (" Weight experiments" if candidates else heading).ljust(width)),
            *body[self.offset:self.offset+height],
        ]
        lines += [("", "")] * max(0, size.rows - 2 - len(lines))
        lines.append(("class:layer-band", " F5 / Esc close    ↑↓ scroll    PgUp / PgDn    Home / End".ljust(width)))
        return top + [(style, "\n" + text[:width]) for style, text in lines]

    def move(self, count):
        self.offset = max(0, (self.offset or 0) + count)
        self.terminal.app.invalidate()

    def mouse_handler(self, event):
        if event.event_type == MouseEventType.SCROLL_UP:
            self.move(-3)
        elif event.event_type == MouseEventType.SCROLL_DOWN:
            self.move(3)
        return None


class Terminal:
    def __init__(self):
        self.lines = []
        self.wrapped = []
        self.live_pair = None
        self.live_rows = 0
        self.wrap_width = self.wrapped_count = 0
        self.scroll = 0
        self.layer_view = False
        self.layers = layers.LayerMap(lambda: self.app.invalidate())
        self.layer_panel = LayerPanel(self)
        self.copy_mode = False
        self.live_budget = None
        self.live_reviewers = None
        self.live_passes = None
        self.limit_editor = None
        self.limit_confirm = None
        self.limit_visible = False
        self.limit_error = ""
        self.answers = queue.Queue()
        self.commands = queue.Queue()
        self.guard = threading.Lock()
        self.mask = False
        self.question = ""
        self.input_prefix = "›"
        self.confirming = False
        self.confirm_visible = False
        self.busy = False
        self.waiting = False
        self.prompt_choices = ((), "", False)
        self.paused = threading.Event()
        self.rental_active = False
        self.rental_ending = False
        self.last_activity = 0
        self.idle_warned = False
        self.closing = threading.Event()
        self.status = lambda: "No session selected"
        self.menu = ChoiceMenu(self.accept_input)
        self.buffer = Buffer(on_text_changed=self.filter_menu, multiline=False)
        keys = KeyBindings()
        menu_open = Condition(lambda: bool(self.menu.options) and not self.scroll)
        editing_limit = Condition(lambda: self.limit_editor is not None)
        reading = Condition(lambda: bool(self.scroll))
        viewing = Condition(lambda: self.layer_view)

        @keys.add("enter")
        def submit(event):
            if self.scroll:
                self.latest()
                return
            if self.editing == "/settings":
                self.menu.choose(self.menu.index)
                return
            if self.limit_editor is not None:
                self.submit_limit()
                return
            # Only a fresh Enter after the banner is visible can approve a rental.
            if self.confirming and not self.buffer.text:
                if self.confirm_visible:
                    self.answers.put(True)
                return
            cmd = menu_label(self.buffer.text)
            if self.live_command(cmd):
                self.accept_input(self.buffer.text)
            elif self.menu.options and self.menu.matches:
                self.menu.choose(self.menu.index)
            elif (
                not self.menu.options
                or not self.waiting
                or cmd in {"/pause & save checkpoint", "/quit"}
            ):
                self.accept_input(self.buffer.text)

        @keys.add("down", filter=menu_open)
        @keys.add("tab", filter=menu_open)
        def next_choice(event):
            self.menu.move(1)

        @keys.add("up", filter=menu_open)
        @keys.add("s-tab", filter=menu_open)
        def previous_choice(event):
            self.menu.move(-1)

        @keys.add("tab", filter=Condition(lambda: not self.waiting) & ~menu_open & ~editing_limit)
        def open_commands(event):
            self.buffer.text = "/"
            self.buffer.cursor_position = 1

        @keys.add(
            "escape",
            filter=menu_open | editing_limit | reading | Condition(lambda: self.waiting),
            eager=True,
        )
        def cancel_menu(event):
            if self.scroll:
                self.latest()
                return
            if self.limit_editor is not None:
                self.close_limit()
                return
            self.clear_input()
            if self.waiting:
                self.answers.put(None)

        @keys.add("c-c", eager=True)
        def interrupt(event):
            self.layer_view = False
            if self.limit_editor is not None:
                self.close_limit()
            self.clear_input()
            if self.busy:
                self.request_pause()
                if self.waiting:
                    self.answers.put(None)
            else:
                self.commands.put("/quit")

        @keys.add("c-d")
        def quit_app(event):
            self.submit("/quit")

        @keys.add("f2")
        def toggle_copy(event):
            if self.limit_editor is None:
                self.copy_mode = not self.copy_mode

        @keys.add("f3")
        def edit_budget(event):
            if self.live_budget and not self.mask:
                self.open_limit("/budget")
            elif not self.busy and not self.waiting:
                self.accept_input("/budget")

        @keys.add("f4")
        def edit_agent_limit(event):
            if self.live_reviewers and not self.mask:
                self.open_limit("/agent limit")

        @keys.add("f6", filter=~viewing)
        def edit_pass_limit(event):
            if self.live_passes and not self.mask:
                self.open_limit("/research passes")
            elif not self.busy and not self.waiting:
                self.accept_input("/research passes")

        @keys.add("pageup")
        def up(event):
            self.move_history(max(1, self.transcript_height() - 1))

        @keys.add("pagedown")
        def down(event):
            self.move_history(-max(1, self.transcript_height() - 1))

        @keys.add("c-up")
        def older(event):
            self.move_history(1)

        @keys.add("c-down")
        def newer(event):
            self.move_history(-1)

        @keys.add("c-home")
        def first(event):
            self.move_history(len(self.wrapped))

        @keys.add("end", filter=reading)
        @keys.add("c-end")
        def latest(event):
            self.latest()

        @keys.add("f5", eager=True)
        def toggle_layers(event):
            if self.layer_view:
                self.layer_view = False
            elif self.layers.numbers and not (self.mask or self.confirming or self.limit_editor):
                self.layer_panel.offset = None
                self.layer_view = True

        @keys.add("escape", filter=viewing, eager=True)
        def close_layers(event):
            self.layer_view = False

        @keys.add(Keys.Any, filter=viewing, eager=True)
        @keys.add("up", filter=viewing, eager=True)
        @keys.add("down", filter=viewing, eager=True)
        @keys.add("home", filter=viewing, eager=True)
        @keys.add("end", filter=viewing, eager=True)
        @keys.add("pageup", filter=viewing, eager=True)
        @keys.add("pagedown", filter=viewing, eager=True)
        @keys.add("enter", filter=viewing, eager=True)
        @keys.add("tab", filter=viewing, eager=True)
        def browse_layers(event):
            page = max(1, self.app.output.get_size().rows - 6)
            step = {Keys.Up: -1, Keys.Down: 1, Keys.Home: -10**9, Keys.End: 10**9,
                    Keys.PageUp: -page, Keys.PageDown: page}
            self.layer_panel.move(step.get(event.key_sequence[-1].key, 0))

        # The overlay swallows edits to the underlying input. Keep mouse dispatch
        # at the same priority so wheel events still reach the visible panel.
        for binding in load_mouse_bindings().bindings:
            keys.add(*binding.keys, filter=viewing, eager=True)(binding.handler)

        output = Window(
            Transcript(self), wrap_lines=False,
            height=lambda: Dimension(min=3 if self.menu.title else 1),
        )
        self.output = output
        editor = Window(
            BufferControl(
                self.buffer,
                input_processors=[
                    BeforeInput(lambda: " Lead + " if self.editing == "/agent limit" else f" {self.input_prefix} "),
                    ConditionalProcessor(PasswordProcessor(), Condition(lambda: self.mask)),
                ],
            ),
            height=1,
            style="class:input",
        )
        popup = ConditionalContainer(
            Window(self.menu, right_margins=[ScrollbarMargin()], style="class:menu", wrap_lines=False),
            filter=menu_open,
        )
        transcript = FloatContainer(output, [Float(content=popup, left=0, bottom=0)])

        layout = HSplit(
            [
                ConditionalContainer(Window(
                    FormattedTextControl(header_logo),
                    dont_extend_height=True,
                    wrap_lines=False,
                    style="class:header",
                ), filter=Condition(self.show_logo)),
                Window(
                    FormattedTextControl(lambda: self.status()),
                    dont_extend_height=True,
                    wrap_lines=False,
                    style="class:header",
                ),
                ConditionalContainer(Window(
                    FormattedTextControl(self.layer_strip), dont_extend_height=True,
                    wrap_lines=False, style="class:header",
                ), filter=Condition(self.show_layers)),
                Window(height=1, char="━", style="class:edge"),
                transcript,
                Window(
                    FormattedTextControl(self.input_hint),
                    height=1,
                    style=lambda: "class:confirm" if self.confirming and not self.editing else "class:hint",
                ),
                editor,
            ]
        )
        overlay = ConditionalContainer(Window(self.layer_panel, style="class:header", wrap_lines=False), filter=viewing)
        layout = FloatContainer(layout, [Float(content=overlay, top=0, bottom=0, left=0, right=0)])
        self.app = Application(
            layout=Layout(layout, focused_element=editor),
            key_bindings=keys,
            full_screen=True,
            mouse_support=Condition(lambda: not self.copy_mode),
            refresh_interval=0.7,
            style=Style.from_dict(
                {
                    "": "bg:#292d30 #ebe9df",
                    "activity": "bg:#d2d7da #000000",
                    "surgeon": "bg:#292d30 #ffffff",
                    "patient": "bg:#292d30 #ff6262",
                    "comparison": "bg:#16343a #dbfff6 bold",
                    "header": "bg:#000000 #f6f2e6 bold",
                    "layer-band": "bg:#28343d #f6f2e6 bold",
                    "title-shadow": "#af0000 nobold",
                    "edge": "bg:#181a1c #697074",
                    "hint": "bg:#ffffff #a31d24 bold",
                    "pause": "#ff7575 bold",
                    "confirm": "bg:#c41e2d #ffffff bold",
                    "input": "bg:#161819 #fff9ec",
                    "menu": "bg:#383d40 #ebe9df",
                    "menu.title": "bg:#a31d24 #ffffff bold",
                    "menu.selected": "bg:#d5d2c8 #151617 bold",
                    "menu.empty": "bg:#383d40 #c1beb5",
                }
            ),
        )
        # Allow VT100 arrow and mouse sequences to arrive before treating a lone Esc as cancel.
        self.app.ttimeoutlen = 0.1
        self.app.key_processor.before_key_press += self.note_activity

    def note_activity(self, _=None):
        if self.waiting and self.rental_active:
            self.last_activity = time.monotonic()
            self.idle_warned = False

    def rental_answer(self):
        self.note_activity()
        while not self.paused.is_set():
            idle = time.monotonic() - self.last_activity
            if idle >= IDLE_SHUTDOWN:
                self.rental_ending = True
                self.paused.set()
                self.say("One hour idle. Saving progress and shutting down the GPU.", style="class:pause")
                break
            if idle >= IDLE_WARNING and not self.idle_warned:
                self.idle_warned = True
                self.say(
                    "30 minutes idle. The GPU is still billing. Automatic save and shutdown in 30 minutes."
                )
            try:
                return self.answers.get(timeout=min(1, IDLE_SHUTDOWN - idle))
            except queue.Empty:
                continue
        if self.app.loop:
            self.app.loop.call_soon_threadsafe(self.clear_input)
        return None

    @property
    def editing(self):
        return self.limit_editor[0] if self.limit_editor else None

    def live_settings(self):
        if self.mask:
            return ()
        options = ("/GPU budget",) if self.live_budget else ()
        if self.live_reviewers:
            options += ("/agent limit",)
        if self.live_passes:
            options += ("/research passes",)
        return options

    def live_command(self, cmd):
        if self.mask:
            return None
        if cmd == "/gpu budget":
            cmd = "/budget"
        return cmd if self.limit_control(cmd) else None

    def filter_menu(self, buffer):
        if self.editing == "/settings":
            self.menu.open(self.live_settings(), buffer.text)
        elif self.limit_editor is not None:
            self.limit_confirm = None
            self.limit_visible = False
            self.limit_error = ""
            self.menu.open(())
        elif self.waiting:
            choices, default, custom = self.prompt_choices
            title = self.question if self.question == "Terminate instance?" else ""
            if choices and buffer.text.startswith(("/", "\\")):
                if self.live_settings():
                    choices = (*choices, "/settings")
                title = ""
            self.menu.open(choices, buffer.text if choices else "", default, custom, title=title)
        elif buffer.text.lstrip().startswith(("/", "\\")):
            options = MENU
            if self.busy:
                options = ("/quit",)
                if self.live_settings():
                    options = ("/pause & save checkpoint", "/settings", "/quit")
            elif menu_label(buffer.text) == "/surgeon mode":
                # Suppress the misleading /surgeon model match for this typed shortcut.
                options = ()
            self.menu.open(options, buffer.text)
        else:
            self.menu.open(())

    def clear_input(self):
        self.buffer.reset()
        self.menu.open(())

    def accept_input(self, value):
        self.clear_input()
        if cmd := self.live_command(menu_label(value)):
            self.open_limit(cmd)
            return
        if self.limit_editor is not None:
            return
        self.submit(value)

    def set_live_budget(self, control):
        self.live_budget = control
        self.refresh_prompt()

    def set_live_reviewers(self, control):
        self.live_reviewers = control
        self.refresh_prompt()

    def set_live_passes(self, control):
        self.live_passes = control
        self.refresh_prompt()

    def refresh_prompt(self):
        # A worker prompt can arrive mid-edit. Keep the numeric confirmation
        # intact until the operator finishes or the session releases its control.
        def refresh():
            if self.limit_editor and self.limit_editor[1] is not self.limit_control(self.editing):
                self.close_limit()
            elif self.limit_editor is None or self.editing == "/settings":
                self.filter_menu(self.buffer)
            self.app.invalidate()
        if self.app.loop:
            self.app.loop.call_soon_threadsafe(refresh)

    def limit_control(self, command):
        if command == "/budget":
            return self.live_budget
        if command == "/research passes":
            return self.live_passes
        if command == "/settings":
            return self.live_passes or self.live_reviewers or self.live_budget
        if command == "/agent limit":
            return self.live_reviewers
        return None

    def open_limit(self, command):
        control = self.limit_control(command)
        if self.editing not in (None, "/settings") or not control or self.paused.is_set():
            return
        self.latest()
        self.copy_mode = False
        # Require a fresh draw of any underlying GPU launch prompt after editing.
        self.confirm_visible = False
        self.limit_visible = False
        previous = self.limit_editor[2:] if self.limit_editor else (self.buffer.document, self.menu.index)
        self.limit_editor = (command, control, *previous)
        self.clear_input()
        self.filter_menu(self.buffer)
        self.app.invalidate()

    def close_limit(self):
        if self.limit_editor is None:
            return
        _, _, document, selected = self.limit_editor
        self.limit_editor = self.limit_confirm = None
        self.limit_visible = False
        self.limit_error = ""
        self.buffer.reset(document=document)
        self.filter_menu(self.buffer)
        if selected < len(self.menu.matches):
            self.menu.index = selected
        self.app.invalidate()

    def submit_limit(self):
        command, control = self.limit_editor[:2]
        if control is not self.limit_control(command) or self.paused.is_set():
            self.close_limit()
            return
        reviewers = command == "/agent limit"
        passes = command == "/research passes"
        try:
            if passes:
                text = self.buffer.text.strip()
                if not text.isdecimal() or int(text) < 1:
                    raise ValueError("Enter a positive whole number of passes.")
                amount = int(text)
            else:
                amount = team.reviewer_limit(self.buffer.text) if reviewers else budget_usd(self.buffer.text)
            if self.limit_confirm is None:
                self.limit_confirm = amount
                return
            if not self.limit_visible:
                return
            if reviewers or passes:
                control(amount)
            else:
                control.change(amount)
        except (OSError, RuntimeError, ValueError) as error:
            self.limit_confirm = None
            self.limit_visible = False
            self.limit_error = str(error)
            return
        self.close_limit()
        if passes:
            self.say(f"Exploratory pass cap saved · {amount} total. Completed passes count. GPU budget unchanged.")
            if self.waiting and "Keep researching" in self.prompt_choices[0]:
                self.say("Choose Keep researching to continue with the new cap.")
        elif reviewers:
            self.say(f"Lead + {amount} max saved for this session. Applies to the next request.")
        else:
            self.say(f"Session GPU budget saved · ${amount:.2f} total per rental. Clock unchanged.")

    def show_layers(self):
        size = self.app.output.get_size()
        if not self.layers.numbers or size.columns < 20:
            return False
        # Keep the shutdown question and both options together on short terminals.
        minimum = 18 if self.menu.title else 14
        if not self.layers.legend_beside(size.columns):
            minimum += 4
        return size.rows >= minimum

    def show_logo(self):
        size = self.app.output.get_size()
        if not self.show_layers():
            return size.rows >= 22 if self.menu.title else not self.layers.numbers
        # Leave space for the padded title, the transcript and any open choices.
        minimum = 28 if self.menu.options else 24
        if not self.layers.legend_beside(size.columns):
            minimum += 4
        return size.rows >= minimum

    def layer_strip(self):
        size = self.app.output.get_size()
        passes = self.live_passes() if self.live_passes else None
        return self.layers.strip(size.columns, size.rows, passes)

    def input_hint(self):
        if self.copy_mode:
            return " Copy mode · Drag to select · Ctrl+Shift+C to copy · F2 restores mouse controls"
        if self.scroll:
            return f" {self.scroll} lines below · PgUp/PgDn or wheel · End latest · F2 copy"
        if self.limit_editor is not None:
            if self.editing == "/settings":
                return " Session settings · Type to filter  ↑↓ Enter Esc"
            if self.editing == "/research passes":
                used, cap = self.limit_editor[1]()
                if self.limit_confirm is not None:
                    self.limit_visible = True
                    note = " · Review after current work" if used is not None and self.limit_confirm <= used else ""
                    return f" Set cap to {self.limit_confirm} total?{note} · Enter confirms · Esc cancels"
                current = f"{used}/{cap} used" if used is not None else f"cap {cap}"
                return self.limit_error or f" Passes · {current} · New total · Enter to review · Esc cancels"
            if self.limit_confirm is not None:
                self.limit_visible = True
                if self.editing == "/agent limit":
                    return f" Apply Lead + {self.limit_confirm} from the next request? Enter confirms · Esc cancels"
                return f" Apply ${self.limit_confirm:.2f} total per rental to this session? Enter confirms · Esc cancels"
            if self.editing == "/agent limit":
                return self.limit_error or f" Max subagents 0–{team.MAX_REVIEWERS} · Lead chooses tasks · Enter to review · Esc cancels"
            return (
                self.limit_error
                or " New total GPU budget in USD including spend · Enter to review · Esc cancels"
            )
        shortcut = " · F3 budget" if self.live_budget and not self.mask else ""
        if self.live_reviewers and not self.mask:
            shortcut += " · F4 agent cap"
        if self.layers.numbers and not self.mask and not self.confirming:
            shortcut += " · F5 layers"
        if self.live_passes and not self.mask:
            shortcut += " · F6 passes"
        if self.menu.options:
            if self.menu.title:
                return " Yes shuts down the GPU · No keeps it running and billing · ↑↓ Enter"
            return (
                (self.question or "Commands")
                + shortcut
                + " · Type to filter  ↑↓ Enter Esc · PgUp history"
            )
        if self.question:
            # The UI loop draws the hint before it handles another keypress.
            self.confirm_visible = self.confirming
            return self.question + shortcut + " · Esc cancels"
        if self.live_passes:
            return "/ commands" + shortcut + " · PgUp history"
        return "/ or \\ commands · Tab" + shortcut + " · PgUp/PgDn history · F2 copy"

    def transcript_height(self):
        height = self.output.render_info.window_height if self.output.render_info else 12
        if self.menu.options:
            height -= self.menu.preferred_height(None, height, False, None)
        return max(1, height)

    def latest(self):
        self.scroll = 0
        self.app.invalidate()

    def move_history(self, delta):
        self.wrap_output()
        self.scroll = max(0, self.scroll + delta)
        self.scroll = min(self.scroll, max(0, len(self.wrapped) - self.transcript_height()))
        self.app.invalidate()

    def wrap_output(self):
        width = max(10, self.app.output.get_size().columns - 2)
        if width != self.wrap_width:
            self.wrap_width = width
            self.wrapped_count = 0
            self.wrapped.clear()
            self.live_rows = 0
        with self.guard:
            lines = self.lines[self.wrapped_count :]
            live = self.live_pair
        before = len(self.wrapped)
        if self.live_rows:
            del self.wrapped[-self.live_rows:]
            self.live_rows = 0
        for style, line in lines:
            if style == COMPARISON:
                self.wrapped.extend(comparison_rows(line, width))
            else:
                self.wrapped.extend((style, part) for part in wrap_transcript(line, width))
        if live is not None:
            start = len(self.wrapped)
            self.wrapped.extend(comparison_rows(live, width))
            self.live_rows = len(self.wrapped) - start
        if before and self.scroll:
            self.scroll = max(0, self.scroll + len(self.wrapped) - before)
        self.wrapped_count += len(lines)

    def visible(self, *, fill=False):
        self.wrap_output()
        height = self.transcript_height()
        self.scroll = min(self.scroll, max(0, len(self.wrapped) - height))
        end = len(self.wrapped) - self.scroll
        rows = self.wrapped[max(0, end - height) : end]
        fragments = []
        for i, (style, line) in enumerate(rows):
            # Extend the light background across the row only when painting the screen.
            if fill and style == ACTIVITY:
                line += " " * max(0, self.wrap_width + 1 - get_cwidth(line))
            fragments.append((style, ("\n " if i else " ") + line))
        return fragments

    def say(self, message, *, style=ACTIVITY):
        with self.guard:
            self.lines.extend(
                (style, "".join(ch if ch.isprintable() else " " for ch in line))
                for line in str(message).splitlines()
            )
        self.app.invalidate()

    def show_pair(self, original, edited, *, finished=False):
        with self.guard:
            if finished:
                self.live_pair = None
                if original or edited:
                    self.lines.append((COMPARISON, (original, edited)))
            else:
                self.live_pair = (original, edited)
        self.app.invalidate()

    def request_pause(self):
        self.paused.set()
        self.say(
            "Pause requested. The worker will finish the current operation and save its progress.",
            style="class:pause",
        )

    def submit(self, val):
        cmd = val.strip().lower().replace("\\", "/")
        if cmd == "/quit":
            self.shutdown()
        elif cmd in {"/pause", "/pause & save checkpoint"}:
            if not self.busy:
                self.say("No session is running. Use /resume surgery session to continue.")
                return
            self.request_pause()
            if self.waiting:
                self.answers.put(None)
        elif self.waiting:
            self.answers.put(val)
        elif self.busy:
            self.say("Operation in progress. Use /pause & save checkpoint.")
        elif val.strip():
            self.commands.put(val)

    def ask(
        self, label, default="", secret=False, timeout=None, *, choices=(), custom=False,
        confirm=False, prefix="›"
    ):
        while not self.answers.empty():
            self.answers.get_nowait()
        self.question = label + (f" [{default}]" if default and not choices else "")
        self.layer_view = False
        self.input_prefix = prefix
        self.confirming = confirm
        self.mask = secret
        self.prompt_choices = (choices, default, custom)
        self.waiting = True
        self.refresh_prompt()
        try:
            if self.closing.is_set():
                raise ValueError("Workbench closing")
            try:
                answer = (
                    self.rental_answer() if self.rental_active else self.answers.get(timeout=timeout)
                )
            except queue.Empty:
                raise ValueError("Input timed out") from None
            if answer is None:
                raise InputCancelled("Input cancelled")
            if confirm:
                return answer is True
            return answer.strip() or default
        finally:
            self.waiting = self.mask = False
            self.idle_warned = False
            self.confirming = self.confirm_visible = False
            self.prompt_choices = ((), "", False)
            self.question = ""
            self.input_prefix = "›"
            self.refresh_prompt()

    def shutdown(self):
        self.closing.set()
        self.rental_ending = True
        self.paused.set()
        self.answers.put(None)
        self.commands.put("/quit")

    def interactive(self, args, env, cwd):
        from prompt_toolkit.application import run_in_terminal

        async def launch():
            return await run_in_terminal(
                lambda: subprocess.run(args, env=env, cwd=cwd, check=True), in_executor=True
            )

        asyncio.run_coroutine_threadsafe(launch(), self.app.loop).result()

    def stop(self):
        loop = self.app.loop
        if loop:
            loop.call_soon_threadsafe(self.app.exit)
