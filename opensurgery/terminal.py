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
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, Window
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

from .cloud import budget_usd
from .menu import ChoiceMenu, menu_label

IDLE_WARNING = 30 * 60
IDLE_SHUTDOWN = 60 * 60
LOGO = r"""
  ___  ____  _____ _   _ ____  _   _ ____   ____ _____ ______   __
 / _ \|  _ \| ____| \ | / ___|| | | |  _ \ / ___| ____|  _ \ \ / /
| | | | |_) |  _| |  \| \___ \| | | | |_) | |  _|  _| | |_) \ V /
| |_| |  __/| |___| |\  |___) | |_| |  _ <| |_| | |___|  _ < | |
 \___/|_|   |_____|_| \_|____/ \___/|_| \_\\____|_____|_| \_\|_|
""".strip("\n")
BLURB = "A mechanistic interpretability harness for manually fine-tuning open source model weights."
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
    "/surgeon mode",
    "/chat with surgeon",
    "/resume surgery session",
    "/run surgery",
    "/pause & save checkpoint",
    "/publish checkpoint",
    "/evaluate patient",
    "/chat with patient",
    "/grade evaluation",
    "/report",
    "/recover GPU",
    "/desktop shortcut",
    "/investigate",
    "/history",
    "/delete session",
    "/budget",
    "/open research paper",
    "/updates",
    "/update engine",
    "/help",
    "/quit",
]


def patient_line(patient, surgeon, percent, *, downloading=False):
    if percent is None:
        return [("", f" Patient  {patient}    Surgeon  {surgeon}")]

    columns = get_app().output.get_size().columns
    filled = percent * 8 // 100
    direction = "DOWNLOADING" if downloading else "UPLOADING"
    bar = f"{direction} {percent}% [{'|' * filled:<8}]"
    patient_text = f" Patient  {patient}"
    surgeon_text = f"Surgeon  {surgeon}"
    # Reserve room for 100% so the surgeon label stays put as the upload advances.
    bar_width = len(direction) + len(" 100% [||||||||]")
    used = get_cwidth(patient_text) + 2 + bar_width
    before_bar = "  " if used <= columns else "\n "
    before_surgeon = "    " if used + 4 + get_cwidth(surgeon_text) <= columns else "\n "
    return [
        ("", patient_text + before_bar),
        ("ansibrightgreen", bar.ljust(bar_width)),
        ("", before_surgeon + surgeon_text),
    ]


def shadowed_logo():
    lines = LOGO.splitlines()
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


class InputCancelled(ValueError):
    pass


class Transcript(FormattedTextControl):
    def __init__(self, terminal):
        super().__init__(terminal.visible)
        self.terminal = terminal

    def mouse_handler(self, event):
        if event.event_type == MouseEventType.SCROLL_UP:
            self.terminal.move_history(3)
        elif event.event_type == MouseEventType.SCROLL_DOWN:
            self.terminal.move_history(-3)
        else:
            return NotImplemented
        return None


class Terminal:
    def __init__(self):
        self.lines = []
        self.wrapped = []
        self.wrap_width = self.wrapped_count = 0
        self.scroll = 0
        self.copy_mode = False
        self.live_budget = None
        self.budget_editor = None
        self.budget_confirm = None
        self.budget_visible = False
        self.budget_error = ""
        self.answers = queue.Queue()
        self.commands = queue.Queue()
        self.guard = threading.Lock()
        self.mask = False
        self.question = ""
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
        editing_budget = Condition(lambda: self.budget_editor is not None)
        reading = Condition(lambda: bool(self.scroll))

        @keys.add("enter")
        def submit(event):
            if self.scroll:
                self.latest()
                return
            if self.budget_editor is not None:
                self.submit_budget()
                return
            # Only a fresh Enter after the banner is visible can approve a rental.
            if self.confirming and not self.buffer.text:
                if self.confirm_visible:
                    self.answers.put(True)
                return
            if self.menu.options and self.menu.matches:
                self.menu.choose(self.menu.index)
            elif (
                not self.menu.options
                or not self.waiting
                or menu_label(self.buffer.text) in {"/pause & save checkpoint", "/quit"}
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

        @keys.add("tab", filter=Condition(lambda: not self.waiting) & ~menu_open & ~editing_budget)
        def open_commands(event):
            self.buffer.text = "/"
            self.buffer.cursor_position = 1

        @keys.add(
            "escape",
            filter=menu_open | editing_budget | reading | Condition(lambda: self.waiting),
            eager=True,
        )
        def cancel_menu(event):
            if self.scroll:
                self.latest()
                return
            if self.budget_editor is not None:
                self.close_budget()
                return
            self.clear_input()
            if self.waiting:
                self.answers.put(None)

        @keys.add("c-c")
        def interrupt(event):
            if self.budget_editor is not None:
                self.close_budget()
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
            if self.budget_editor is None:
                self.copy_mode = not self.copy_mode

        @keys.add("f3")
        def edit_budget(event):
            if self.live_budget and not self.mask:
                self.open_budget()
            elif not self.busy and not self.waiting:
                self.accept_input("/budget")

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

        output = Window(Transcript(self), wrap_lines=False)
        self.output = output
        editor = Window(
            BufferControl(
                self.buffer,
                input_processors=[
                    BeforeInput(" › "),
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
                Window(
                    FormattedTextControl(shadowed_logo()),
                    dont_extend_height=True,
                    wrap_lines=False,
                    style="class:header",
                ),
                Window(
                    FormattedTextControl(lambda: self.status()),
                    dont_extend_height=True,
                    wrap_lines=False,
                    style="class:header",
                ),
                Window(height=1, char="━", style="class:edge"),
                transcript,
                Window(
                    FormattedTextControl(self.input_hint),
                    height=1,
                    style=lambda: "class:confirm" if self.confirming else "class:hint",
                ),
                editor,
            ]
        )
        self.app = Application(
            layout=Layout(layout, focused_element=editor),
            key_bindings=keys,
            full_screen=True,
            mouse_support=Condition(lambda: not self.copy_mode),
            refresh_interval=0.7,
            style=Style.from_dict(
                {
                    "": "bg:#292d30 #ebe9df",
                    "header": "bg:#000000 #f6f2e6 bold",
                    "title-shadow": "#52606c nobold",
                    "edge": "bg:#181a1c #697074",
                    "hint": "bg:#ffffff #a31d24 bold",
                    "pause": "#ff7575 bold",
                    "confirm": "bg:#c41e2d #ffffff bold",
                    "input": "bg:#161819 #fff9ec",
                    "menu": "bg:#383d40 #ebe9df",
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

    def filter_menu(self, buffer):
        if self.budget_editor is not None:
            self.budget_confirm = None
            self.budget_visible = False
            self.budget_error = ""
            self.menu.open(())
        elif self.waiting:
            choices, default, custom = self.prompt_choices
            if choices and self.live_budget and buffer.text.startswith(("/", "\\")):
                choices = (*choices, "/budget")
            self.menu.open(choices, buffer.text if choices else "", default, custom)
        elif buffer.text.lstrip().startswith(("/", "\\")):
            options = ("/pause & save checkpoint", "/quit") if self.busy else MENU
            if self.busy and self.live_budget:
                options += ("/budget",)
            self.menu.open(options, buffer.text)
        else:
            self.menu.open(())

    def refresh_prompt(self):
        # Prompt requests run on the workbench thread. Only the UI loop updates the popup.
        if self.app.loop:
            self.app.loop.call_soon_threadsafe(self.filter_menu, self.buffer)
        self.app.invalidate()

    def clear_input(self):
        self.buffer.reset()
        self.menu.open(())

    def accept_input(self, value):
        self.clear_input()
        if self.live_budget and not self.mask and menu_label(value) == "/budget":
            self.open_budget()
            return
        self.submit(value)

    def set_live_budget(self, control):
        self.live_budget = control
        if control is None and self.app.loop:
            self.app.loop.call_soon_threadsafe(self.close_budget)

    def open_budget(self):
        if self.budget_editor is None and self.live_budget and not self.paused.is_set():
            self.latest()
            self.copy_mode = False
            self.budget_visible = False
            self.budget_editor = (self.live_budget, self.buffer.document, self.menu.index)
            self.clear_input()

    def close_budget(self):
        if self.budget_editor is None:
            return
        _, document, selected = self.budget_editor
        self.budget_editor = self.budget_confirm = None
        self.budget_error = ""
        self.buffer.reset(document=document)
        self.filter_menu(self.buffer)
        if selected < len(self.menu.matches):
            self.menu.index = selected
        self.app.invalidate()

    def submit_budget(self):
        control = self.budget_editor[0]
        if control is not self.live_budget or self.paused.is_set():
            self.close_budget()
            return
        try:
            amount = budget_usd(self.buffer.text)
            if self.budget_confirm is None:
                self.budget_confirm = amount
                return
            if not self.budget_visible:
                return
            control.change(amount)
        except (OSError, RuntimeError, ValueError) as error:
            self.budget_confirm = None
            self.budget_visible = False
            self.budget_error = str(error)
            return
        self.close_budget()
        self.say(f"Session GPU budget saved · ${amount:.2f} total per rental. Clock unchanged.")

    def input_hint(self):
        if self.copy_mode:
            return " Copy mode · Drag to select · Ctrl+Shift+C to copy · F2 restores mouse controls"
        if self.scroll:
            return f" {self.scroll} lines below · PgUp/PgDn or wheel · End latest · F2 copy"
        if self.budget_editor is not None:
            if self.budget_confirm is not None:
                self.budget_visible = True
                return f" Apply ${self.budget_confirm:.2f} total per rental to this session? Enter confirms · Esc cancels"
            return (
                self.budget_error
                or " New total GPU budget in USD including spend · Enter to review · Esc cancels"
            )
        shortcut = " · F3 budget" if self.live_budget else ""
        if self.menu.options:
            return (
                (self.question or "Commands")
                + shortcut
                + " · Type to filter  ↑↓ Enter Esc · PgUp history"
            )
        if self.question:
            # The UI loop draws the hint before it handles another keypress.
            self.confirm_visible = self.confirming
            return self.question + shortcut + " · Esc cancels"
        return "/ or \\ commands · Tab menu" + shortcut + " · PgUp/PgDn history · F2 copy"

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
        with self.guard:
            lines = self.lines[self.wrapped_count :]
        before = len(self.wrapped)
        for style, line in lines:
            self.wrapped.extend((style, part) for part in textwrap.wrap(line, width) or [""])
        if before and self.scroll:
            self.scroll += len(self.wrapped) - before
        self.wrapped_count += len(lines)

    def visible(self):
        self.wrap_output()
        height = self.transcript_height()
        self.scroll = min(self.scroll, max(0, len(self.wrapped) - height))
        end = len(self.wrapped) - self.scroll
        rows = self.wrapped[max(0, end - height) : end]
        return [(style, ("\n " if i else " ") + line) for i, (style, line) in enumerate(rows)]

    def say(self, message, *, style=""):
        with self.guard:
            self.lines.extend(
                (style, "".join(ch if ch.isprintable() else " " for ch in line))
                for line in str(message).splitlines()
            )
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
        self, label, default="", secret=False, timeout=None, *, choices=(), custom=False, confirm=False
    ):
        while not self.answers.empty():
            self.answers.get_nowait()
        self.question = label + (f" [{default}]" if default and not choices else "")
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
