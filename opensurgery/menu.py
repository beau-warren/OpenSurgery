# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Filterable terminal menu. Navigation leaves the search text in the input bar."""

from prompt_toolkit.data_structures import Point
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.mouse_events import MouseButton, MouseEventType
from prompt_toolkit.utils import get_cwidth


def menu_label(value):
    return value.strip().casefold().replace("\\", "/").replace("subsciptions", "subscriptions")


class ChoiceMenu(UIControl):
    def __init__(self, accept):
        self.accept = accept
        self.options = ()
        self.matches = []
        self.index = 0
        self.default = ""
        self.title = ""
        self.custom = False
        self.custom_value = None

    def open(self, options, query="", default="", custom=False, *, title=""):
        self.options = options
        self.title = title
        self.default = default
        self.custom = custom
        self.filter(query)

    def filter(self, text):
        query = menu_label(text).lstrip("/")
        words = query.split()
        matches = []
        for option in self.options:
            label = menu_label(option).lstrip("/")
            if all(word in label for word in words):
                # Stable sorting keeps the original order for equally good matches.
                rank = 0 if label == query else 1 if label.startswith(query) else 2
                matches.append((rank, option))
        self.matches = [opt for _, opt in sorted(matches, key=lambda match: match[0])]
        self.custom_value = None
        if self.custom and text.strip() and text.strip() not in self.matches:
            self.custom_value = text.strip()
            self.matches.append(self.custom_value)
        self.index = (
            self.matches.index(self.default) if not query and self.default in self.matches else 0
        )

    def move(self, delta):
        if self.matches:
            self.index = (self.index + delta) % len(self.matches)

    def choose(self, index):
        if 0 <= index < len(self.matches):
            self.accept(self.matches[index])

    def preferred_width(self, max_available_width):
        longest = max((get_cwidth(x) for x in self.matches), default=16)
        return min(max_available_width, max(longest + 8, get_cwidth(self.title) + 4))

    def preferred_height(self, width, max_available_height, wrap_lines, get_line_prefix):
        return min(max_available_height, 8, max(1, len(self.matches)) + bool(self.title))

    def create_content(self, width, height):
        matches, selected, custom = self.matches, self.index, self.custom_value
        title = self.title

        def line(i):
            if title:
                if i == 0:
                    return [("class:menu.title", ("  " + title).ljust(width))]
                i -= 1
            if not matches:
                return [("class:menu.empty", "  No matches")]
            label = matches[i]
            if label == custom:
                label = "Use " + label
            # Filenames, saved session names and provider model IDs may contain control characters.
            label = "".join(ch if ch.isprintable() else " " for ch in label)
            prefix = " › " if i == selected else "   "
            style = "class:menu.selected" if i == selected else "class:menu"
            return [(style, (prefix + label).ljust(width))]

        return UIContent(
            get_line=line,
            line_count=max(1, len(matches)) + bool(title),
            cursor_position=Point(0, selected + bool(title)),
            show_cursor=False,
        )

    def mouse_handler(self, event):
        if event.event_type == MouseEventType.MOUSE_UP and event.button == MouseButton.LEFT:
            self.choose(event.position.y - bool(self.title))
        elif event.event_type in (MouseEventType.SCROLL_DOWN, MouseEventType.SCROLL_UP):
            self.move(1 if event.event_type == MouseEventType.SCROLL_DOWN else -1)
        return None
