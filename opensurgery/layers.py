# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Read-only layer activity for the terminal. Keep checkpoint I/O off the render loop."""

import re
import threading
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import groupby
from textwrap import wrap

from .storage import read

WHITE = "#ffffff"
PINK = "#ff87af bold"
GREEN = "#68ef96 bold"
YELLOW = "#ffcd54 bold"
CYAN = "#61dbff bold"
DIM = "#a1adb9 nobold"
VIOLET = "#c6abff bold"
TOP_CANDIDATES = "Top Candidates"
LEGEND = ((WHITE, "Idle"), (GREEN, "Active"), (YELLOW, "Trial"), (CYAN, "Saved"))


def legend(width):
    """Fit the complete key, keeping the colors even without room for swatches."""
    for marker, gap in (("● ", "  "), ("● ", " "), ("", "  "), ("", " ")):
        key = [
            (style, (gap if i else "") + marker + label)
            for i, (style, label) in enumerate(LEGEND)
        ]
        if sum(len(text) for _, text in key) <= width:
            return key
    return []


def layer(name):
    match = re.search(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.", name)
    return int(match[1]) if match else None


def units(items):
    """Collapse only consecutive indices of the same kind."""
    result = []
    for prefix, group in groupby(sorted(items), key=lambda item: item[0]):
        indices = [i for _, i in group]
        for _, run in groupby(enumerate(indices), key=lambda pair: pair[1] - pair[0]):
            seq = [i for _, i in run]
            if len(seq) >= 3:
                result.append(f"{prefix}{seq[0]}–{seq[-1]}")
            else:
                result.extend(f"{prefix}{i}" for i in seq)
    return ", ".join(result)


@dataclass
class History:
    screened: set = field(default_factory=set)
    tested: set = field(default_factory=set)
    trials: int = 0
    rounds: set = field(default_factory=set)
    saved: int = 0
    written: set = field(default_factory=set)


@dataclass
class Activity:
    targets: set = field(default_factory=set)
    trial: bool = False
    owners: dict = field(default_factory=lambda: defaultdict(set))


@dataclass(frozen=True)
class Candidate:
    label: str
    details: str


class LayerMap:
    def __init__(self, redraw):
        self.redraw = redraw
        self.lock = threading.RLock()
        self.reset()

    def reset(self, catalog=None, rounds=(), steps=()):
        with self.lock:
            self.history = {}
            self.shapes = {}
            self.widths = {}
            self.active = {}
            self.clear_candidates()
            self.round = 0
            self.saved_count = 0
            for name, entry in (catalog or {}).items():
                number = layer(name)
                if number is not None:
                    self.history.setdefault(number, History())
                    self.shapes[name] = entry.get("shape", ())
            self.numbers = sorted(self.history)
            for self.round, record in enumerate(rounds, 1):
                plan = record.get("proposal", {})
                for job in record.get("regions", []):
                    self.screen(job.get("screen", []))
                for row in record.get("results", []):
                    baseline = row.get("baseline", {})
                    if "reused_from" not in baseline:
                        self.screen(
                            baseline.get("shortlist", baseline.get("candidates", []))
                        )
                    if (row.get("patch") or {}).get("restored") and plan.get("patch"):
                        self.record(plan["patch"])
                    for test in row.get("tests", []):
                        if "reused_from" not in test:
                            self.record(test.get("experiment"))
            self.saved(steps)

    def clear_candidates(self):
        self.trials = {}
        self.excluded = set()
        self.picks = []
        self.review = None

    def candidate(self, targets, number=None, evidence=""):
        groups = defaultdict(set)
        for spec in targets:
            block, indices = self.locate(spec)
            if block is not None:
                groups[block].update(indices)
        if not groups:
            return None
        prefix = f"P{number} " if number else ""
        first = min(groups)
        indices = groups[first]
        label = prefix + f"L{first}"
        if len(indices) == 1:
            label += " " + units(indices)
        elif indices:
            kinds = {kind for kind, _ in indices}
            label += f" {len(indices)}" + (next(iter(kinds)) if len(kinds) == 1 else " units")
        if len(groups) > 1:
            label += f" +{len(groups)-1}L"
        details = " · ".join(f"L{n} {units(groups[n])}".rstrip() for n in sorted(groups))
        return Candidate(label, prefix + details + (" · " + evidence if evidence else ""))

    def trial(self, entry, targets):
        """Cache coordinates and evidence only. Never read pass files during redraw."""
        if entry.get("control"):
            return
        info = entry["summary"]
        evidence = f"{info.get('changed_replies', 0)}/{info['n']} replies changed"
        if "wins" in info:
            evidence += f" · exact matches +{info['wins']} / −{info['regressions']}"
        evidence += f" · {info['changed_weights']:,} weights changed"
        with self.lock:
            number = entry["pass_number"]
            item = self.candidate(targets, number, evidence)
            if item:
                self.trials[number] = (info["draft_id"], item)

    def rank(self, numbers):
        with self.lock:
            self.picks = numbers
            self.redraw()

    def review_plan(self, plan, title="Proposed", evidence=""):
        with self.lock:
            item = self.candidate(plan.get("edits", []), plan.get("source_pass"), evidence)
            self.review = (title, [item]) if item else None
            self.redraw()

    def exclude(self, edits):
        from .study import draft_id

        with self.lock:
            self.excluded.add(draft_id([{k: v for k, v in edit.items() if k != "expected_projection"}
                                        for edit in edits]))

    def decision(self, plan, check=None):
        title, evidence = "Proposed", ""
        if check:
            evidence = check.get("summary", "")
            if check.get("passed") and plan.get("edits"):
                title = "Validation passed"
            else:
                self.exclude(check["candidate"]["edits"])
                title = "Below threshold"
        self.review_plan(plan, title, evidence)

    def candidates(self):
        if self.review:
            return self.review
        picks = [self.trials[n][1] for n in self.picks
                 if n in self.trials and self.trials[n][0] not in self.excluded]
        return TOP_CANDIDATES, picks

    def candidate_line(self, width):
        title, items = self.candidates()
        if not items:
            gap = "   " if width >= 22 else " "
            return [(PINK, f" {title}{gap}"), (WHITE, "None")]
        for count in range(len(items), 0, -1):
            labels = "   ".join(item.label for item in items[:count])
            more = f"  +{len(items)-count}" if count < len(items) else ""
            text = f" {title}   {labels}{more}"
            if len(text) <= width:
                hint = "   F5" if len(text) + 5 <= width else ""
                return [(PINK, f" {title}   "), (WHITE, labels), (DIM, more + hint)]
        return [(PINK, " " + title[:width-6]), (DIM, " · F5")]

    def locate(self, spec):
        """Return only known coordinates. A weight offset is not a neuron index."""
        name = spec.get("projection") or spec.get("tensor") or ""
        number = layer(name) if name else spec.get("layer")
        if number not in self.history:
            return None, set()
        if "index" in spec:
            kind = spec.get("kind")
            if kind is None:
                kind = "head" if ".attn." in name or ".self_attn." in name else "neuron"
            return number, {("H" if kind == "head" else "N", spec["index"])}
        if "head" in spec:
            return number, {("H", spec["head"])}
        shape = self.shapes.get(name, ())
        if len(shape) != 2:
            return number, set()
        columns = spec.get("columns")
        rows = None
        if not columns and "start" in spec and "count" in spec:
            start, count = spec["start"], spec["count"]
            if (
                type(start) is int
                and type(count) is int
                and start >= 0
                and 0 < count <= 4096
            ):
                rows = range(start // shape[1], (start + count - 1) // shape[1] + 1)
                columns = {(start + i) % shape[1] for i in range(min(count, shape[1]))}
        if name.endswith(".mlp.down_proj.weight"):
            return number, {("N", i) for i in columns or ()}
        if rows and name.endswith(
            (".mlp.up_proj.weight", ".mlp.gate_proj.weight", ".mlp.c_proj.weight")
        ):
            return number, {("N", i) for i in rows}
        if name.endswith((".self_attn.o_proj.weight", ".attn.c_proj.weight")):
            inputs = columns if name.endswith(".o_proj.weight") else rows
            width = self.widths.get(name.removesuffix(".weight"))
            if width and inputs:
                return number, {("H", i // width) for i in inputs}
        return number, {("C", i) for i in columns or ()}

    def screen(self, candidates):
        with self.lock:
            for c in candidates:
                number, targets = self.locate(c)
                if number is None:
                    continue
                if c.get("kind") == "head" and c.get("width"):
                    self.widths[c["projection"]] = c["width"]
                if "screen_delta" in c:
                    self.history[number].screened.update(targets)
                    self.history[number].rounds.add(self.round)

    def record(self, experiment, *, notebook=False):
        with self.lock:
            for part in parts(experiment):
                number, targets = self.locate(part)
                if number is None:
                    continue
                row = self.history[number]
                row.tested.update(targets)
                if not notebook:
                    row.rounds.add(self.round)
                if part.get("op"):
                    row.trials += 1

    def saved(self, steps):
        with self.lock:
            if len(steps) != self.saved_count:
                self.clear_candidates()
            for step in steps[self.saved_count :]:
                if not step.get("audit", {}).get("file_sha256"):
                    continue
                number, targets = self.locate(step["edit"])
                if number is not None:
                    self.history[number].saved += 1
                    self.history[number].written.update(targets)
            self.saved_count = len(steps)

    def begin(self, token, groups, testing):
        with self.lock:
            marks = self.active.get(token, defaultdict(Activity))
            for owner, spec in groups:
                for part in parts(spec):
                    number, targets = self.locate(part)
                    if number is not None:
                        mark = marks[number]
                        mark.targets.update(targets)
                        mark.trial |= testing and bool(part.get("op"))
                        mark.owners[owner].update(targets)
            if marks:
                self.active[token] = marks
                self.redraw()

    def end(self, token):
        with self.lock:
            if self.active.pop(token, None):
                self.redraw()

    def current(self):
        merged = defaultdict(Activity)
        for group in self.active.values():
            for n, mark in group.items():
                for owner, targets in mark.owners.items():
                    merged[n].owners[owner].update(targets)
                merged[n].targets.update(mark.targets)
                merged[n].trial |= mark.trial
        return merged

    def style(self, number, active):
        if number in active:
            return YELLOW if active[number].trial else GREEN
        return CYAN if self.history[number].saved else WHITE

    def legend_beside(self, width):
        # Allow ten columns for the chart labels and twelve for the color key.
        return width >= 36 and len(self.numbers) <= width - 22

    def strip(self, width, height, passes=None):
        with self.lock:
            if not self.numbers or width < 20 or height < 14:
                return []
            beside = self.legend_beside(width)
            room = width - 12 if beside else width
            rows = self._diagram(room, height)
            if height >= 18:
                rows.append(self.candidate_line(room))
            if passes is not None:
                used, cap = passes
                count = f"{used}/{cap}" if used is not None else str(cap)
                label = "Passes" if used is not None else "Pass cap"
                prefix = f" {label}  "
                space = room - len(prefix)
                hint = "   F6 change cap" if len(count) + 16 <= space else "  F6"
                rows.append([(PINK, prefix), (WHITE, count[:space]),
                             (DIM, hint if len(count) + len(hint) <= space else "")])
            start = 0 if beside else len(rows)
            while len(rows) < start + len(LEGEND):
                rows.append([])
            for i, (style, label) in enumerate(LEGEND, start):
                row = rows[i]
                space = width - 10 - sum(len(text) for _, text in row) if beside else 1
                row.extend([("", " " * space), (style, "● " + label)])
            output = []
            for i, row in enumerate(rows):
                if i:
                    output.append(("", "\n"))
                output.extend(row)
            return output

    def _diagram(self, width, height):
        rows = []
        active = self.current()
        # Preserve the lead's target order within each priority group.
        labels = sorted(active, key=lambda n: not active[n].trial)
        start = 9
        room = width - start - 1
        center = self.numbers.index(labels[0]) if labels else 0
        left = max(0, min(center - room // 2, len(self.numbers) - room))
        visible = self.numbers[left : left + room]
        spacing = len(str(visible[-1])) + 1
        numbered = len(visible) * spacing - 1 <= room
        step = spacing if numbered else 2 if len(visible) * 2 - 1 <= room else 1
        positions = {n: start + i * step for i, n in enumerate(visible)}
        output = []
        if height >= 22:
            ticks = [" "] * width
            end = -1
            for n, x in positions.items():
                if not numbered and n not in (visible[0], visible[-1]) and n % 5:
                    continue
                last = min(positions[visible[-1]], width - len(str(visible[-1])))
                x = last if n == visible[-1] else x
                if x <= end or (n != visible[-1] and x + len(str(n)) >= last):
                    continue
                ticks[x : x + len(str(n))] = str(n)
                end = x + len(str(n))
            ruler = "".join(ticks).rstrip()[:width]
            if len(ruler) + 13 <= width:
                ruler += "   F5 details"
            rows.append([(DIM, ruler)])
        rows.append(output)
        output.append((PINK, " Layers "))
        output.append((DIM, "‹" if left else " "))
        for n in visible:
            style = self.style(n, active)
            output.append((style, "│" if style == WHITE else "┃"))
            if step > 1 and n != visible[-1]:
                output.append(("", " " * (step - 1)))
        clipped = left + len(visible) < len(self.numbers)
        if clipped:
            output.append((DIM, "›"))
        limit = 3 if height >= 32 else 2 if height >= 26 else 1
        shown = [n for n in labels if n in positions][:limit]
        extra = len(labels) - len(shown)
        for index, n in enumerate(sorted(shown, reverse=True)):
            x = positions[n]
            label = units(active[n].targets) or ", ".join(sorted(active[n].owners))
            label = f"L{n}  {label}"
            suffix = f"  +{extra} · F5" if extra and index == 0 else ""
            # Keep the connector on the layer's exact column, even near the right edge.
            style = self.style(n, active)
            output = []
            rows.append(output)
            if x + 3 + len(label) + len(suffix) <= width:
                guide = [" "] * x
                for m in shown:
                    if positions[m] < x:
                        guide[positions[m]] = "│"
                output.extend(
                    [(DIM, "".join(guide)), (style, "└─ " + label), (DIM, suffix)]
                )
            elif len(label) + len(suffix) + 3 <= x + 1:
                output.extend(
                    [
                        (DIM, suffix),
                        (style, label.rjust(x - 2 - len(suffix)) + " ─┘"),
                    ]
                )
            else:
                size = max(1, width - len(suffix) - 2)
                text = label if len(label) <= size + 1 else label[:size] + "…"
                output.extend([(style, " " + text), (DIM, suffix)])
        return rows

    def candidate_details(self, width):
        with self.lock:
            lines = []
            title, items = self.candidates()
            if items:
                if title == TOP_CANDIDATES:
                    title += " · surgeon ranking, pending validation"
                for line in wrap(title, max(1, width - 1)):
                    lines.append((VIOLET, " " + line))
                for i, item in enumerate(items, 1):
                    prefix = f" {i}. " if len(items) > 1 else "   "
                    for line in wrap(prefix + item.details, max(8, width - 1), subsequent_indent="    "):
                        lines.append((WHITE, line))
            return lines

    def details(self, width):
        with self.lock:
            active = self.current()
            lines = []
            for n in self.numbers:
                h = self.history[n]
                mark = active.get(n)
                style = self.style(n, active)
                state = (
                    ("Trial" if mark.trial else "Active")
                    if mark
                    else ("Saved" if h.saved else "Idle")
                )
                prefix = (
                    f" L{n:<3} {state:<6} {len(h.screened):>4} {len(h.tested):>5}"
                    f" {h.trials:>6} {h.saved:>5} {max(h.rounds, default='—'):>4}"
                )
                text = units(h.tested) or "—"
                if width < 40:
                    prefix = f" L{n:<3} {state:<6}"
                row = prefix + "   " + text
                lines.append((style, row if len(row) <= width else prefix[:width]))

                def extra(label, content, color=DIM):
                    for line in wrap(
                        label + content, max(8, width - 4), subsequent_indent="  "
                    ):
                        lines.append((color, "   " + line))

                if mark:
                    for owner, targets in sorted(mark.owners.items()):
                        extra("Now   ", owner + "  " + units(targets), style)
                if len(row) > width and h.tested:
                    extra("Tested   ", text)
                if width < 40 and (h.rounds or h.saved):
                    extra(
                        "",
                        f"{len(h.screened)} screened, {h.trials} trials, {h.saved} saved",
                    )
                if h.written:
                    extra("Saved   ", units(h.written), CYAN)
            return lines


def parts(spec):
    if isinstance(spec, dict):
        for part in spec.get("combine", [spec]):
            yield part.get("edit") or part.get("ablate") or part


def tracker(ui):
    display = getattr(ui, "layers", None)
    return display if isinstance(display, LayerMap) else None


def bind(ui, session, state, catalog=None, rounds=None):
    if display := tracker(ui):
        from . import study, workflow

        if rounds is None:
            rounds = read(session / "investigations.json", [])
        display.reset(
            read(session / "inventory.json", {}) if catalog is None else catalog,
            rounds,
            state.get("steps", []),
        )
        checkpoint = workflow.checkpoint_identity(state)

        def matches(record):
            return record.get("goal") == state.get("goal") and record.get("checkpoint") == checkpoint

        for rejection in state.get("rejected_plans", []):
            if matches(rejection):
                display.exclude(rejection["edits"])
        latest = None
        for record in rounds:
            if matches(record) and (check := record.get("validation")):
                if check.get("passed") is False:
                    display.exclude(check["candidate"]["edits"])
                latest = record
        for path in study.journal_paths(session):
            log = read(path)
            current = matches(log)
            for entry in log["entries"]:
                if not entry.get("summary", {}).get("draft_id"):
                    continue
                targets = entry.get("trial_targets")
                if targets is None:  # Older notebooks kept coordinates only in pass files.
                    try:
                        targets = study.saved_edits(path.parent, entry)
                    except (OSError, ValueError):
                        continue
                for target in targets:
                    display.record(target, notebook=True)
                if current and study.paired_trial(entry):
                    display.trial(entry, targets)
            if current:
                display.rank(study.candidate_passes(log, log.get("candidate_passes")))
        plan = state.get("plan") or {}
        remaining = plan.get("edits", [])[len(state.get("steps", [])):]
        if remaining:
            number = plan.get("investigation_round")
            record = rounds[number-1] if type(number) is int and 0 < number <= len(rounds) else {}
            display.decision(dict(plan, edits=remaining), record.get("validation"))
        elif latest and latest.get("status") != "reviewed":
            display.review_plan(latest["validation"]["candidate"], "Validating")


@contextmanager
def focus(ui, groups, *, testing=False):
    """Each in-flight request gets its own token, including simultaneous workers."""
    display = tracker(ui)
    token = object()
    try:
        if display:
            display.begin(token, groups, testing)
        yield
    finally:
        if display:
            display.end(token)


@contextmanager
def reads(ui):
    """Keep the layers read by a notebook cell highlighted until the cell returns."""
    display = tracker(ui)
    token = object()

    def report(name):
        display.begin(token, [("Lead notebook", {"tensor": name})], False)

    try:
        yield report if display else None
    finally:
        if display:
            display.end(token)


def review_targets(record):
    proposal = record["proposal"]
    items = [*proposal.get("targets", []), *proposal.get("trials", [])]
    if proposal.get("patch"):
        items.append(proposal["patch"])
    for row in record.get("results", []):
        items.extend(test.get("experiment") for test in row.get("tests", []))
    return [("Lead review", item) for item in items]
