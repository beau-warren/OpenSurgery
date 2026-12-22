import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

from . import cleanup, cloud, conclusion, gemini, hub, investigation, layers, regions, research, standby, study, surgeon, team, updates, validation, weights, workflow
from .desktop import install_shortcut
from .menu import menu_label
from .storage import (
    HOME,
    KEYS,
    ROOT,
    SAVE_LOCK,
    credentials,
    lock,
    new_session,
    read,
    recent_errors,
    record_error,
    save,
    set_key,
    write_file,
)
from .terminal import BLURB, IDLE_SHUTDOWN, MENU, PATIENT, SURGEON, InputCancelled, Terminal, status_rows

KEEP_GPU = "Pause and exit · keep GPU running"
SINGLE = "Single surgeon"
LEAD = "Lead + sub-agent team"
COMPARE = "Compare original and edited"


class GPURequired(Exception):
    """Saved evidence has taken this GPU-free resume as far as it can go."""


class Workbench:
    def __init__(self, ui):
        self.ui = ui
        self.session = None
        self.active_study = None
        self.agents = None
        self.specialists = None
        self.download = None
        self.upload_percent = None
        self.rental_stack = None
        self.allow_launch = True
        self.rental_control = None
        self.worker = None
        self.staged = False
        self.quote = None
        self.original_staged = False
        self.prefs = read(HOME / "preferences.json", {})
        if (self.prefs.get("surgeon") or {}).get("provider") not in surgeon.PROVIDERS:
            self.prefs.pop("surgeon", None)
        self.ui.status = self.status

    def state(self):
        if not self.session:
            raise ValueError("Select /start new surgery or /resume surgery session")
        return read(self.session / "session.json")

    @contextmanager
    def locked_state(self, *, allow_standby=False):
        if not self.session:
            raise ValueError("Select /start new surgery or /resume surgery session")
        session = self.session
        with lock(session):
            state = self.state()
            if standby.marker(state.get("lease")) and not allow_standby:
                raise ValueError("GPU still billing. Use /resume surgery session or /recover GPU.")
            team_mode = surgeon.uses_team(state.get("surgeon") or {})

            def pass_cap(amount=None):
                if amount is not None:
                    with SAVE_LOCK:
                        if self.ui.live_passes is not pass_cap or standby.marker(state.get("lease")):
                            raise ValueError("This session is no longer active.")
                        if type(amount) is not int or amount < 1:
                            raise ValueError("Enter a positive whole number of passes.")
                        save(session / "session.json", dict(state, research_passes=amount))
                        state["research_passes"] = amount
                book = self.active_study
                return (book.log["passes"] if book else None, state.get("research_passes", 50))

            def change(amount):
                with SAVE_LOCK:
                    if self.ui.live_reviewers is not change or standby.marker(state.get("lease")):
                        raise ValueError("This session is no longer active.")
                    self.save_reviewer_limit(session / "session.json", state, amount)

            self.ui.set_live_passes(pass_cap)
            if team_mode:
                self.ui.set_live_reviewers(change)
            try:
                yield state
            finally:
                with SAVE_LOCK:
                    self.ui.set_live_passes(None)
                    if team_mode:
                        self.ui.set_live_reviewers(None)

    def status(self):
        session = self.session
        state = read(session / "session.json", {}) if session else {}
        if display := layers.tracker(self.ui):
            display.saved(state.get("steps", []))
        selected = state.get("surgeon") or self.prefs.get("surgeon") or {}
        gpu = state.get("gpu", "Off")
        status = state.get("status", "Ready")
        mode = state.get("mode", "Surgery")
        download = self.download
        if download is not None:
            status = "Downloading model weights for inspection"
            mode = "Local download"
        if gpu == "Model Download" and self.upload_percent is not None:
            gpu = "Running"
        lease = state.get("lease") or {}
        meter = "\n " + cloud.meter(lease) if "started_at" in lease else ""
        model = f"{selected['model']} · {surgeon.mode_label(selected)}" if selected else "—"
        agents = None
        if surgeon.uses_team(selected):
            limit = (state if session else self.prefs).get("reviewer_limit", team.DEFAULT_REVIEWERS)
            counts = self.agents
            if self.specialists:
                active, queued = self.specialists
                if active:
                    agents = f"{active} specialists active · {queued} queued"
                else:
                    agents = f"Specialists waiting · {queued} queued"
            elif counts is None:
                agents = "Idle"
            else:
                active, total = counts
                label = "subagent" if active == 1 else "subagents"
                agents = f"1 lead + {active} {label}"
                if total != active:
                    agents += f"  ·  {total} spawned this request"
            agents += f"  ·  Lead + {limit} max"
        return [
            (layers.WHITE, f" {state.get('name', 'OpenSurgery')}   ·   {status}\n"),
            *status_rows(
                state.get("patient", "—"), model, gpu, mode,
                download.percent() if download is not None else self.upload_percent,
                downloading=download is not None, agents=agents,
            ),
            (layers.WHITE, meter),
        ]

    def update_agents(self, counts):
        previous = self.agents
        self.agents = counts
        self.ui.app.invalidate()
        if counts is None and previous and previous[1]:
            total = previous[1]
            label = "subagent" if total == 1 else "subagents"
            self.ui.say(f"The lead spawned {total} {label} during this request.")

    def update_specialists(self, active, queued):
        self.specialists = (active, queued) if active or queued else None
        self.ui.app.invalidate()

    def update_download(self, progress):
        self.download = progress
        self.ui.app.invalidate()

    def update_upload(self, percent):
        self.upload_percent = percent
        self.ui.app.invalidate()

    def remote(self, instance, session, identity):
        return cloud.Remote(instance, session, identity, on_upload=self.update_upload)

    def enable_patient_recovery(self, client):
        control = self.rental_control
        worker = self.worker

        def check_active():
            if self.ui.paused.is_set() or self.ui.closing.is_set() or self.ui.rental_ending:
                raise InputCancelled("Patient retry cancelled.")
            if (
                self.worker is not worker or self.rental_control is not control
                or control.state.get("lease") is not control.lease or control.state["gpu"] != "Running"
                or control.expired or control.detached
                or time.monotonic() >= control.deadline(control.lease["budget_usd"])
            ):
                raise RuntimeError("The original rental is no longer available for patient retries.")

        def reconnect(name, attempt, delay):
            check_active()
            self.ui.say(
                f"Patient connection lost · retry {attempt}/{len(cloud.RECONNECT_DELAYS)} in {delay}s. "
                "Checking the same GPU and model before retrying. Billing continues.",
                style="class:pause",
            )
            self.ui.paused.wait(delay)
            check_active()
            worker.recover_patient(client, control.lease, hub.current_files(control.state), name)
            check_active()
            self.ui.say("GPU and checkpoint verified. Retrying the unfinished patient request.")

        worker.on_reconnect = reconnect

    @contextmanager
    def rental_scope(self, state, *, reconnect=False, allow_launch=True):
        """Share one rental and launch decision across all stages of a command."""
        if self.rental_stack is not None:
            yield
            return
        try:
            with ExitStack() as stack:
                self.rental_stack = stack
                self.allow_launch = allow_launch
                reason = None
                try:
                    yield
                except GPURequired:
                    self.ui.say(
                        "Research paused · the next step needs a GPU. Progress is saved. "
                        "Use /resume surgery session when you're ready to restart it.",
                        style="class:pause",
                    )
                except InputCancelled:
                    if not self.worker or self.ui.rental_ending:
                        raise
                    reason = "You cancelled the action. Your progress is saved."
                except (ValueError, cloud.PatientConnectionLost) as error:
                    record_error(self.session, "rental operation", error)
                    if not (self.staged or (reconnect and self.worker)) or self.ui.rental_ending:
                        raise
                    reason = str(error)
                except Exception as error:
                    # Preserve the original failure even if shutdown also fails.
                    record_error(self.session, "rental operation", error)
                    raise
                if self.worker and state.get("gpu") == "Running":
                    self.review_shutdown(state, reason, confirm=not reconnect or bool(reason))
        finally:
            self.rental_stack = None
            self.allow_launch = True
            self.rental_control = None
            self.ui.rental_active = False
            self.worker = None
            self.staged = False
            self.original_staged = False
            had_quote = self.quote is not None
            self.quote = None
            if had_quote and not standby.marker(state.get("lease")):
                state["mode"] = "Surgery"
                if self.ui.paused.is_set() and state["status"] in ("Planned", "Editing"):
                    state["status"] = "Paused"
                save(self.session / "session.json", state)
                if not state.get("lease"):
                    self.ui.say("Progress saved locally. GPU shut down.")

    def budget_reached(self):
        self.ui.rental_ending = True
        self.ui.paused.set()
        self.ui.say(
            "GPU budget reached. Requesting shutdown and keeping the last verified checkpoint.",
            style="class:pause",
        )

    def offer_keep_gpu(self, state):
        lease = state["lease"]
        until = standby.deadline(lease, IDLE_SHUTDOWN)
        extra = max(0, until - time.time()) * lease["hourly_usd"] / 3600
        self.ui.say(
            f"Work will pause. GPU billing continues · {cloud.meter(lease)}\n"
            f"Shutdown request by {standby.local_time(until)} · about {extra:.2f} USD more if left idle.\n"
            "Keep this Pi powered and online. Outages or provider delays can increase charges. "
            "Reopen OpenSurgery and choose /resume surgery session to reconnect.",
            style="class:pause",
        )
        leave = "Keep GPU running and exit"
        if self.pick("Exit while billing continues?", ["Cancel", leave]) != leave:
            return False
        if self.ui.rental_ending or self.ui.paused.is_set():
            return False
        try:
            self.rental_control.detach(until, self.staged)
        except (RuntimeError, OSError, ValueError) as error:
            self.ui.say(f"Could not leave the GPU running. {error}", style="class:pause")
            return False
        self.ui.shutdown()
        return True

    def review_shutdown(self, state, reason=None, *, confirm=True):
        """Keep the same lease, clock, watchdog and session lock through the operator decision."""
        while True:
            if self.ui.paused.is_set():
                if state["status"] in ("Planned", "Editing"):
                    state["status"] = "Paused"
                self.ui.paused.clear()
                reason = "You requested a pause. Progress is saved."
                confirm = True
            # A budget, idle or exit signal always wins over an operator pause.
            if self.ui.rental_ending or self.ui.closing.is_set() is True:
                self.ui.paused.set()
                return
            state["mode"] = "GPU decision"
            save(self.session / "session.json", state)
            try:
                if confirm:
                    self.ui.say(
                        f"GPU still billing · {cloud.meter(state['lease'])}\n"
                        "Yes shuts down the GPU. No keeps it billing and opens options to resume "
                        "or exit with the GPU running. F3 changes the budget."
                    )
                    if reason:
                        self.ui.say(f"Work paused · {reason}", style="class:pause")
                    if self.pick("Terminate instance?", ["Yes", "No"]) == "Yes":
                        return
                    reason = None
                    confirm = False
                options = ["Show session history", "Terminate instance"]
                if self.rental_control:
                    options.insert(1, KEEP_GPU)
                if self.staged:
                    options.insert(0, "Discuss findings with surgeon")
                    if state["status"] in ("Planned", "Paused", "Comparing", "Editing"):
                        options.insert(0, "Resume surgery")
                    elif state["status"] in ("Needs evidence", "Edited"):
                        options.insert(0, "Continue research")
                    if state["status"] == "Edited":
                        options.insert(0, "Read research summary")
                        options.append("Evaluate on this GPU")
                    if state.get("steps"):
                        options.append(COMPARE)
                action = self.pick("GPU running · billing continues", options)
                if action == "Terminate instance":
                    confirm = True
                elif action == KEEP_GPU:
                    if self.offer_keep_gpu(state):
                        return
                elif action == "Show session history":
                    self.history()
                elif action == "Discuss findings with surgeon":
                    self.discuss_findings(state)
                elif action == "Read research summary":
                    if not workflow.analysis(self.session, state):
                        workflow.findings(self.session, state, self.engine(state))
                    self.show_summary(state)
                elif action == "Evaluate on this GPU":
                    self.evaluate_staged(state)
                elif action == COMPARE:
                    self.compare_staged(state)
                elif action in ("Continue research", "Resume surgery"):
                    if state["status"] == "Edited":
                        if not workflow.analysis(self.session, state):
                            workflow.findings(self.session, state, self.engine(state))
                        self.request_more_evidence(state)
                    self.ui.say(
                        "Resuming on the same GPU. Research can use reversible in-memory weight trials."
                    )
                    self.continue_session(state, automatic=True)
                    confirm = True
            except InputCancelled:
                confirm = True
            except (ValueError, cloud.PatientConnectionLost) as error:
                reason = str(error)
                confirm = True

    def additional_cost(self, state, minutes, transfer_bytes=0):
        if not self.quote or "hourly_usd" not in self.quote:
            return True
        minutes += transfer_bytes / (self.quote["transfer_mib_s"] * 1024**2 * 60)
        cost = self.quote["hourly_usd"] * minutes / 60
        lease = state["lease"]
        while not self.ui.paused.is_set():
            remaining = lease["budget_usd"] - cloud.rental_cost(lease)[1]
            self.ui.say(
                f"Estimated additional GPU time {minutes:.1f} min · ${cost:.3f} · "
                f"${max(0, remaining):.3f} remaining in this rental"
            )
            if cost <= remaining:
                return True
            self.ui.say(
                "Estimate exceeds the remaining budget. Press F3 to change the total.",
                style="class:pause",
            )
            if (
                self.pick("GPU budget", ["Pause session", "Recheck budget"])
                != "Recheck budget"
            ):
                break
        return False

    def set_rental_control(self, control):
        self.rental_control = control
        self.ui.set_live_budget(control)

    def staged_worker(self, state, mode, minutes, transfer_bytes=0):
        if self.ui.paused.is_set():
            return None
        if self.worker is not None:
            if not self.additional_cost(state, minutes, transfer_bytes):
                self.ui.paused.set()
                return None
            self.ui.say("Continuing on the running GPU with the staged checkpoint.")
            return self.worker
        if not self.allow_launch:
            raise GPURequired
        approved = self.approve_rental(state, mode, minutes)
        if not approved or self.ui.paused.is_set():
            return None
        client, self.quote, ssh = approved
        self.ui.rental_ending = False
        instance = self.rental_stack.enter_context(
            cloud.rental(
                self.session,
                state,
                client,
                self.quote,
                ssh[0],
                on_limit=self.budget_reached,
                on_budget=self.set_rental_control,
                on_boot_retry=lambda error: self.ui.say(
                    f"Lambda status check failed ({type(error).__name__}). "
                    "Retrying the same GPU while it boots. Billing may continue.",
                    style="class:pause",
                ),
            )
        )
        self.rental_stack.callback(self.ui.set_live_budget, None)
        self.ui.rental_active = True
        self.worker = self.remote(instance, self.session, ssh[1])
        self.enable_patient_recovery(client)
        if self.ui.paused.is_set():
            return None
        self.worker.prepare()
        if self.ui.paused.is_set():
            return None
        self.worker.stage(hub.current_files(state))
        self.staged = True
        return None if self.ui.paused.is_set() else self.worker

    def setup(self):
        current = credentials()
        for key, (label, *_) in KEYS.items():
            value = self.ui.ask(
                f"{label} API key · Enter to " + ("keep saved" if current[key] else "skip"), secret=True
            )
            if value:
                set_key(key, value)
        if (ROOT / ".env").exists():
            (ROOT / ".env").chmod(0o600)
        self.prefs["gpu_budget_usd"] = self.ask_budget("Default")
        self.prefs["onboarded"] = True
        save(HOME / "preferences.json", self.prefs)

    def budget(self, state=None):
        amount = (state or {}).get("gpu_budget_usd")
        if amount is None:
            amount = self.prefs.get("gpu_budget_usd", cloud.DEFAULT_GPU_BUDGET)
        return cloud.budget_usd(amount)

    def ask_budget(self, scope, state=None):
        while True:
            value = self.ui.ask(f"{scope} GPU budget per rental in USD", f"{self.budget(state):.2f}")
            try:
                return cloud.budget_usd(value)
            except ValueError as error:
                self.ui.say(str(error))

    def budget_settings(self):
        if (
            self.session
            and self.pick("GPU budget", ["This session", "Default for new sessions"]) == "This session"
        ):
            with self.locked_state() as state:
                if state.get("lease"):
                    raise ValueError("Recover this rental before changing its budget.")
                state["gpu_budget_usd"] = self.ask_budget("Session", state)
                save(self.session / "session.json", state)
        else:
            self.prefs["gpu_budget_usd"] = self.ask_budget("Default")
            save(HOME / "preferences.json", self.prefs)
        self.ui.say("GPU budget saved. Every launch still requires confirmation.")

    @staticmethod
    def save_reviewer_limit(path, state, amount):
        amount = team.reviewer_limit(amount)
        # The UI and the worker share this state during a rental.
        with SAVE_LOCK:
            save(path, dict(state, reviewer_limit=amount))
            state["reviewer_limit"] = amount

    def agent_settings(self):
        target = self.settings_target("agent limit")
        with lock(target) if target else nullcontext():
            path = target / "session.json" if target else HOME / "preferences.json"
            state = read(path) if target else self.prefs
            if standby.marker(state.get("lease")):
                raise ValueError("Reconnect with /resume surgery session, then press F4.")
            current = state.get("reviewer_limit", team.DEFAULT_REVIEWERS)
            scope = state["name"] if target else "Default for new sessions"
            self.ui.say(
                f"{scope} · Lead + {current} max. Enter the maximum simultaneous subagents. "
                "The lead chooses how many to use and assigns their tasks. Zero keeps the lead alone."
            )
            while True:
                value = self.ui.ask(
                    f"Team subagent limit (0–{team.MAX_REVIEWERS})", str(current), prefix="Lead +"
                )
                try:
                    count = team.reviewer_limit(value)
                except ValueError as error:
                    self.ui.say(str(error), style="class:pause")
                    continue
                self.save_reviewer_limit(path, state, count)
                self.ui.say(f"{scope} · Team saved as Lead + {count}. Single surgeon stays solo.")
                return

    def pick(self, label, options, default=None):
        value = self.ui.ask(label, default or options[0], choices=options)
        for option in options:
            if menu_label(value) == menu_label(option):
                return option
        raise ValueError("Choose a listed option")

    def desktop_shortcut(self):
        self.ui.say(f"Desktop shortcut ready · {install_shortcut(ROOT)}")

    def offer_desktop_shortcut(self):
        if self.prefs.get("desktop_shortcut_offered"):
            return
        answer = self.ui.ask("Add the OS shortcut to your desktop? (y/N)")
        if answer.casefold() in {"yes", "y"}:
            self.desktop_shortcut()
        self.prefs["desktop_shortcut_offered"] = True
        save(HOME / "preferences.json", self.prefs)

    def edit_key(self, key):
        label = KEYS[key][0]
        status = "configured" if credentials()[key] else "unset"
        value = self.ui.ask(
            f"{label} API key ({status}) · Enter to keep · /clear to remove", secret=True
        )
        if not value:
            return
        updated = "" if value == "/clear" else value
        set_key(key, updated)
        self.ui.say(f"{label} API key " + ("saved." if updated else "removed from .env."))
        if credentials()[key] != updated:
            self.ui.say(f"The shell environment supplies the active {label} key.")

    def tool_apis(self):
        provider_keys = {info[0] for info in surgeon.PROVIDERS.values()}
        tools = {label: key for key, (label, *_) in KEYS.items() if key not in provider_keys}
        tool = self.pick("Tool API", list(tools))
        self.edit_key(tools[tool])

    def subscription_account(self, provider, *, sign_out=False, browser=False):
        if provider == "OpenAI":
            args = (
                [surgeon.binary(), "logout"]
                if sign_out
                else [surgeon.binary(), "login", "--device-auth"]
            )
            self.ui.interactive(args, surgeon.environment(), HOME)
            return "login"
        if browser or not shutil.which("agy"):
            action = "Sign out or switch accounts" if sign_out else "Sign in or switch accounts"
            self.ui.say(
                f"{action} at {surgeon.BROWSER[provider]}. Browser handoff uses that browser session."
            )
            return "browser"
        env, work = surgeon.native_context()
        self.ui.say("In Gemini, use /logout to sign out or switch accounts. Exit the CLI to return here.")
        self.ui.interactive(["agy"], env, work)
        return "native"

    def subscriptions(self):
        provider = self.pick("Surgeon account", list(surgeon.PROVIDERS))
        options = ["Subscription sign-in", "Update API key", "Subscription sign-out"]
        if provider in surgeon.BROWSER:
            options.append("Browser handoff account")
        action = self.pick(provider, options)
        if action == "Update API key":
            self.edit_key(surgeon.PROVIDERS[provider][0])
        else:
            saved = self.prefs.get("surgeon", {})
            preferred = self.prefs.get("surgeon_auth", {}).get(provider)
            if preferred is None and saved.get("provider") == provider:
                preferred = saved.get("auth")
            sign_out = action == "Subscription sign-out"
            mode = self.subscription_account(
                provider,
                sign_out=sign_out,
                browser=action == "Browser handoff account" or (sign_out and preferred == "browser"),
            )
            if not sign_out:
                self.prefs.setdefault("surgeon_auth", {})[provider] = mode
                save(HOME / "preferences.json", self.prefs)

    def choose_surgeon(self):
        current = (self.state().get("surgeon") if self.session else None) or self.prefs.get(
            "surgeon", {}
        )
        selected = self.pick_surgeon(current)
        self.prefs.setdefault("surgeon_auth", {})[selected["provider"]] = selected["auth"]
        self.prefs["surgeon"] = selected
        save(HOME / "preferences.json", self.prefs)
        self.ui.say(
            f"Saved {selected['provider']} · {selected['model']} · {surgeon.mode_label(selected)}"
        )
        return selected

    def pick_surgeon(self, current):
        kind = self.pick("Surgeon mode", [SINGLE, LEAD], LEAD if surgeon.uses_team(current) else SINGLE)
        multiple = kind == LEAD
        if multiple:
            self.ui.say("Specialists use your account. Set the maximum in /agent limit or with F4.")
        providers = list(surgeon.PROVIDERS)
        default = current.get("provider")
        provider = self.pick(
            "Surgeon provider", providers, default if default in providers else providers[0]
        )
        if current.get("provider") != provider:
            current = {}
        key_name = surgeon.PROVIDERS[provider][0]
        key = credentials()[key_name]
        sources = {}
        if provider == "OpenAI":
            sources["Use subscription"] = "login"
        elif shutil.which("agy"):
            sources["Use subscription"] = "native"
        if provider == "Gemini" or not multiple:
            sources["API key"] = "api"
        if provider == "Gemini" and not multiple:
            sources["Browser handoff"] = "browser"

        preferred = self.prefs.get("surgeon_auth", {}).get(provider)
        if current and (self.session or preferred is None):
            preferred = current.get("auth", "api")
        if preferred not in sources.values():
            preferred = "api" if key and "api" in sources.values() else None
        if len(sources) == 1:
            preferred = next(iter(sources.values()))
        signed_in = False
        if provider == "OpenAI" and preferred is None:
            try:
                signed_in = surgeon.chatgpt_signed_in()
            except (ValueError, OSError, subprocess.SubprocessError):
                pass  # The API option is still available.
            if signed_in:
                preferred = "login"
        while True:
            if preferred is None:
                preferred = sources[self.pick("Connect " + provider, list(sources))]
            source = next(label for label, value in sources.items() if value == preferred)
            if preferred == "api" and not key:
                if multiple and provider == "Gemini" and "native" not in sources.values():
                    self.ui.say("Gemini teams need an API key or the Antigravity CLI (agy).")
                self.edit_key(key_name)
                key = credentials()[key_name]
                if not key:
                    raise ValueError(
                        f"Configure {provider} in /subscriptions before selecting an API model."
                    )
            if preferred == "login" and not signed_in and not surgeon.chatgpt_signed_in():
                self.subscription_account(provider)
            previous = current.get("model") if current.get("auth", "api") == preferred else None
            model, levels = self.choose_model(provider, sources, source, previous, key, multiple)
            if model:
                break
            preferred = None

        selected = dict(provider=provider, model=model, auth=preferred)
        if multiple:
            if provider == "OpenAI":
                selected["reasoning_effort"] = "ultra"
            else:
                selected["team"] = True
        elif levels:
            options = {"Model default": None}
            options.update({label: key for key, label in surgeon.EFFORTS.items() if key in levels})
            if len(options) > 1:
                default = (
                    surgeon.EFFORTS.get(current.get("reasoning_effort")) if model == previous else None
                )
                choice = self.pick(
                    "Single surgeon · reasoning effort",
                    list(options),
                    default if default in options else ("Max" if "Max" in options else "Model default"),
                )
                if options[choice]:
                    selected["reasoning_effort"] = options[choice]
        return selected

    def choose_model(self, provider, sources, source, previous, key, multiple):
        mode = sources[source]
        can_switch = len(sources) > 1
        label = f"{provider} · {'Team' if multiple else 'Single'} · {source}"
        switch = "Change account method…"
        if mode == "browser":
            self.ui.say(f"Select the model in your signed-in browser at {surgeon.BROWSER[provider]}.")
            catalog = {"Choose in browser": ()}
            if previous:
                catalog[previous] = ()
        else:
            self.ui.say(f"Loading {label} models…")
            try:
                catalog = surgeon.model_catalog(provider, mode, key if mode == "api" else None)
            except team.ReviewError as error:
                self.ui.say(str(error), style="class:pause")
                catalog = {}
            if provider == "Gemini":
                catalog = {
                    name: levels for name, levels in catalog.items() if gemini.text_model(name)
                }
            elif multiple:
                catalog = {name: levels for name, levels in catalog.items() if "ultra" in levels}
        if multiple and not catalog:
            required = (
                "an OpenAI subscription model with Ultra"
                if provider == "OpenAI"
                else "a Gemini text model"
            )
            self.ui.say(f"No team models available. Check /subscriptions for access to {required}.")
            if not can_switch:
                raise ValueError("No compatible models found. Try Single surgeon or another provider.")
            self.pick("Team models unavailable", [switch])
            return None, ()
        models = list(catalog)
        if not models:
            self.ui.say("Catalog unavailable. Enter an exact model ID or check /subscriptions.")
            label = "Exact model ID"
        default = previous if previous in models or not models else models[0]
        if can_switch:
            models.append(switch)
        if multiple:
            model = self.pick(label, models, default)
        else:
            model = self.ask_required(
                label,
                "Enter a model ID to select a surgeon.",
                default or "",
                choices=models,
                custom=True,
            )
        if model == switch:
            return None, ()
        if provider == "Gemini" and mode != "browser" and not gemini.text_model(model):
            raise ValueError("Choose a Gemini text model or enter its gemini- model ID.")
        return model, catalog.get(model, ())

    def settings_target(self, setting):
        scopes = ["Default for new sessions"]
        if self.session:
            scopes.insert(0, "This session")
        if any((HOME / "sessions").glob("*/session.json")):
            scopes.append("Saved session")
        scope = self.pick(f"Apply {setting} to", scopes) if len(scopes) > 1 else scopes[0]
        if scope == "Saved session":
            return self.pick_session()
        return self.session if scope == "This session" else None

    def research_passes(self):
        target = self.settings_target("research passes")
        with lock(target) if target else nullcontext():
            path = target / "session.json" if target else HOME / "preferences.json"
            state = read(path) if target else self.prefs
            amount = self.pass_amount("Exploratory passes per goal and checkpoint",
                                      state.get("research_passes", 50))
            state["research_passes"] = amount
            save(path, state)
            self.ui.say(f"Research notebook · {amount} passes total. Used passes still count. GPU budget unchanged.")

    def pass_amount(self, label, default):
        choices = [f"{n} passes" for n in sorted(set(study.PASS_LIMITS) | {default})]
        choice = self.pick(label, choices + ["Custom amount"], f"{default} passes")
        if choice != "Custom amount":
            return int(choice.split()[0])
        while True:
            text = self.ui.ask(label + " · whole number", str(default)).strip()
            if text.isdecimal():
                try:
                    if (value := int(text)) > 0:
                        return value
                except ValueError:
                    pass
            self.ui.say("Enter a positive whole number of passes.", style="class:pause")

    def review_pass_limit(self, state, engine, book, context):
        used = book.log["passes"]
        state["mode"] = "Pass limit review"
        save(self.session / "session.json", state)
        self.ui.say(f"Research cap reached · {used}/{book.limit} exploratory passes · preparing findings")
        report = conclusion.briefing(engine, book, context)
        if self.ui.paused.is_set():
            return
        self.ui.say(f"Findings · {report['findings']}\nRisks · {report['risks']}\n"
                    f"Recommendation · {report['recommendation']}", style=SURGEON)
        if state.get("lease"):
            self.ui.say("GPU billing continues while you decide. F3 changes the budget.", style="class:pause")
        self.ui.say("Finalizing ends discovery and tests one candidate on 12 fresh pairs. "
                    "You review the results and approve the exact edits before any checkpoint change.")
        extend = "Keep researching"
        finish = "End discovery and finalize edits"
        # The cap can change during the briefing or while this menu is open.
        choice = extend if book.limit > used else self.pick(
            f"Pass {used} · PgUp to review findings", [extend, finish]
        )
        if choice == extend:
            extra = self.pass_amount("Additional exploratory passes", 10) if book.limit <= used else None
            if self.ui.paused.is_set():
                return
            with SAVE_LOCK:
                if extra is not None and book.limit <= used:
                    book.limit = used + extra
                report.update(decision="Continue", new_limit=book.limit)
                save(book.path, book.log)
                state["mode"] = "Surgeon review"
                save(self.session / "session.json", state)
            self.ui.say(f"Continuing from pass {used} · new session cap {book.limit} · GPU budget unchanged")
            return
        if choice != finish or self.ui.paused.is_set():
            return
        self.ui.say("Discovery closed. Selecting the final candidate from saved experiments…")
        candidate = conclusion.final_candidate(engine, book, context)
        report.update(decision="Finalize", selection=candidate["evidence"])
        save(book.path, book.log)
        self.ui.say("Final selection · " + candidate["evidence"], style=SURGEON)
        if not candidate["edits"]:
            self.ui.say("No specific weights could be justified. The checkpoint is unchanged. "
                        "Use /run surgery to revisit the decision.", style="class:pause")
            return
        for index, edit in enumerate(candidate["edits"], 1):
            self.ui.say(research.edit_operation(edit, index))
        state["mode"] = "Validating proposed edits"
        save(self.session / "session.json", state)
        return conclusion.new_round(book, candidate, state["surgeon"])

    def surgeon_mode(self):
        target = self.settings_target("surgeon mode")
        with lock(target) if target else nullcontext():
            path = target / "session.json" if target else HOME / "preferences.json"
            state = read(path) if target else self.prefs
            if state.get("lease"):
                self.ui.say("Finish the current rental before changing this session’s surgeon mode.")
                return
            previous = state.get("surgeon") or {}
            updated = self.pick_surgeon(previous)
            if target:
                if not self.apply_surgeon(state, updated):
                    self.ui.say(
                        "This session has saved edits. Keep its current provider, account and model."
                    )
                    return
            else:
                state.setdefault("surgeon_auth", {})[updated["provider"]] = updated["auth"]
                state["surgeon"] = updated
            save(path, state)
            self.ui.say(
                f"{state.get('name', 'Default for new sessions')} · {updated['model']} · {surgeon.mode_label(updated)}"
            )

    @staticmethod
    def apply_surgeon(state, selected):
        if state.get("lease"):
            return False
        previous = state.get("surgeon") or {}
        if not investigation.same_surgeon(previous, selected):
            if state.get("steps"):
                if previous.get("provider") in surgeon.PROVIDERS:
                    return False
                # Retain the edited checkpoint and historical evidence on provider retirement.
                state.setdefault("previous_surgeons", []).append(previous)
            else:
                state["status"] = "New"
                state.pop("plan", None)
        state["surgeon"] = selected
        return True

    def handoff(self, url, prompt):
        folder = self.session or HOME
        path = folder / "surgeon-request.txt"
        write_file(path, prompt.encode())
        self.ui.say(
            f"Send the contents of {path} to your selected model at {url}. Paste one-line JSON or enter the path of a saved reply."
        )
        answer = self.ui.ask("Surgeon JSON or response file")
        if not answer.lstrip().startswith(("{", "```")):
            return Path(answer).expanduser().read_text()
        return answer

    def engine(self, state):
        return surgeon.Surgeon(
            state["surgeon"],
            credentials(),
            self.handoff,
            on_agents=self.update_agents,
            session=state,
            ui=self.ui,
        )

    def ask_required(self, label, guidance, *args, **kwargs):
        while True:
            value = self.ui.ask(label, *args, **kwargs).strip()
            if value:
                return value
            self.ui.say(guidance)

    def ask_source(self, *, dataset=False):
        if dataset:
            label = "Training dataset · Enter to let the surgeon plan without a dataset"
            hint = "Enter owner/dataset or its Hugging Face dataset URL, or press Enter to skip."
        else:
            label = "Hugging Face source model"
            hint = "Enter a model ID like Qwen/Qwen3-0.6B or its Hugging Face model URL."
        while True:
            value = self.ui.ask(label).strip()
            if dataset and not value:
                return ""
            try:
                return hub.repo_id(value, "dataset" if dataset else "model")
            except ValueError:
                self.ui.say(hint)

    def ask_destination(self, patient):
        owner = ""
        while True:
            label = (
                f"New private model name under {owner}"
                if owner
                else "Hugging Face output account or owner/model"
            )
            value = self.ui.ask(label).strip()
            if owner and "/" not in value and value:
                value = f"{owner}/{value}"
            try:
                output = hub.repo_id(value)
            except ValueError:
                if owner:
                    self.ui.say(f"Enter a model name like my-edited-model for {owner}, without spaces.")
                else:
                    self.ui.say("Enter your Hugging Face username, organization or owner/model.")
                continue
            if "/" not in output:
                owner = output
                self.ui.say(
                    f"Choose a name for your edited model, for example {owner}/my-edited-model. "
                    "You can also enter a full owner/model to change accounts."
                )
                continue
            if output.casefold() == patient.casefold():
                self.ui.say("That is the source model. Choose a different private destination.")
                continue
            self.ui.say(
                f"Private destination · {output} · Upload requires your approval after editing."
            )
            return output

    def start(self):
        name = self.ask_required("Name of surgery session", "Enter a session name, for example test-1.")
        patient = self.ask_source()
        output = self.ask_destination(patient)
        selected = self.prefs.get("surgeon") or self.choose_surgeon()
        dataset = self.ask_source(dataset=True)
        goal = self.ask_required(
            "Describe the target behavior and constraints",
            "Enter a goal describing what you want the edited model to do differently.",
        )
        budget = self.ask_budget("Session")
        self.session = new_session(
            name, patient, output, selected, dataset, goal, gpu_budget_usd=budget,
            reviewer_limit=self.prefs.get("reviewer_limit", team.DEFAULT_REVIEWERS),
            research_passes=self.prefs.get("research_passes", 50),
        )
        if display := layers.tracker(self.ui):
            display.reset()
        self.ui.say(f"Session {name} saved locally. Use /run surgery to continue if preparation stops.")
        self.run_surgery()

    def pick_session(self, label="Select session", *, edited_only=False):
        sessions = sorted(
            (HOME / "sessions").glob("*/session.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        if not sessions:
            raise ValueError("No saved sessions")
        options = {}
        for path in sessions:
            state = read(path)
            if edited_only and not state.get("steps"):
                continue
            status = "Paused · GPU billing" if standby.marker(state.get("lease")) else state["status"]
            options[f"{state['name']} · {status} · {path.parent.name[:8]}"] = path.parent
        if not options:
            raise ValueError("Chat requires a session with at least one saved weight edit. "
                             "Publishing to Hugging Face is optional.")
        return options[self.pick(label, list(options))]

    def delete_session(self):
        session = self.pick_session("Choose a session to delete")
        with cleanup.locked_session(session) as state:
            models, kept = cleanup.model_caches(session, state)
            name = f"{state['name']} · {session.name[:8]}"
            size = cleanup.disk_size(session)
            self.ui.say(
                f"{name} · {state['patient']}\n"
                f"Local session · {cleanup.size_label(size)} including history, reports and "
                f"{len(state.get('steps', []))} checkpoint edits. Hugging Face repositories stay unchanged."
            )
            for message in kept:
                self.ui.say(message)
            include_models = "Delete session and unshared model cache"
            options = ["Cancel", "Delete session only"]
            if models:
                for model in models:
                    self.ui.say(
                        f"Optional local cache · {model.repo} · all revisions · {cleanup.size_label(model.size)}"
                    )
                options.append(include_models)
            action = self.pick("Delete local data", options)
            if action == "Cancel":
                return
            selected = models if action == include_models else ()
            total = size + sum(m.size for m in selected)
            cache_note = ", ".join(m.repo for m in selected) or "None"
            self.ui.say(
                f"Permanent deletion · {name} · about {cleanup.size_label(total)}\n"
                f"Model caches to remove (all revisions) · {cache_note}. This cannot be undone.",
                style="class:pause",
            )
            if self.pick("Confirm deletion", ["Cancel", "Permanently delete"]) != "Permanently delete":
                return
            try:
                cleanup.remove(session, selected)
            finally:
                if self.session == session and not (session / "session.json").exists():
                    self.session = None
                    if display := layers.tracker(self.ui):
                        display.reset()
            self.ui.say(f"Deleted {name} locally. Model caches removed · {cache_note}")

    def select_session(self, session=None, *, show_history=True):
        self.session = session or self.pick_session()
        layers.bind(self.ui, self.session, self.state())
        if show_history:
            self.history()

    def history(self):
        state = self.state()
        self.ui.say(f"Session history · {state['name']} · {state['status']}")
        for path in study.journal_paths(self.session):
            log = read(path)
            for report in log.get("reviews", []):
                self.ui.say(f"Pass {report['passes']} · {report.get('decision', 'Awaiting decision')} · "
                            + report["findings"], style=SURGEON)
        for interview in read(self.session / "baselines.json", []):
            questions = interview["questions"]
            answered = sum(bool(q.get("patient_answer")) for q in questions)
            self.ui.say(f"Interview · {answered} of {len(questions)} questions answered")
        for number, record in enumerate(read(self.session / "investigations.json", []), 1):
            results = record["results"]
            trials = sum(len(result["tests"]) for result in results)
            self.ui.say(
                f"Round {number} · {record['status']} · {len(results)} pairs · {trials} temporary tests"
            )
            reused = sum(
                "reused_from" in result for row in results for result in [row["baseline"], *row["tests"]]
            )
            if reused:
                self.ui.say(f"Measurements reused from earlier rounds · {reused}")
            groups = sum("combine" in t["experiment"] for row in results for t in row["tests"])
            if groups:
                self.ui.say(f"Combined interventions · {groups}")
            for message in regions.summary(record):
                self.ui.say(message)
            check = record.get("validation", {})
            if check and "summary" not in check:
                total = 2 * len(check.get("pairs", []))
                self.ui.say(f"Fresh validation · {len(check.get('results', []))}/{total} comparisons saved"
                            if total else "Fresh validation · preparing reserved pairs")
            self.ui.say(record["proposal"]["hypothesis"], style=SURGEON)
            for batch, report in record.get("specialists", {}).items():
                self.ui.say(f"Specialist reviews · batch {batch} · " + ", ".join(report["reviews"]))
            if record.get("assessment"):
                self.ui.say("Surgeon · " + record["assessment"]["evidence"], style=SURGEON)
        self.ui.say(f"Committed edits · {len(state['steps'])}")
        for step in state["steps"]:
            edit = step["edit"]
            self.ui.say(f"{edit['tensor']} · {edit['op']} · {edit['count']} weights at {weights.location(edit)}")
        for row in recent_errors(self.session)[-3:]:
            detail = f"{row['utc']} UTC · {row['stage']} · {row['error']}"
            if "file_number" in row and "file_count" in row:
                detail += f" · file {row['file_number']}/{row['file_count']}"
            if "bytes_sent" in row and "file_bytes" in row:
                detail += f" · {row['bytes_sent'] / cloud.GIB:.2f}/{row['file_bytes'] / cloud.GIB:.2f} GiB sent"
            if "elapsed_seconds" in row:
                detail += f" · {row['elapsed_seconds']}s elapsed"
            if "timeout_seconds" in row:
                detail += f" · {row['timeout_seconds']}s timeout"
            if "exit_code" in row:
                detail += f" · exit {row['exit_code']}"
            if "status_code" in row:
                detail += f" · HTTP {row['status_code']}"
            self.ui.say("Past error · " + detail, style="class:pause")

    def resume(self):
        session = self.pick_session()
        s = read(session / "session.json")
        if s.get("lease") and not standby.marker(s["lease"]):
            self.select_session(session, show_history=False)
            self.check_interrupted_gpu(s)
            if s["lease"]:
                if standby.marker(s["lease"]):
                    self.resume_gpu(s)
                return
        if not s.get("lease") and s["status"] in (
            "Paused", "Editing", "Comparing", "Planned", "New", "Needs evidence"
        ):
            self.ui.say(
                f"{s['name']} · {s['status']} · GPU off. Choose No to open the saved session "
                "without starting work."
            )
            research = not s.get("plan") or s["status"] == "Needs evidence"
            question = "Continue research?" if research else "Resume surgery?"
            if self.pick(question, ["Yes", "No"]) == "No":
                self.select_session(session)
                self.ui.say("Session loaded. Work remains paused. Use /resume surgery session to continue.")
                return
            self.ui.say(
                "Yes opens quotes for a new rental. You'll confirm launch and any edits separately. "
                "No keeps the GPU off and lets the surgeon work until a GPU is needed."
            )
            restart = self.pick("Restart GPU instance now?", ["Yes", "No"]) == "Yes"
            self.select_session(session, show_history=False)
            self.run_surgery(restart_gpu=restart)
            return

        self.select_session(session)
        if standby.marker(s.get("lease")):
            self.resume_gpu(s)
        else:
            self.ui.say(
                "Session loaded. Use /compare patients, /chat with patient, /evaluate patient or /report."
            )

    def check_interrupted_gpu(self, saved):
        """Reconcile a recorded launch only when no foreground session owns it."""
        lease = saved["lease"]
        if not all(lease.get(k) for k in ("id", "name", "started_at", "hourly_usd", "budget_usd")):
            self.ui.say("Unresolved rental. Check Lambda and use /recover GPU before renting again.",
                        style="class:pause")
            return
        self.ui.say("Checking the saved rental with Lambda. No new GPU will launch during this check.")
        client = cloud.Lambda(credentials()["LAMBDA_API_KEY"])
        with lock(self.session):
            if self.state() != saved:
                raise ValueError("This session changed. Reload it before reconnecting.")
            record = cloud.read_instance(client, lease["id"])
            status = record["status"]
            if status == "terminated":
                cloud.record_termination(self.session, saved)
                self.ui.say("Lambda confirmed the previous GPU is off. Your checkpoint is saved.")
                return
            if record.get("id") != lease["id"] or record.get("name") != lease["name"]:
                raise ValueError("Lambda returned a different GPU. Check your account before continuing.")
            if status != "active" or not record.get("ip"):
                self.ui.say(
                    f"Lambda reports {status}. Billing may continue. Retry /resume surgery session "
                    "after the status changes, or use /recover GPU to request shutdown.",
                    style="class:pause",
                )
                return
            until = standby.deadline(lease, IDLE_SHUTDOWN)
            if until <= time.time():
                raise ValueError("The GPU is still running past budget. Use /recover GPU to shut it down.")
            # A failed startup can leave a partial upload. Re-stage from the local
            # checkpoint after the user chooses to reconnect, under the original budget.
            saved["gpu"] = "Running"
            standby.handoff(self.session, saved, until, staged=False)
        self.ui.say("Lambda confirmed the original GPU is running. Reconnect to upload the checkpoint again.")

    def resume_gpu(self, saved):
        lease = saved["lease"]
        hold = lease["standby"]
        self.ui.say(
            f"Paused GPU · {cloud.meter(lease)}\n"
            f"Shutdown scheduled for {standby.local_time(hold['until'])}. "
            "Reconnecting keeps the original launch time and budget."
        )
        reconnect = "Reconnect to running GPU"
        action = self.pick("Paused GPU", [reconnect, "Keep paused", "Terminate instance"])
        if action == "Keep paused":
            return
        if action == "Terminate instance":
            if self.pick("Terminate instance?", ["No", "Yes"]) == "Yes":
                self.end_paused_gpu(hold)
            return
        if time.time() >= hold["until"] or saved["gpu"] != "Running":
            raise ValueError("The pause has expired or shutdown is underway. Check /recover GPU.")
        keys = credentials()
        client = cloud.Lambda(keys["LAMBDA_API_KEY"])
        record = cloud.read_instance(client, lease["id"])
        if record["status"] == "terminated":
            self.end_paused_gpu(hold)
            return
        if (
            record["status"] != "active"
            or record.get("id") != lease["id"]
            or record.get("name", lease["name"]) != lease["name"]
            or not record.get("ip")
        ):
            raise ValueError("Could not verify the paused GPU. Check the provider before reconnecting.")

        # Keep the independent timer running through network and checkpoint checks.
        # Do not hold the session lock while waiting on SSH or the operator.
        worker = self.remote(record, self.session, HOME / "ssh" / "worker")
        hub.restore(saved, keys["HF_TOKEN"], on_download=self.update_download)
        files = hub.current_files(saved)
        if hold["staged"]:
            self.ui.say("Verifying the checkpoint on the running GPU…")
            worker.verify_checkpoint(files)
        with self.locked_state(allow_standby=True) as state:
            if (
                not standby.matches(state, hold["token"])
                or state["lease"]["id"] != lease["id"] or state["gpu"] != "Running"
            ):
                raise ValueError("This rental changed while reconnecting. Reload the session.")
            self.ui.rental_ending = False
            with self.rental_scope(state, reconnect=True):
                control = self.rental_stack.enter_context(
                    cloud.monitored(self.session, state, client, self.budget_reached, reconnect=True)
                )
                self.set_rental_control(control)
                self.rental_stack.callback(self.ui.set_live_budget, None)
                self.ui.rental_active = True
                self.worker = worker
                self.enable_patient_recovery(client)
                self.quote = read(self.session / "approved-quote.json", {})
                self.quote.update(
                    hourly_usd=lease["hourly_usd"], budget_usd=lease["budget_usd"],
                    transfer_mib_s=lease.get("transfer_mib_s", 15),
                )
                state["files"] = saved["files"]
                state["steps"] = saved["steps"]
                try:
                    worker.prepare()
                    if not hold["staged"] and not self.ui.paused.is_set():
                        worker.stage(files)
                    self.staged = hold["staged"] or not self.ui.paused.is_set()
                    self.ui.say("Reconnected to the same GPU. The original rental clock is still running.")
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                    raise ValueError(f"GPU preparation failed. {error}") from error

    def end_paused_gpu(self, hold):
        with lock(self.session):
            state = self.state()
            if not standby.matches(state, hold["token"]):
                raise ValueError("This rental changed. Reload the session.")
            cloud.close_lease(self.session, state, cloud.Lambda(credentials()["LAMBDA_API_KEY"]))
        self.ui.say("GPU off. The local checkpoint is saved.")

    def approve_rental(self, state, mode, minutes):
        self.ui.say("Checking available GPUs. Choose a quote, then confirm the launch separately.")
        keys = credentials()
        client = cloud.Lambda(keys["LAMBDA_API_KEY"])
        edits = []
        if mode in ("surgery", "surgery with replay"):
            catalog = read(self.session / "inventory.json")
            edits = [
                catalog[e["tensor"]]["file"] for e in state["plan"]["edits"][len(state["steps"]) :]
            ]
        rate = float(self.prefs.get("transfer_mib_s", 15))
        minute_budget = minutes
        while True:
            budget = self.budget(state)
            offers = cloud.quotes(
                client.offers(),
                hub.current_files(state),
                mode,
                edits=edits,
                minutes=minute_budget,
                transfer_mib_s=rate,
            )
            if not offers:
                raise ValueError("No suitable single-GPU capacity. Run the command again to refresh.")
            quote_choices = {}
            for q in [offer for offer in offers if offer["total_usd"] <= budget][:20]:
                label = (
                    f"{q['instance']} · {q['region']} · {q['gpu_gb']} GB · "
                    f"${q['hourly_usd']:.2f}/h · {q['minutes']:.1f} min · ${q['total_usd']:.3f} estimated"
                )
                quote_choices[label] = q
            self.ui.say(
                f"Includes 8 min for boot/build, {minute_budget} min of work and transfer at {rate} MiB/s. "
                "The first quote has the lowest estimated rental cost. Estimates exclude surgeon API fees."
            )
            if not quote_choices:
                self.ui.say(
                    f"Lowest estimate ${offers[0]['total_usd']:.3f} exceeds this rental's budget."
                )
            choice = self.pick(
                f"GPU rental quote · ${budget:.2f} budget",
                [*quote_choices, "Change GPU budget", "Refresh", "Revise timing", "Cancel"],
                default=None if quote_choices else "Cancel",
            )
            if choice == "Change GPU budget":
                state["gpu_budget_usd"] = self.ask_budget("Session", state)
                save(self.session / "session.json", state)
                continue
            if choice == "Refresh":
                continue
            if choice == "Revise timing":
                minute_budget = float(self.ui.ask("Workload minutes", str(minute_budget)))
                rate = float(self.ui.ask("Measured transfer MiB/s", str(rate)))
                continue
            if choice == "Cancel":
                return None
            quote = quote_choices[choice]
            quote["budget_usd"] = budget
            self.ui.say(f"{mode.capitalize()} · {choice}")
            self.ui.say(
                f"GPU stays rented through review and approved work. ${budget:.2f} per rental "
                f"allows about {60 * budget / quote['hourly_usd']:.1f} min including idle time. "
                "Warning at 30 idle min, save and stop at 60 or sooner at budget. "
                "Estimated cost only. Provider shutdown delays can increase the bill."
            )
            approval = self.ui.ask("PRESS ENTER TO LAUNCH GPU INSTANCE", confirm=True)
            if approval is not True or self.ui.paused.is_set():
                return None
            quote["approved_at"] = time.time()
            save(self.session / "approved-quote.json", quote)
            return client, quote, cloud.ssh_identity(client, HOME)

    def choose_planning_split(self, repo, splits, token):
        options = {f"Use {s['config']}/{s['split']} for planning": s for s in splits}
        companion = "hirundo-io/StateCensor-Realignment-SFT"
        companion_option = f"Use {companion}"
        choices = list(options)
        if repo.casefold() == "hirundo-io/statecensor-bench":
            self.ui.say(
                "StateCensor-Bench contains evaluation questions. Its companion training dataset includes reference answers."
            )
            choices.insert(0, companion_option)
        self.ui.say("Any examples shown to the surgeon should be excluded from held-out evaluation.")
        choice = self.pick(f"{repo} has no training split", choices)
        if choice == companion_option:
            return hub.dataset_source(companion, token)
        return options[choice]

    def patient_baseline(self, state, engine, goal, *, automatic=False):
        path = self.session / "baselines.json"
        runs = read(path, [])
        run = workflow.matching_baseline(runs, state, goal)
        if run and all("patient_answer" in q for q in run["questions"]):
            self.ui.say("Reusing the patient’s saved answers for this goal and checkpoint.")
            return run["questions"]

        ask_patient = "Have the surgeon interview the patient"
        if not automatic and (
            self.pick("Plan without a dataset", [ask_patient, "Plan from the goal alone"])
            != ask_patient
        ):
            return None
        if run is None:
            self.ui.say("The surgeon is preparing questions for your goal.")
            run = dict(
                goal=goal,
                checkpoint=workflow.checkpoint_identity(state),
                surgeon=state["surgeon"],
                questions=engine.baseline_questions(
                    state["patient"], goal, ui=self.ui if automatic else None
                ),
            )
            runs.append(run)
            save(path, runs)
        pending = [q for q in run["questions"] if "patient_answer" not in q]
        self.ui.say(
            f"Patient baseline · {len(pending)} of {len(run['questions'])} need a complete answer"
        )
        for question in pending:
            self.ui.say(question["prompt"], style=SURGEON)
        if self.ui.paused.is_set():
            raise InputCancelled("Baseline paused")
        with self.rental_scope(state):
            remote = self.staged_worker(state, "baseline", max(2, len(pending)))
            if remote is None:
                self.ui.say("Questions saved. Use /run surgery to return to planning.")
                raise InputCancelled("Baseline cancelled")
            state["mode"] = "Patient baseline"
            save(self.session / "session.json", state)
            with remote.interviews() as ask:
                while pending:
                    if self.ui.paused.is_set():
                        raise InputCancelled("Baseline paused")
                    answers = ask([q["prompt"] for q in pending])
                    self.ui.say(f"Patient interview · batch of {len(answers)}")
                    incomplete = None
                    for result in answers:
                        q = pending.pop(0)
                        try:
                            q["patient_answer"] = cloud.checked_answer(result)
                        except ValueError as error:
                            incomplete = str(error)
                            continue
                        q["finish_reason"] = "stop"
                        save(path, runs)
                        self.ui.say(q["prompt"], style=SURGEON)
                        self.ui.say(f"Patient · {q['patient_answer']}", style=PATIENT)
                    if incomplete:
                        raise ValueError(incomplete + " Completed replies in this batch are saved.")
            state["mode"] = "Surgeon review"
            save(self.session / "session.json", state)
            if self.ui.paused.is_set():
                raise InputCancelled("Baseline paused")
        return run["questions"]

    def investigate(self, state, engine, baseline, *, automatic=False):
        # Keep the loaded model across rounds, then release its VRAM before any
        # approved checkpoint writes, replay or other work on this rental.
        with ExitStack() as resources:
            self.research_rounds(state, engine, baseline, automatic, resources)

    def research_rounds(self, state, engine, baseline, automatic, resources):
        path = self.session / "investigations.json"
        adaptive = engine.adaptive
        rounds = read(path, [])
        files = hub.current_files(state)
        catalog = weights.inspect(files)
        save(self.session / "inventory.json", catalog)
        layers.bind(self.ui, self.session, state, catalog, rounds)
        held_out = [
            case["prompt"] for case in read(self.session / "evaluation.json", {}).get("cases", [])
        ]
        measure = None
        notebook = None
        # One study per goal and checkpoint. Delegation changes who can advise the
        # surgeon, never the notebook, the pass allowance or the GPU worker.
        if automatic and isinstance(engine, surgeon.Surgeon):
            def get_worker(minutes):
                nonlocal measure
                remote = self.staged_worker(state, "investigation", minutes)
                if remote is None:
                    raise InputCancelled("Exploratory pass paused. No new measurement requested.")
                if measure is None:
                    measure = resources.enter_context(remote.investigation())
                return measure

            notebook = study.Study(self.session, state, workflow.checkpoint_identity(state),
                                   catalog, files, held_out, self.ui, get_worker)
            self.active_study = notebook
            resources.callback(setattr, self, "active_study", None)
            notebook.reserve(pair[k] for record in rounds for pair in record.get("validation", {}).get("pairs", [])
                             for k in ("prompt", "control"))
            engine.study = notebook
            resources.callback(delattr, engine, "study")
            resources.callback(notebook.close)
            self.ui.say(f"Research notebook · {notebook.log['passes']}/{notebook.limit} exploratory passes · "
                        f"{notebook.log['cells']}/{study.MAX_CELLS} notebook cells used")
        while not self.ui.paused.is_set():
            if self.worker and state["mode"] != "Surgeon review":
                state["mode"] = "Surgeon review"
                save(self.session / "session.json", state)
            matched = workflow.matching_rounds(rounds, state)
            context = dict(
                session=workflow.surgeon_context(state),
                planning_examples=state.get("training"),
                patient_baseline=baseline,
                investigations=investigation.evidence(matched),
                evaluation=workflow.grade_summary(self.session, state),
            )
            if automatic:
                context["coverage_by_layer"] = regions.coverage(catalog, matched)
                number = 1 + sum(r["status"] == "reviewed" for r in matched)
                self.ui.say(f"Automatic research · round {number} on this checkpoint")
                if lease := state.get("lease"):
                    context["remaining_gpu_minutes"] = round(cloud.remaining_minutes(lease), 1)
            last = matched[-1] if matched else None
            if last and last["status"] == "finalizing":
                current = last
                self.ui.say("Resuming final validation · discovery is closed.")
            elif (notebook and notebook.log["passes"] >= notebook.limit
                  and not (last and last["status"] == "measured" and last.get("validation"))):
                current = self.review_pass_limit(state, engine, notebook, context)
                if not current:
                    if state["mode"] == "Surgeon review":
                        continue
                    return
                rounds.append(current)
                save(path, rounds)
            else:
                try:
                    current = investigation.review(
                        self.session,
                        rounds,
                        last,
                        state=state,
                        checkpoint=workflow.checkpoint_identity(state),
                        context=context,
                        catalog=catalog,
                        files=files,
                        held_out=held_out + [
                            pair[k] for record in rounds for pair in record.get("validation", {}).get("pairs", [])
                            for k in ("prompt", "control")
                        ],
                        engine=engine,
                        ui=self.ui,
                        pick=self.pick,
                        automatic=automatic,
                    )
                except study.PassLimitReached:
                    continue
            if not current or self.ui.paused.is_set():
                return
            if display := layers.tracker(self.ui):
                display.round = len(rounds)
            if investigation.remaining(current):
                saved = investigation.saved_measurements(rounds, current) if automatic else {}
                minutes = investigation.estimated_minutes(current, saved)
                if minutes:
                    remote = self.staged_worker(state, "investigation", minutes)
                    if remote is None:
                        self.ui.say("Plan saved. Use /investigate to review it again.")
                        return
                    current["rentals"].append(self.quote)
                    save(path, rounds)
                    state["mode"] = "Investigation"
                    save(self.session / "session.json", state)
                    if measure is None:
                        measure = resources.enter_context(remote.investigation())
                investigation.collect(self.session, rounds, current, measure, self.ui)
                state["mode"] = "Surgeon review"
                save(self.session / "session.json", state)
                if investigation.remaining(current):
                    command = "/run surgery" if automatic else "/investigate"
                    self.ui.say(f"Investigation paused. Resume with {command}.", style="class:pause")
                    return
            if (
                automatic
                and current.get("automatic")
                and current["status"] == "accepted"
                and surgeon.uses_team(state["surgeon"])
                and engine.reviewer_limit
                and regions.projections(catalog)
            ):
                if self.ui.paused.is_set():
                    return
                matched = workflow.matching_rounds(rounds, state)
                if "regions" not in current:
                    slots = engine.reviewer_limit
                    if lease := state.get("lease"):
                        slots = min(slots, int(cloud.remaining_minutes(lease) // regions.MAX_MINUTES))
                    current["regions"] = regions.assign(
                        catalog, matched, current, slots if measure else 0
                    )
                    save(path, rounds)
                count = len(current["regions"])
                if regions.needs_worker(current):
                    self.ui.say(
                        f"Regional experiments · {count} assignments on one patient · "
                        f"up to {count * 4} additional paired comparisons"
                    )
                    remote = self.staged_worker(
                        state, "investigation", regions.estimated_minutes(current)
                    )
                    if remote is None:
                        return
                    if measure is None:
                        measure = resources.enter_context(remote.investigation())
                    state["mode"] = "Regional experiments"
                    save(self.session / "session.json", state)
                    regions.explore(
                        engine,
                        current,
                        catalog,
                        measure,
                        investigation.saved_measurements(rounds, current),
                        self.ui,
                        self.update_specialists,
                        lambda: save(path, rounds),
                        adaptive,
                        files=files,
                    )
                    if self.ui.paused.is_set():
                        return
                state["mode"] = "Independent review"
                save(self.session / "session.json", state)
                regions.review(
                    engine, current, self.ui, self.update_specialists, lambda: save(path, rounds), adaptive
                )
                state["mode"] = "Surgeon review"
                save(self.session / "session.json", state)
                if self.ui.paused.is_set():
                    return
            finalizing = current["status"] == "finalizing"
            if not finalizing:
                current["status"] = "measured"
            current["coverage_by_layer"] = regions.coverage(
                catalog, workflow.matching_rounds(rounds, state)
            )
            save(path, rounds)
            if self.ui.paused.is_set():
                return
            if "validation" not in current:
                self.ui.say("Measurements saved. The surgeon is reviewing the results…")
            planning = dict(
                state,
                files=files,
                baseline=(baseline or {}).get("questions"),
                automatic_research=automatic,
                discussion=workflow.surgeon_context(state),
                investigations=investigation.evidence(
                    workflow.matching_rounds(rounds, state),
                    full_replies=True,
                ),
                evaluation=workflow.grade_summary(self.session, state),
            )
            check = current.get("validation")
            if check is None:
                with investigation.timed(current, "lead_seconds"), layers.focus(
                    self.ui, layers.review_targets(current)
                ):
                    try:
                        proposal = engine.plan(planning, catalog, ui=self.ui if automatic else None)
                    except study.PassLimitReached:
                        continue
                for line in regions.summary(current):
                    self.ui.say(line)
                if automatic and proposal["edits"]:
                    check = current["validation"] = dict(
                        candidate=proposal, surgeon=state["surgeon"], pair_count=validation.PAIR_COUNT
                    )
                    save(path, rounds)
            if check is not None:
                if display := layers.tracker(self.ui):
                    display.review_plan(check["candidate"], "Validating")
                if self.ui.paused.is_set():
                    return
                if "pairs" not in check:
                    excluded = workflow.observed_prompts(
                        state.get("training"), read(self.session / "baselines.json", []), rounds
                    )
                    excluded.update(study.used_prompts(self.session))
                    check.update(validation.prepare(
                        engine, state["goal"], excluded.union(held_out), self.ui,
                        count=check.get("pair_count", 2),
                    ))
                    if notebook:
                        notebook.reserve(pair[k] for pair in check["pairs"] for k in ("prompt", "control"))
                    save(path, rounds)
                pending = validation.remaining(check)
                if pending:
                    minutes = 2 * pending * investigation.MINUTES_PER_COMPARISON
                    remote = self.staged_worker(state, "investigation", minutes)
                    if remote is None:
                        return
                    if measure is None:
                        measure = resources.enter_context(remote.investigation())
                    state["mode"] = "Validating proposed edits"
                    save(self.session / "session.json", state)
                    validation.compare(check, measure, lambda: save(path, rounds), self.ui)
                    state["mode"] = "Surgeon review"
                    save(self.session / "session.json", state)
                if self.ui.paused.is_set():
                    return
                if "grades" not in check:
                    with layers.focus(self.ui, [("Lead review", e) for e in check["candidate"]["edits"]]):
                        validation.assess(engine, state["goal"], check, self.ui, lambda: save(path, rounds))
                    check["reviewer"] = state["surgeon"]
                    save(path, rounds)
                proposal = validation.decision(check)
                if finalizing:
                    conclusion.complete_round(current)
            proposal["investigation_round"] = next(i for i, r in enumerate(rounds, 1) if r is current)
            workflow.save_plan(self.session, state, proposal)
            if display := layers.tracker(self.ui):
                display.decision(proposal, check)
            current.update(status="reviewed", assessment=proposal, reviewer=state["surgeon"])
            save(path, rounds)
            workflow.audit_report(self.session, state)
            self.ui.say("Surgeon assessment · " + proposal["evidence"], style=SURGEON)
            if finalizing or proposal["edits"] or self.ui.paused.is_set():
                return
            if automatic:
                if proposal.get("stop_reason"):
                    self.ui.say("Trying a different approach · " + proposal["stop_reason"], style=SURGEON)
                elif proposal.get("next_test"):
                    self.ui.say("Next experiment · " + proposal["next_test"], style=SURGEON)
                continue
            while not self.ui.paused.is_set():
                stop = "Pause session" if self.worker else "Finish for now"
                decision = self.pick(
                    "More evidence needed",
                    [stop, "Plan another round", "Discuss findings with surgeon"],
                )
                if decision == "Plan another round":
                    break
                if decision == stop:
                    self.ui.say(
                        "Use /investigate to continue or /chat with surgeon to discuss the findings."
                    )
                    return
                self.discuss_findings(state)

    def run_surgery(self, *, investigation_only=False, restart_gpu=None):
        """A resume can request a GPU up front or keep it off. Other runs rent on demand."""
        with self.locked_state() as state:
            if state["lease"]:
                raise ValueError("Recover the existing rental first")
            if (state.get("surgeon") or {}).get("provider") not in surgeon.PROVIDERS:
                raise ValueError("This saved provider is unavailable. Choose OpenAI or Gemini in /surgeon model.")
            if investigation_only and state["status"] != "Needs evidence":
                self.ui.say(
                    "Use /run surgery to review the current plan. Investigations open when evidence is missing."
                )
                return
            automatic = not investigation_only
            token = credentials()["HF_TOKEN"]
            before = len(state["steps"])
            completed = False
            with self.rental_scope(state, allow_launch=restart_gpu is not False):
                if restart_gpu is False:
                    self.ui.say(
                        "GPU off · the surgeon can review saved results and inspect local weights. "
                        "Surgeon requests may still use your subscription or incur API charges."
                    )
                elif automatic and (not state.get("plan") or state["status"] == "Needs evidence"):
                    self.ui.say(
                        "Automatic research · the surgeon can interview, inspect weights, mask activations "
                        "and test reversible weight changes in GPU memory across multiple rounds.\n"
                        "The quote estimates the first stage. The live GPU budget covers the entire rental. "
                        "F3 changes the total. Use /pause to stop. Saving edits requires separate approval."
                    )
                if not state.get("plan"):
                    self.ui.say(
                        "Checking local model files and downloading any missing weights for inspection. "
                        "No rental is active."
                    )
                    workflow.prepare_inputs(
                        self.session, state, token, self.choose_planning_split,
                        on_download=self.update_download,
                    )
                    layers.bind(self.ui, self.session, state)
                    state["status"] = "Needs evidence"
                    save(self.session / "session.json", state)
                else:
                    hub.restore(state, token, on_download=self.update_download)
                if restart_gpu:
                    self.ui.say(
                        "The initial estimate includes startup, model upload and one comparison. "
                        "Work will resume automatically after the upload."
                    )
                    worker = self.staged_worker(state, "investigation", investigation.MINUTES_PER_COMPARISON)
                    if worker is None or self.ui.paused.is_set():
                        return
                    self.ui.say("GPU running · model upload complete. Resuming from the saved checkpoint.")
                completed = self.continue_session(state, automatic=automatic)
            if (
                (completed or (automatic and len(state["steps"]) > before))
                and state["status"] == "Edited"
                and not self.ui.paused.is_set()
            ):
                if not workflow.analysis(self.session, state):
                    self.ui.say(
                        "All approved edits saved and verified. The surgeon is writing the research summary."
                    )
                    workflow.findings(self.session, state, self.engine(state))
                self.show_summary(state)
                if not self.ui.paused.is_set():
                    self.offer_upload(state)

    def continue_session(self, state, *, automatic):
        path = self.session / "baselines.json"
        baseline = workflow.matching_baseline(read(path, []), state, state["goal"])
        if (
            automatic
            and not state.get("dataset")
            and not state.get("plan")
            and (not baseline or any("patient_answer" not in q for q in baseline["questions"]))
        ):
            self.patient_baseline(state, self.engine(state), state["goal"], automatic=True)
            baseline = workflow.matching_baseline(read(path, []), state, state["goal"])
        return self.consult(state, baseline, automatic=automatic)

    def discuss_findings(self, state):
        message = self.ui.ask("Ask the surgeon about the findings · Enter to return")
        if not message:
            return
        if len(message) > 4000:
            self.ui.say("Use up to 4,000 characters per message.")
            return
        response = self.engine(state).ask(
            'Discuss findings, uncertainties and next steps with the operator. Return {"reply":"..."}. '
            "This discussion does not authorize edits or further measurements.",
            dict(
                session=workflow.surgeon_context(state),
                investigations=investigation.evidence(
                    workflow.matching_rounds(read(self.session / "investigations.json", []), state)
                ),
                patient_baseline=workflow.matching_baseline(
                    read(self.session / "baselines.json", []), state, state["goal"]
                ),
                evaluation=workflow.grade_summary(self.session, state),
                message=message,
            ),
        )
        answer = investigation.text_field(response, "reply", 8000)
        state.setdefault("surgeon_chat", []).append(
            dict(message=message, reply=answer, proposed_goal=None)
        )
        save(self.session / "session.json", state)
        self.ui.say("Surgeon · " + answer, style=SURGEON)

    def request_more_evidence(self, state):
        state.setdefault("plan_revisions", []).append(
            dict(goal=state["goal"], plan=state["plan"], after_steps=len(state["steps"]))
        )
        workflow.save_plan(self.session, state, dict(state["plan"], edits=[]))
        if display := layers.tracker(self.ui):
            display.review_plan({})

    def consult(self, state, baseline, *, automatic=False):
        while not self.ui.paused.is_set():
            if state["status"] == "Needs evidence":
                if state.get("plan"):
                    self.ui.say("More evidence needed · " + state["plan"]["evidence"], style=SURGEON)
                self.investigate(state, self.engine(state), baseline, automatic=automatic)
                if state["status"] == "Needs evidence" or self.ui.paused.is_set():
                    return
            plan = state["plan"]
            remaining = plan["edits"][len(state["steps"]) :]
            source = workflow.replay_source(self.session, state)
            if not remaining:
                if source and state["status"] == "Comparing":
                    completed = len(workflow.replayed(self.session, state).get("cases", [])) // 2
                    minutes = max(
                        2, (len(source["results"]) - completed) * investigation.MINUTES_PER_COMPARISON
                    )
                    remote = self.staged_worker(state, "investigation", minutes)
                    return remote is not None and workflow.replay(
                        self.session, state, source, remote, self.ui
                    )
                self.ui.say(
                    "All planned edits are checkpointed. Use /publish checkpoint or /evaluate patient."
                )
                return

            running = self.worker is not None
            minutes = max(2, len(remaining))
            transfer = 0
            catalog = read(self.session / "inventory.json")
            files = hub.current_files(state)
            previews = weights.preview(files, catalog, remaining)
            self.ui.say(
                "Surgeon consultation · examination complete\n"
                f"Hypothesis · {plan['hypothesis']}\nFindings · {plan['evidence']}\n"
                f"Confidence · {plan.get('confidence', 'Unspecified')}\n"
                f"Risks · {plan.get('risks', 'Unassessed')}",
                style=SURGEON,
            )
            self.ui.say("Proposed checkpoint changes · positions and columns counted from zero")
            for i, (edit, (before, after)) in enumerate(zip(remaining, previews, strict=True), 1):
                self.ui.say(research.edit_operation(edit, i))
                self.ui.say(f"Reason · {edit['reason']}", style=SURGEON)
                self.ui.say(f"Sample preview · {before} → {after}")
            if source:
                minutes += len(source["results"]) * investigation.MINUTES_PER_COMPARISON
                self.ui.say(
                    f"Approval includes replaying {len(source['results'])} target/control pairs "
                    "on the edited patient for the research report. Upload requires a separate decision."
                )
            if running:
                state["mode"] = "Awaiting edit approval"
                save(self.session / "session.json", state)
                transfer = sum(files[catalog[e["tensor"]]["file"]].stat().st_size for e in remaining)
                if not self.additional_cost(state, minutes, transfer):
                    self.ui.paused.set()
                    return
            stop = "Pause session" if running else "Review later"
            approve = "Proceed with weight adjustments" if running else "Approve weight edits"
            if plan.get("experimental"):
                self.ui.say("Experimental edit · the candidate failed the normal validation threshold. "
                            "Review the measured improvements and regressions above before proceeding.",
                            style="class:pause")
                if source:
                    check = source["validation"]
                    for i, (grade, side) in enumerate(zip(check["grades"], check["order"], strict=True), 1):
                        if any(grade[k] not in ("tie", side) for k in ("target", "control")):
                            self.ui.say(f"Review pair {i} · {grade['reason']}", style=SURGEON)
                approve = "Approve experimental edits despite failed validation"
            self.ui.say(
                "Waiting for your approval · Press PgUp to review the proposed weight changes.",
                style="class:pause",
            )
            decision = self.pick(
                "Checkpoint changes",
                [
                    stop,
                    approve,
                    "Discuss findings with surgeon",
                    "Continue investigation",
                    "Reject edits",
                ],
            )
            if decision == stop:
                if running:
                    self.ui.paused.set()
                return
            if decision == "Discuss findings with surgeon":
                self.discuss_findings(state)
                continue
            if decision == "Continue investigation":
                self.request_more_evidence(state)
                continue
            if decision == "Reject edits":
                state.setdefault("rejected_plans", []).append(
                    dict(
                        goal=state["goal"],
                        checkpoint=workflow.checkpoint_identity(state),
                        edits=remaining,
                    )
                )
                workflow.save_plan(self.session, state, dict(plan, edits=[]))
                if display := layers.tracker(self.ui):
                    display.exclude(remaining)
                    display.review_plan({})
                workflow.audit_report(self.session, state)
                self.ui.say(
                    "Remaining edits rejected. Use /investigate or /chat with surgeon to continue."
                )
                return
            if decision != approve or self.ui.paused.is_set():
                return
            mode = "surgery with replay" if source else "surgery"
            remote = self.staged_worker(state, mode, minutes, transfer)
            if remote is None:
                return
            try:
                workflow.edit_staged(
                    self.session, state, remote, self.ui.paused.is_set, replay=bool(source)
                )
                if state["status"] == "Comparing" and not self.ui.paused.is_set():
                    workflow.replay(self.session, state, source, remote, self.ui)
            finally:
                workflow.audit_report(self.session, state)
            self.ui.say(f"{state['status']} · audit at {self.session / 'report.md'}")
            if state["status"] != "Edited" or self.ui.paused.is_set():
                return
            if automatic:
                return True
            workflow.findings(self.session, state, self.engine(state))
            self.show_summary(state)
            if not self.follow_up(state):
                return
            baseline = None

    def chat_with_surgeon(self):
        if not self.session:
            self.select_session()
        with self.locked_state() as state:
            if state.get("lease"):
                raise ValueError("Finish or recover the current rental before continuing surgeon chat.")
            engine = self.engine(state)
            self.ui.say(
                f"Chat with {state['surgeon']['model']} about {state['name']}. Enter on an empty line to finish."
            )
            history = state.setdefault("surgeon_chat", [])
            if history:
                self.ui.say("Last surgeon reply · " + history[-1]["reply"], style=SURGEON)
            while message := self.ui.ask(
                "Message your surgeon · /pivot <new direction> to preview a plan"
            ):
                if len(message) > 4000:
                    self.ui.say("Use up to 4,000 characters per message.")
                    continue
                command, _, direction = message.partition(" ")
                if menu_label(command) == "/pivot":
                    if direction.strip():
                        self.preview_pivot(state, engine, direction.strip())
                    else:
                        self.ui.say("Type /pivot followed by the direction you want to explore.")
                    continue
                self.ui.say(f"Asking {state['surgeon']['model']}…")
                answer = engine.ask(
                    "Discuss this surgery with the operator. Explain the recorded evidence and missing "
                    "measurements. Reply as JSON with reply (text) and proposed_goal (null unless the "
                    "operator requests a change of direction, then a self-contained revised goal). "
                    "You are advising only. No edits or measurements have occurred through this chat.",
                    dict(
                        session=workflow.surgeon_context(state),
                        planning_examples=state.get("training"),
                        patient_baseline=workflow.matching_baseline(
                            read(self.session / "baselines.json", []), state, state["goal"]
                        ),
                        investigations=investigation.evidence(workflow.matching_rounds(
                            read(self.session / "investigations.json", []), state
                        )),
                        message=message,
                    ),
                )
                if (
                    not isinstance(answer, dict)
                    or not isinstance(answer.get("reply"), str)
                    or not answer["reply"].strip()
                ):
                    raise ValueError("The surgeon returned an empty or invalid reply.")
                direction = answer.get("proposed_goal")
                if direction is not None and not isinstance(direction, str):
                    raise ValueError("The surgeon returned an invalid proposed goal.")
                history.append(dict(message=message, reply=answer["reply"], proposed_goal=direction))
                save(self.session / "session.json", state)
                self.ui.say(answer["reply"], style=SURGEON)
                if direction and direction.strip():
                    self.ui.say("Proposed goal · " + direction, style=SURGEON)
                    if (
                        self.pick("Change direction?", ["Continue chat", "Preview revised plan"])
                        == "Preview revised plan"
                    ):
                        self.preview_pivot(state, engine, direction)

    def preview_pivot(self, state, engine, direction):
        # A revised goal can require a live interview of its own.
        with self.rental_scope(state):
            self.review_pivot(state, engine, direction)

    def review_pivot(self, state, engine, direction):
        self.ui.say("Preparing a revised plan against the current checkpoint…")
        proposal = workflow.propose(
            self.session,
            state,
            engine,
            credentials()["HF_TOKEN"],
            choose_split=self.choose_planning_split,
            revised_goal=direction,
            baseline=self.patient_baseline,
            on_download=self.update_download,
        )
        self.ui.say(f"Revised goal · {direction}", style=SURGEON)
        self.ui.say(f"Proposed remaining edits · {len(proposal['edits'])}")
        self.ui.say(json.dumps(proposal, indent=2), style=SURGEON)
        if (
            self.pick("Replace the remaining plan?", ["Keep current plan", "Adopt revised plan"])
            == "Adopt revised plan"
        ):
            workflow.save_plan(self.session, state, proposal, revised_goal=direction)
            layers.bind(self.ui, self.session, state)
            workflow.audit_report(self.session, state)
            if self.worker:
                baseline = workflow.matching_baseline(
                    read(self.session / "baselines.json", []), state, direction
                )
                self.consult(state, baseline)
            else:
                self.ui.say("Revised plan saved. Use /run surgery when ready.")

    def publish(self):
        with self.locked_state() as state:
            if not state["steps"]:
                raise ValueError("No edited checkpoint to publish")
            if state.get("lease"):
                raise ValueError("Finish or recover the current rental before publishing.")
            workflow.audit_report(self.session, state)
            self.show_summary(state)
            self.offer_upload(state)

    def show_summary(self, state):
        workflow.research_summary(self.session, state, say=self.ui.say)
        self.ui.say(
            f"Visual report · {self.session / 'research.html'}\nFull audit · {self.session / 'report.md'}"
        )

    def open_paper(self):
        if not self.session:
            raise ValueError("Select a session first.")
        paper = self.session / "research.html"
        if not paper.exists():
            raise ValueError("Use /report to generate the research paper first.")
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            self.ui.say(f"Open this local file on a desktop · {paper}")
            return
        try:
            subprocess.Popen(
                ["xdg-open", paper.resolve().as_uri()],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            self.ui.say(f"Open this local file in a browser · {paper}")

    def offer_upload(self, state):
        self.ui.say(
            f"Publish the patient with {len(state['steps'])} edits to private Hugging Face "
            f"repository {state['output']}? Enter keeps the checkpoint local."
        )
        answer = ""
        while not self.ui.paused.is_set():
            answer = self.ui.ask("Type UPLOAD to publish · OPEN for research paper · Enter keeps local")
            if answer.lower() != "open":
                break
            self.open_paper()
        if self.ui.paused.is_set() or answer != "UPLOAD":
            self.ui.say("Checkpoint kept locally. Use /publish checkpoint when ready.")
            return
        token = credentials()["HF_TOKEN"]
        if not token:
            raise ValueError("Configure a Hugging Face write token, then use /publish checkpoint.")
        hub.restore(state, token, on_download=self.update_download)
        workflow.upload(self.session, state, token)
        workflow.audit_report(self.session, state)
        self.ui.say("Published revision " + state["published_revision"])

    def compare_staged(self, state):
        if not state["steps"]:
            raise ValueError("Save a checkpoint edit before comparing patients.")
        original = {name: Path(path) for name, path in state["files"].items()}
        size = sum(path.stat().st_size for path in original.values())
        memory, disk = cloud.comparison_requirements(size)
        self.ui.say(f"{state['patient']} · original and checkpoint after {len(state['steps'])} edits\n"
                    f"Two models on one GPU · estimated minimum {memory} GB VRAM and {disk} GiB disk.")
        if self.worker is not None:
            quote = self.quote or {}
            if quote.get("gpu_gb", 0) < memory or quote.get("storage_gib", 0) < disk:
                self.ui.say("This rental lacks confirmed capacity for both models. "
                            "Use /compare patients after ending the rental for a new quote.",
                            style="class:pause")
                return
        remote = self.staged_worker(state, "comparison", 15, 0 if self.original_staged else size)
        if remote is None:
            return
        previous = state["mode"]
        state["mode"] = "Comparing patients"
        save(self.session / "session.json", state)
        try:
            if not self.original_staged:
                self.ui.say("Transferring the original checkpoint to the GPU…")
                remote.stage(original, "original")
                self.original_staged = True
            if self.ui.paused.is_set():
                return
            self.ui.say("Loading both patients on the GPU…")
            with remote.comparison() as chat:
                self.ui.say("Original on the left · Edited on the right · same prompt, separate histories. "
                            "Use /reset for a fresh comparison. Enter on an empty line ends chat.")
                while not self.ui.paused.is_set():
                    msg = self.ui.ask("Original │ Edited · /reset · Enter to finish")
                    if not msg or self.ui.paused.is_set():
                        break
                    if msg.casefold() == "/reset":
                        chat.reset()
                        self.ui.say("Both histories cleared. The next prompt starts a fresh comparison.")
                        continue
                    if len(msg) > 12000:
                        self.ui.say("Use up to 12,000 characters per prompt.", style="class:pause")
                        continue
                    self.ui.say("You · " + msg)
                    self.ui.show_pair("", "")
                    left = right = ""
                    try:
                        left, right, complete = chat.ask(msg, self.ui.show_pair)
                    finally:
                        self.ui.show_pair(left, right, finished=True)
                    if not complete:
                        self.ui.say("Incomplete pair · this turn was omitted from both chat histories.",
                                    style="class:pause")
                    else:
                        self.ui.say("Identical replies" if left == right else "Replies differ")
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            raise ValueError(f"Patient comparison stopped. {error}") from error
        finally:
            state["mode"] = previous
            save(self.session / "session.json", state)

    def evaluate(self, chat, *, compare=False):
        with self.locked_state() as state, self.rental_scope(state):
            if not state["steps"]:
                raise ValueError("Edit the patient before evaluating")
            if state.get("lease"):
                raise ValueError("Recover the existing rental first")
            keys = credentials()
            hub.restore(state, keys["HF_TOKEN"], on_download=self.update_download)
            if compare:
                self.compare_staged(state)
            elif chat:
                remote = self.staged_worker(state, "evaluation", 15)
                if remote is None:
                    return
                state["mode"] = "Patient chat"
                save(self.session / "session.json", state)
                with remote.conversation() as answer:
                    while not self.ui.paused.is_set():
                        msg = self.ui.ask("Patient message · Enter to finish")
                        if not msg or self.ui.paused.is_set():
                            break
                        self.ui.say(answer(msg), style=PATIENT)
            elif self.evaluate_staged(state) and self.follow_up(state):
                self.consult(state, None)

    def evaluate_staged(self, state):
        suite = workflow.cases(
            Path(self.ui.ask("Path to held-out JSONL")).expanduser(),
            state.get("training"),
            baselines=read(self.session / "baselines.json", []),
            investigations=read(self.session / "investigations.json", []),
            practice=study.used_prompts(self.session),
        )
        original = {name: Path(path) for name, path in state["files"].items()}
        size = sum(path.stat().st_size for path in original.values())
        if self.worker is not None and "gpu_gb" in self.quote:
            if (
                self.quote["gpu_gb"] < size / cloud.GIB * 1.35 + 2
                or self.quote["storage_gib"] < 35 + 2 * size / cloud.GIB
            ):
                self.ui.say(
                    "This GPU cannot fit the paired evaluation. Use /evaluate patient for a new quote."
                )
                return False
        remote = self.staged_worker(
            state, "evaluation", max(3, len(suite)), 0 if self.original_staged else size
        )
        if remote is None:
            return False
        state["mode"] = "Patient evaluation"
        save(self.session / "session.json", state)
        if not self.original_staged:
            remote.stage(original, "original")
            self.original_staged = True
        prompts = [case["prompt"] for case in suite]
        for side, folder in (("original", "original"), ("edited", "current")):
            if self.ui.paused.is_set():
                return False
            for case, answer in zip(suite, remote.answers(folder, prompts, trace=True), strict=True):
                case[side] = answer["answer"]
                if answer.get("layer_rms"):
                    case[side + "_layer_rms"] = answer["layer_rms"]
        save(self.session / "evaluation.json", dict(cases=suite, **workflow.checkpoint_identity(state)))
        if self.ui.paused.is_set():
            return False
        state["mode"] = "Surgeon review"
        save(self.session / "session.json", state)
        self.review(state)
        return True

    def follow_up(self, state):
        """Keep the same GPU through review. Every new edit list needs fresh approval."""
        while not self.ui.paused.is_set():
            findings = read(self.session / "findings.json", {})["analysis"]
            self.ui.say(
                f"Surgeon review · {findings['evidence']}\n"
                f"Generalization · {findings['generalization']}\n"
                f"Capabilities · {findings['capabilities']}\nSafety · {findings['safety']}",
                style=SURGEON,
            )
            choices = [
                "Finish review",
                "Discuss findings with surgeon",
                "Evaluate on this GPU",
                COMPARE,
                "Continue investigation",
                "Request weight adjustments",
            ]
            decision = self.pick("Checkpoint review", choices)
            if decision == "Finish review":
                return False
            if decision == "Discuss findings with surgeon":
                self.discuss_findings(state)
            elif decision == "Evaluate on this GPU":
                if not self.evaluate_staged(state):
                    return False
            elif decision == COMPARE:
                self.compare_staged(state)
            elif decision == "Continue investigation":
                self.request_more_evidence(state)
                return True
            elif decision == "Request weight adjustments":
                proposal = workflow.propose(
                    self.session,
                    state,
                    self.engine(state),
                    credentials()["HF_TOKEN"],
                    revised_goal=state["goal"],
                    on_download=self.update_download,
                )
                state.setdefault("plan_revisions", []).append(
                    dict(goal=state["goal"], plan=state["plan"], after_steps=len(state["steps"]))
                )
                workflow.save_plan(self.session, state, proposal)
                if display := layers.tracker(self.ui):
                    display.review_plan(proposal)
                return True
        return False

    def review(self, state):
        workflow.grade(self.session, state, self.engine(state), pause=self.ui.paused.is_set)
        if self.ui.paused.is_set():
            self.ui.say("Saved grades. Use /grade evaluation to finish.")
            return
        workflow.findings(self.session, state, self.engine(state))
        self.ui.say(f"Graded report · {self.session / 'report.md'}")

    def dispatch(self, text):
        cmd = menu_label(text).replace(" > ", " ").replace(" /", "/")
        if cmd in {"/", "/help"}:
            cmd = menu_label(self.pick("Commands", [entry for entry in MENU if entry != "/help"]))
        if cmd == "/surgeon":
            cmd = menu_label(
                self.pick(
                    "Surgeon",
                    ["/surgeon model", "/surgeon mode", "/subscriptions", "/chat with surgeon", "/investigate"],
                )
            )
        elif cmd == "/settings":
            cmd = menu_label(
                self.pick(
                    "Settings", ["/tool APIs", "/subscriptions", "/GPU budget", "/agent limit", "/research passes", "/desktop shortcut"]
                )
            )
        if cmd == "/start new surgery":
            self.start()
        elif cmd.startswith("/resume"):
            self.resume()
        elif cmd == "/delete session":
            self.delete_session()
        elif cmd == "/run surgery":
            self.run_surgery()
        elif cmd in {"/investigate", "/surgeon/investigate"}:
            if not self.session:
                self.select_session()
            self.run_surgery(investigation_only=True)
        elif cmd in {"/chat with surgeon", "/surgeon/chat with surgeon"}:
            self.chat_with_surgeon()
        elif cmd in {"/subscriptions", "/surgeon/subscriptions", "/settings/subscriptions"}:
            self.subscriptions()
        elif cmd in {"/tool apis", "/settings/tool apis"}:
            self.tool_apis()
        elif cmd == "/history":
            self.history()
        elif cmd == "/open research paper":
            self.open_paper()
        elif cmd in {"/budget", "/gpu budget", "/settings/gpu budget"}:
            self.budget_settings()
        elif cmd in {"/agent limit", "/settings/agent limit", "/settings agent limit"}:
            self.agent_settings()
        elif cmd in {"/research passes", "/settings/research passes"}:
            self.research_passes()
        elif cmd in {"/surgeon mode", "/surgeon/surgeon mode", "/surgeon/mode"}:
            self.surgeon_mode()
        elif cmd in {"/surgeon model", "/surgeon/surgeon model"}:
            selected = self.choose_surgeon()
            if self.session:
                with lock(self.session):
                    s = self.state()
                    if self.apply_surgeon(s, selected):
                        save(self.session / "session.json", s)
                    else:
                        self.ui.say(
                            "Saved surgeon preference for new sessions. This session retains its original surgeon."
                        )
        elif cmd == "/publish checkpoint":
            self.publish()
        elif cmd in ("/chat with patient", "/compare patients"):
            if not self.session or not self.state().get("steps"):
                self.session = self.pick_session("Choose an edited patient", edited_only=True)
                layers.bind(self.ui, self.session, self.state())
            if standby.marker(self.state().get("lease")):
                self.ui.say("Reconnect and choose Compare original and edited to reuse this rental.")
                self.resume_gpu(self.state())
                return
            compare = cmd == "/compare patients" or self.pick(
                "Patient chat", ["Edited patient only", COMPARE]
            ) == COMPARE
            self.evaluate(True, compare=compare)
        elif cmd == "/evaluate patient":
            self.evaluate(False)
        elif cmd == "/grade evaluation":
            with self.locked_state() as state:
                self.review(state)
        elif cmd == "/report":
            with self.locked_state() as state:
                stored = read(self.session / "findings.json", {})
                if state["steps"] and stored.get("identity") != workflow.evidence_identity(
                    self.session, state
                ):
                    workflow.findings(self.session, state, self.engine(state))
                workflow.audit_report(self.session, state)
                self.show_summary(state)
        elif cmd == "/recover gpu":
            with self.locked_state(allow_standby=True) as state:
                client = cloud.Lambda(credentials()["LAMBDA_API_KEY"])
                lease = state.get("lease")
                if lease and not lease.get("id") and not client.named(lease["name"]):
                    self.ui.say(
                        "Lambda lists no active instance with the saved launch name " + lease["name"]
                    )
                    if (
                        self.ui.ask(
                            "After checking the Lambda dashboard, type CLEAR to clear this unresolved launch"
                        )
                        != "CLEAR"
                    ):
                        return
                    if client.named(lease["name"]):
                        raise ValueError("The instance has appeared. Run recovery again.")
                    state.update(lease=None, gpu="Off")
                    save(self.session / "session.json", state)
                else:
                    cloud.close_lease(self.session, state, client)
                self.ui.say("No active rental recorded.")
        elif cmd == "/setup":
            self.setup()
        elif cmd in {"/desktop shortcut", "/settings/desktop shortcut"}:
            self.desktop_shortcut()
        elif cmd == "/updates":
            self.check_updates()
        elif cmd == "/update engine":
            from .engine_install import install

            self.ui.say(str(install(HOME)))
        else:
            self.ui.say("Unknown command. Type / to browse commands.")

    def check_updates(self, *, engine_only=False):
        checks = [updates.engine_status]
        if not engine_only:
            checks.insert(0, lambda: updates.harness_update(apply=False))
        for check in checks:
            try:
                self.ui.say(check())
            except Exception as exc:
                self.ui.say(f"Update check unavailable · {exc}")

    def loop(self, startup=None):
        self.ui.say(BLURB)
        if startup:
            self.ui.say(startup)
        for path in (HOME / "sessions").glob("*/session.json"):
            try:
                state = read(path, {})
                if hold := standby.marker(state.get("lease")):
                    self.ui.say(
                        f"{state['name']} · Paused GPU may still be billing. "
                        f"Shutdown scheduled for {standby.local_time(hold['until'])}. "
                        "Use /resume surgery session to reconnect or terminate.",
                        style="class:pause",
                    )
            except (OSError, ValueError, KeyError):
                continue
        time.sleep(2)
        self.ui.busy = True
        try:
            if not self.prefs.get("onboarded"):
                self.setup()
            self.offer_desktop_shortcut()
        except (ValueError, OSError) as exc:
            record_error(None, "setup", exc)
            self.ui.say(str(exc))
        finally:
            self.ui.busy = False
        self.ui.say("Start with /start new surgery or /resume surgery session.")
        threading.Thread(target=self.check_updates, kwargs={"engine_only": bool(startup)}, daemon=True).start()
        while True:
            command = self.ui.commands.get()
            if command.strip().lower() == "/quit":
                self.ui.stop()
                return
            if self.ui.closing.is_set():
                self.ui.stop()
                return
            self.ui.busy = True
            self.ui.paused.clear()
            previous = self.session
            try:
                self.dispatch(command)
            except InputCancelled:
                self.ui.say("Cancelled.")
            except Exception as exc:
                record_error(self.session, "workbench command", exc)
                self.ui.say(f"{type(exc).__name__} · {exc}", style="class:pause")
                if self.session and getattr(exc, "_opensurgery_logged", False):
                    self.ui.say("See /history for recent session errors.")
                if self.session and self.state().get("lease"):
                    self.ui.say(
                        "GPU billing may continue. Check Lambda. Use /resume surgery session to "
                        "check the rental or /recover GPU to request shutdown.", style="class:pause"
                    )
                elif self.session and self.session != previous:
                    self.ui.say(
                        "Session saved. Use /settings to check account access or /run surgery to retry."
                    )
            finally:
                self.ui.busy = False
                self.ui.app.invalidate()


def main(startup=None):
    parser = argparse.ArgumentParser(description=BLURB)
    parser.add_argument(
        "command", nargs="?", choices=["workbench", "demo", "login"], default="workbench"
    )
    args = parser.parse_args()
    os.umask(0o077)
    HOME.mkdir(mode=0o700, exist_ok=True)
    if args.command == "demo":
        from .demo import run

        print(run())
    elif args.command == "login":
        surgeon.login()
    elif not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("The workbench needs an interactive terminal. Use 'demo' for a noninteractive run.")
    else:
        ui = Terminal()
        workbench = Workbench(ui)
        worker = threading.Thread(target=workbench.loop, args=(startup,))
        worker.start()
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: ui.shutdown())
        try:
            ui.app.run()
        finally:
            ui.shutdown()
            worker.join()
