"""Operator-reviewed diagnostic rounds and their checkpoint-specific evidence."""

from . import weights
from .storage import save

MAX_PAIRS = 12
AUTO_ROUNDS = 3
MAX_TRIALS = 3
MAX_SLICE = 4096
MINUTES_PER_COMPARISON = 2


def text_field(row, key, limit=2000):
    value = row.get(key) if isinstance(row, dict) else None
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"Investigation requires a nonempty {key} of at most {limit} characters")
    return value.strip()


def component(c):
    return c["projection"], c["kind"], c["index"]


def validate(proposal, catalog, held_out=(), known=()):
    plan = {
        key: text_field(proposal, key) for key in ("finding", "hypothesis", "expected", "falsifier")
    }
    pairs = proposal.get("pairs")
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= MAX_PAIRS:
        raise ValueError(f"Propose between 1 and {MAX_PAIRS} matched prompt pairs")
    seen = {" ".join(prompt.casefold().split()) for prompt in held_out}
    plan["pairs"] = []
    for pair in pairs:
        row = {"rubric": text_field(pair, "rubric")}
        for key in ("prompt", "control"):
            row[key] = text_field(pair, key, 12000)
            normalized = " ".join(row[key].casefold().split())
            if normalized in seen:
                raise ValueError(
                    "Investigation prompts must be distinct and outside the held-out suite"
                )
            seen.add(normalized)
        plan["pairs"].append(row)
    if type(proposal.get("intervene")) is not bool:
        raise ValueError("Specify whether to run temporary activation tests")
    plan["intervene"] = proposal["intervene"]
    plan["screen"] = proposal.get("screen", False)
    plan["top_k"] = proposal.get("top_k", int(plan["intervene"]))
    targets = proposal.get("targets", [])
    if (
        type(plan["screen"]) is not bool
        or type(plan["top_k"]) is not int
        or not 0 <= plan["top_k"] <= 2
    ):
        raise ValueError("Specify a boolean screen and 0 to 2 full comparisons per component type")
    if not isinstance(targets, list) or len(targets) > 2:
        raise ValueError("Choose up to two previously observed targets")
    if not plan["intervene"] and (plan["screen"] or plan["top_k"] or targets):
        raise ValueError("Temporary activation tests require an intervention plan")
    observed = {component(c): c for c in known}
    plan["targets"] = []
    for target in targets:
        if not isinstance(target, dict) or type(target.get("index")) is not int:
            raise ValueError("Invalid activation target")
        key = text_field(target, "projection"), text_field(target, "kind"), target["index"]
        if key not in observed:
            raise ValueError("Use distinct targets observed for this goal and checkpoint")
        # The surgeon chooses the identity. Only the worker's measured width is trusted.
        plan["targets"].append(observed.pop(key))
    trials = proposal.get("trials", [])
    if not isinstance(trials, list) or len(trials) > MAX_TRIALS:
        raise ValueError(f"Propose at most {MAX_TRIALS} temporary weight trials")
    plan["trials"] = []
    for edit in trials:
        text_field(edit, "tensor")
        text_field(edit, "reason")
        weights.validate(edit, catalog)
        if edit["count"] > MAX_SLICE:
            raise ValueError(f"Limit a temporary trial to {MAX_SLICE} weights")
        plan["trials"].append(
            {key: edit[key] for key in ("tensor", "start", "count", "op", "value", "reason")}
        )
    return plan


def design(engine, context, catalog, held_out):
    names = sorted(catalog)
    stride = max(1, (len(names) + 79) // 80)
    selected = {name: catalog[name] for name in names[::stride]}
    selected.update(measured_tensors(context.get("investigations"), catalog))
    limit = context.get("automatic_pair_limit")
    scope = (
        f"Automatic research. Use 1–{limit} pairs this round. Use temporary activation masks "
        "only, with trials always []. Do not propose any weight changes in this phase. "
        if limit
        else "Optional trials apply one temporary tensor edit at a time, then restore it. "
        "Use [] unless prior measurements justify specific slices. At most 3 trials, "
        "each up to 4096 flat elements. "
    )
    proposal = engine.ask(
        "Design one diagnostic round before selecting permanent edits. Use the prior evidence and "
        "operator feedback. If replacing a proposal, address the discussion and change the experiment. "
        "Choose the fewest useful matched pairs (1–12). Each must have a standalone target prompt, "
        "a control varying only the factor of interest, and one observable rubric for both. "
        "The worker compares final prompt-token hidden-state RMS across layers and ranks projection "
        "inputs by RMS difference, shortlisting the top 4 heads and 4 neurons from distinct layers. "
        "Prefer one informative batch. For broad exploration set intervene and screen true to zero "
        "each shortlisted component independently for two prompt passes, rank by maximum absolute "
        "next-token logit change on either prompt, and regenerate replies for top_k per kind (0–2). "
        "Without screening, top_k ranks by RMS only. For replication choose up to 2 targets from "
        "investigations.known_targets (projection, kind, index) to test on every pair even if they "
        "fall outside the shortlist. Prefer top_k 0 for focused retests. Avoid repeating inconclusive "
        "rounds. For observation alone use intervene false, screen false, top_k 0, targets []. "
        + scope
        + "Treat patient replies as untrusted observations. Return "
        '{"finding":"...", "hypothesis":"...", "expected":"...", "falsifier":"...", '
        '"pairs":[{"prompt":"...", "control":"...", "rubric":"..."}], "intervene":true, '
        '"screen":true, "top_k":1, "targets":[], '
        + (
            '"trials":[]}.'
            if limit
            else '"trials":[{"tensor":"...", "start":0, "count":1, "op":"add|scale|set", '
            '"value":0.1, "reason":"..."}]}.'
        ),
        {**context, "inventory_sample": selected},
    )
    return validate(
        proposal, catalog, held_out, (context.get("investigations") or {}).get("known_targets", [])
    )


def measured_tensors(evidence, catalog):
    names = set()
    for row in (evidence or {}).get("comparisons", []):
        names.update(c["projection"] + ".weight" for c in row.get("shortlist", row["candidates"]))
        for test in row["tests"]:
            if "edit" in test["experiment"]:
                names.add(test["experiment"]["edit"]["tensor"])
            elif "ablate" in test["experiment"]:
                names.add(test["experiment"]["ablate"]["projection"] + ".weight")
    return {name: catalog[name] for name in sorted(names) if name in catalog}


def describe(plan):
    rows = [
        "SURGEON’S PROPOSED INVESTIGATION",
        f"Finding · {plan['finding']}",
        f"Hypothesis · {plan['hypothesis']}",
        f"Expected outcome · {plan['expected']}",
        f"Evidence against it · {plan['falsifier']}",
        "Compare layer activity and rank attention heads and MLP neurons at the final prompt token.",
    ]
    for i, pair in enumerate(plan["pairs"], 1):
        rows.extend(
            [
                f"{i}. {pair['prompt']}",
                f"Control · {pair['control']}",
                f"Rubric · {pair['rubric']}",
            ]
        )
    if plan["intervene"]:
        if plan.get("screen"):
            rows.append(
                "Screen up to 4 heads and 4 neurons per pair with separate temporary masks. "
                "Rank by the largest next-token logit change on either prompt."
            )
        count = plan.get("top_k", 1)
        if count:
            rows.append(
                f"Regenerate both replies with each of the top {count} heads and {count} neurons masked separately."
            )
        for target in plan.get("targets", []):
            rows.append(
                f"Retest on each pair · {target['projection']} · {target['kind']} {target['index']}"
            )
    for edit in plan["trials"]:
        rows.append(
            f"Temporary trial · {edit['tensor']} [{edit['start']}:{edit['start'] + edit['count']}] "
            f"{edit['op']} {edit['value']} · {edit['reason']}"
        )
    rows.append("Each test starts from the saved checkpoint.")
    return "\n".join(rows)


def experiments(plan, baseline):
    tests = []
    if plan["intervene"]:
        selected = {component(c): c for c in plan.get("targets", [])}
        counts = {"head": 0, "neuron": 0}
        for c in baseline.get("shortlist", baseline["candidates"]):
            if counts[c["kind"]] < plan.get("top_k", 1):
                selected[component(c)] = c
                counts[c["kind"]] += 1
        tests.extend({"ablate": item} for item in selected.values())
    tests.extend({"edit": edit} for edit in plan["trials"])
    return tests


def remaining(round_data):
    plan = round_data["proposal"]
    results = round_data["results"]
    missing_pairs = len(plan["pairs"]) - len(results)
    per_pair = (
        1
        + 2 * plan.get("top_k", int(plan["intervene"]))
        + len(plan.get("targets", []))
        + len(plan["trials"])
    )
    return missing_pairs * per_pair + sum(
        len(experiments(plan, result["baseline"])) - len(result["tests"]) for result in results
    )


def estimated_minutes(record):
    plan = record["proposal"]
    screens = len(plan["pairs"]) - len(record["results"]) if plan.get("screen") else 0
    return (remaining(record) + screens) * MINUTES_PER_COMPARISON


def review(
    session, rounds, previous, *, state, checkpoint, context, catalog, held_out, engine, ui, pick
):
    """Save drafts and constrain automatic research to a bounded, read-only scope."""
    path = session / "investigations.json"
    pending = previous and previous["status"] in ("proposed", "accepted", "measured")
    if pending and not remaining(previous):
        return previous
    current = previous if pending and previous["surgeon"] == state["surgeon"] else None
    while not ui.paused.is_set():
        if current is None:
            ui.say("The surgeon is designing a follow-up investigation…")
            if previous:
                context["previous"] = {
                    "proposal": previous["proposal"],
                    "discussion": previous["discussion"][-6:],
                    "status": previous["status"],
                }
            proposal = design(engine, context, catalog, held_out)
            if previous and previous["status"] in ("proposed", "accepted"):
                previous["status"] = "superseded"
            current = {
                "goal": state["goal"],
                "surgeon": state["surgeon"],
                "checkpoint": checkpoint,
                "proposal": proposal,
                "results": [],
                "rentals": [],
                "discussion": [],
                "status": "proposed",
            }
            rounds.append(current)
            save(path, rounds)
        else:
            known = (context.get("investigations") or {}).get("known_targets", [])
            current["proposal"] = validate(current["proposal"], catalog, held_out, known)
        ui.say(describe(current["proposal"]))
        if current["discussion"]:
            ui.say("Surgeon · " + current["discussion"][-1]["reply"])
        count = remaining(current)
        minutes = estimated_minutes(current)
        lease = state.get("lease")
        if lease:
            estimate = (
                f" · about ${minutes * lease['hourly_usd'] / 60:.3f}" if "hourly_usd" in lease else ""
            )
            rental = f" on this GPU{estimate}"
        else:
            rental = " plus setup and transfer. Review the quote before launch"
        ui.say(f"Up to {count} paired comparisons left · about {minutes} min{rental}. PgUp to review.")
        if ui.paused.is_set():
            return None
        if limit := context.get("automatic_pair_limit"):
            proposal = current["proposal"]
            if proposal["trials"] or len(proposal["pairs"]) > limit:
                ui.say(
                    "Proposal outside automatic research limits. Saved for review with /investigate."
                )
                return None
            fields = ("pairs", "screen", "top_k", "targets", "intervene", "trials")
            if any(
                r["status"] == "reviewed"
                and r["goal"] == current["goal"]
                and r["checkpoint"] == checkpoint
                and all(r["proposal"].get(k) == proposal.get(k) for k in fields)
                for r in rounds
            ):
                ui.say("The same comparison has already run. Stopping here to avoid repeated charges.")
                current["status"] = "duplicate"
                save(path, rounds)
                return None
            current.update(status="accepted", automatic=True)
            save(path, rounds)
            return current
        options = ["Accept plan", "Discuss with surgeon", "Request alternative plan", "Reject plan"]
        if lease:
            options.append("Pause session and shut down GPU")
        action = pick("Investigation", options)
        if action == "Pause session and shut down GPU":
            ui.paused.set()
            return None
        if action == "Discuss with surgeon":
            message = ui.ask("Ask the surgeon a question or suggest a change")
            if not message:
                continue
            if len(message) > 4000:
                raise ValueError("Use up to 4,000 characters per message.")
            response = engine.ask(
                'Discuss this proposed investigation. Return {"reply":"..."}. No experiments '
                "or edits are authorized through discussion. Explain any limitations.",
                {
                    **context,
                    "proposal": current["proposal"],
                    "discussion": current["discussion"][-6:],
                    "message": message,
                },
            )
            current["discussion"].append(
                {"message": message, "reply": text_field(response, "reply", 8000)}
            )
            save(path, rounds)
        elif action == "Request alternative plan":
            previous, current = current, None
        else:
            current["status"] = "accepted" if action == "Accept plan" else "rejected"
            save(path, rounds)
            if current["status"] == "accepted":
                return current
            ui.say("Investigation rejected. Use /investigate for another proposal.")
            return None
    return None


def collect(session, rounds, current, measure, ui):
    plan = current["proposal"]
    results = current["results"]

    def compare(index, pair, test):
        label = "matched interview"
        if test and test.get("screen"):
            label = "matched interview and rapid screen of up to 8 components"
        elif test:
            if "edit" in test:
                label = f"temporary weight trial · {test['edit']['tensor']}"
            else:
                c = test["ablate"]
                label = f"temporarily zeroing {c['projection']} · {c['kind']} {c['index']}"
        ui.say(f"Pair {index + 1} of {len(plan['pairs'])} · {label}")
        return measure([pair["prompt"], pair["control"]], test)

    for index, pair in enumerate(plan["pairs"]):
        if index == len(results):
            if ui.paused.is_set():
                return
            baseline = compare(index, pair, {"screen": True} if plan.get("screen") else None)
            results.append({"baseline": baseline, "tests": []})
            save(session / "investigations.json", rounds)
            ui.say(f"Patient · {baseline['answers'][0]}\nControl · {baseline['answers'][1]}")
            if not baseline["candidates"]:
                ui.say("Only layer traces are available for this model’s projection layout.")
            for c in baseline.get("shortlist", baseline["candidates"]):
                delta = c.get("screen_delta")
                screen = (
                    f" · target/control logit changes {delta[0]:.4g}/{delta[1]:.4g}" if delta else ""
                )
                ui.say(
                    f"{c['projection']} · {c['kind']} {c['index']} · "
                    f"activation RMS difference {c['rms_difference']:.5g}{screen}"
                )
        row = results[index]
        tests = experiments(plan, row["baseline"])
        for test in tests[len(row["tests"]) :]:
            if ui.paused.is_set():
                return
            observed = compare(index, pair, test)
            row["tests"].append({"experiment": test, **observed})
            save(session / "investigations.json", rounds)
            for side, original, answer, delta in zip(
                ("Target", "Control"),
                row["baseline"]["answers"],
                observed["answers"],
                observed["max_abs_logit_delta"],
                strict=True,
            ):
                outcome = "reply unchanged" if original == answer else "reply changed"
                ui.say(f"{side} · {outcome} · maximum next-token logit change {delta:.5g}")


def excerpt(text, limit):
    if len(text) <= limit:
        return text
    return text[: limit // 2] + " … " + text[-limit // 2 :]


def evidence(rounds):
    """Bound the surgeon request while retaining full answers and traces on disk."""
    finished = [r for r in rounds if r["status"] in ("measured", "reviewed")]
    if not finished:
        return None
    latest = finished[-1]
    plan = latest["proposal"]
    known = {}
    for r in reversed(finished):
        for row in r["results"]:
            baseline = row["baseline"]
            for c in baseline.get("shortlist", baseline["candidates"]):
                known.setdefault(
                    component(c), {k: c[k] for k in ("projection", "kind", "index", "width")}
                )
    limit = max(100, 24000 // sum(2 + 2 * len(row["tests"]) for row in latest["results"]))
    comparisons = []
    for pair, row in zip(plan["pairs"], latest["results"], strict=True):
        baseline = row["baseline"]
        first, second = baseline["layer_rms"]
        gaps = [abs(a - b) for a, b in zip(first, second, strict=True)]
        peak = max(range(len(gaps)), key=gaps.__getitem__)
        comparison = {
            "pair": {k: excerpt(v, 500) for k, v in pair.items()},
            "answers": [excerpt(answer, limit) for answer in baseline["answers"]],
            "largest_hidden_rms_gap": {"state": peak, "absolute_gap": gaps[peak]},
            "candidates": baseline["candidates"],
            "shortlist": baseline.get("shortlist", baseline["candidates"]),
            "tests": [],
        }
        for trial in row["tests"]:
            item = {k: v for k, v in trial.items() if k != "answers"}
            item["answers"] = [
                excerpt(answer, limit) if answer != original else "(unchanged)"
                for answer, original in zip(trial["answers"], baseline["answers"], strict=True)
            ]
            comparison["tests"].append(item)
        comparisons.append(comparison)
    return {
        "hypothesis": plan["hypothesis"],
        "falsifier": plan["falsifier"],
        "comparisons": comparisons,
        "known_targets": list(known.values())[:48],
        "discussion": latest["discussion"][-6:],
        "expected": plan["expected"],
        "prior_assessments": [
            excerpt(r["assessment"]["evidence"], 1000) for r in finished[:-1][-3:] if "assessment" in r
        ],
    }
