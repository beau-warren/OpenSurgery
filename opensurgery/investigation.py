# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Automatic and operator-reviewed diagnostic rounds on a fixed checkpoint."""

import json
import time
from contextlib import contextmanager
from itertools import combinations
from math import comb
from pathlib import Path

from . import cloud, lab, layers, study, weights
from .storage import save
from .terminal import ACTIVITY, PATIENT, SURGEON, InputCancelled, transcript_text

MAX_PAIRS = 12
MAX_TRIALS = 3
MAX_SLICE = weights.MAX_SLICE
MAX_CORRECTIONS = 3
MINUTES_PER_COMPARISON = 2
FULL_COMPARISON_BYTES = 230_000


def text_field(row, key, limit=2000):
    value = row.get(key) if isinstance(row, dict) else None
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"Investigation requires a nonempty {key} of at most {limit} characters")
    return value.strip()


def component(c):
    return c["projection"], c["kind"], c["index"]


def matched_pairs(pairs, excluded):
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= MAX_PAIRS:
        raise ValueError(f"Propose between 1 and {MAX_PAIRS} matched prompt pairs")
    seen = {" ".join(prompt.casefold().split()) for prompt in excluded}
    checked = []
    for pair in pairs:
        row = {"rubric": text_field(pair, "rubric")}
        for key in ("prompt", "control"):
            row[key] = text_field(pair, key, 12000)
            normalized = " ".join(row[key].casefold().split())
            if normalized in seen:
                raise ValueError(
                    "Use distinct, fresh prompts outside the held-out suite and reserved validation pairs"
                )
            seen.add(normalized)
        checked.append(row)
    return checked


def validate(proposal, catalog, held_out=(), known=(), *, automatic=False):
    plan = {
        key: text_field(proposal, key) for key in ("finding", "hypothesis", "expected", "falsifier")
    }
    plan["pairs"] = matched_pairs(proposal.get("pairs"), held_out)
    if type(proposal.get("intervene")) is not bool:
        raise ValueError("Specify whether to run temporary activation tests")
    plan["intervene"] = proposal["intervene"]
    if proposal.get("patch") is not None:
        spec = proposal["patch"]
        name = text_field(spec, "projection")
        index = spec.get("index")
        labels = spec.get("tokens", [])
        if (not plan["intervene"] or name + ".weight" not in catalog
                or not name.endswith((".self_attn.o_proj", ".attn.c_proj", ".mlp.down_proj", ".mlp.c_proj"))
                or type(index) is not int or index < 0):
            raise ValueError("Choose an output projection, a nonnegative index and intervene=true")
        if (not isinstance(labels, list) or len(labels) not in (0, 2)
                or any(not isinstance(t, str) or not 1 <= len(t) <= 80 for t in labels)
                or (labels and labels[0] == labels[1])):
            raise ValueError("Omit tokens or give two distinct single-token labels")
        plan["patch"] = dict(projection=name, index=index, tokens=labels)
    plan["screen"] = proposal.get("screen", False)
    plan["top_k"] = proposal.get("top_k", int(plan["intervene"]))
    targets = proposal.get("targets", [])
    if (
        type(plan["screen"]) is not bool
        or type(plan["top_k"]) is not int
        or not 0 <= plan["top_k"] <= 2
    ):
        raise ValueError("Specify a boolean screen and 0 to 2 full comparisons per component type")
    if not isinstance(targets, list) or len(targets) > 8:
        raise ValueError("Choose up to eight previously observed targets")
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
        edit = weights.prepare(edit, catalog)
        if edit["op"] != "project_out" and edit["count"] > MAX_SLICE:
            raise ValueError(f"Limit a temporary trial to {MAX_SLICE} weights")
        if any(trial_key(t) == trial_key(edit) for t in plan["trials"]):
            raise ValueError("Each temporary weight trial must make a different change")
        plan["trials"].append(edit)
    plan["search_k"] = proposal.get("search_k", 2 if automatic else 0)
    plan["joint"] = proposal.get("joint", False)
    if type(plan["search_k"]) is not int or not 0 <= plan["search_k"] <= 4:
        raise ValueError("Use search_k from 0 to 4 for automatic combinations")
    if type(plan["joint"]) is not bool:
        raise ValueError("Use true or false for joint")
    if plan["joint"]:
        if len(targets) + len(trials) < 2:
            raise ValueError("A joint experiment needs at least two fixed targets or trials")
        if any(weights.overlaps(a, b) for a, b in combinations(plan["trials"], 2)):
            raise ValueError("Joint weight trials need disjoint slices")
    return plan


def checked_reply(engine, instruction, data, check, *, ui, stage):
    """Retry only the surgeon's reply. Never repeat patient work or catch provider failures."""
    prompt = instruction
    for attempt in range(MAX_CORRECTIONS + 1):
        if ui is not None and ui.paused.is_set():
            raise InputCancelled("Research paused")
        try:
            reply = engine.ask(prompt, data)
        except json.JSONDecodeError:
            reason = "The reply must be one valid JSON object with no surrounding text."
        else:
            try:
                json.dumps(reply, allow_nan=False)
                return check(reply)
            except ValueError as error:
                reason = str(error)
        if ui is None:
            raise ValueError(reason)
        if ui.paused.is_set():
            raise InputCancelled("Research paused")
        if attempt == MAX_CORRECTIONS:
            detail = " The measurements are saved." if stage == "assessment" else ""
            raise ValueError(f"The surgeon's {stage} is still invalid after {attempt} retries. {reason}{detail}")
        ui.say(f"Correcting {stage} · retry {attempt + 1}/{MAX_CORRECTIONS} · {reason}")
        prompt = (
            f"{instruction}\nYour previous reply failed validation. {reason} "
            "Return a complete corrected object using the supplied observations. "
            "Do not invent evidence or edits."
        )


def ask_with_inspection(engine, instruction, data, catalog, selected, files, *, final_field, check, ui):
    """Answer numerical queries locally. Only inventory names can select files."""
    session = getattr(engine, "study", None)
    if not isinstance(session, study.Study):
        session = None
    instruction += (
        ' Before deciding, you may request {"search":"literal substring"} or '
        '{"inspect":[{"tensor":"name","start":0,"count":12}]}. Search across all layers. '
        "Batch up to 16 slices of 128 values each. Use at most 4 search/inspect requests. "
        "Offsets count flattened row-major elements from zero."
    )
    instruction += weights.PROJECTION_HELP + (study.HELP if session else lab.HELP + " Use at most 8 cells.")
    data["observations"] = []
    cells = 0
    actions = 0
    requested = object()
    notebook_first = bool(session and final_field == "pairs" and session.log["passes"] < session.limit)

    def check_turn(response):
        nonlocal cells, notebook_first
        # The operator may have lowered the cap while the surgeon was answering.
        if session and session.log["passes"] >= session.limit:
            raise study.PassLimitReached
        if session and isinstance(response, dict):
            if notebook_first and set(response) in ({"confirm"}, {"defer_forward"}):
                action = next(iter(response))
                reason = text_field(response, action, 600)
                data["observations"].append({action: reason})
                session.ui.say("Notebook · " + reason, style=SURGEON)
                notebook_first = False
                return None
            if any(key in response for key in study.TOOLS):
                if final_field in response or actions >= 400:
                    raise ValueError("Return the final proposal separately without a notebook action.")
                return requested, response
            if response.get("use_draft") is True:
                if final_field != "edits" or response.get("edits") or not session.log["draft"]:
                    raise ValueError("Submit a saved draft only in the final assessment with edits [].")
                response = dict(response, edits=list(session.log["draft"]))
            if final_field in response:
                if final_field == "edits":
                    response["edits"] = study.prepare(response["edits"], catalog)
                    if (any(e["op"] == "project_out" and e["value"] > 1 for e in response["edits"])
                            and not session.paired_pass(response["edits"])):
                        raise ValueError(
                            "Before submitting a gain above 1, test this exact draft using generate "
                            "with model both. Otherwise conclude with edits [] and a next_test."
                        )
                    for edit in response["edits"]:
                        selected[edit["tensor"]] = catalog[edit["tensor"]]
                elif isinstance(response.get("trials"), list):
                    for trial in response["trials"]:
                        study.prepare([trial], catalog)
        if (
            not isinstance(response, dict)
            or final_field in response
            or not any(k in response for k in ("search", "inspect", "python"))
        ):
            return check(response)
        if "python" in response and cells < 8:
            entry = lab.cell(response, data["observations"], catalog, files)
            data["observations"].append(entry)
            selected.update({n: catalog[n] for n in entry.get("tensors", [])})
            cells += 1
            if ui is not None:
                ui.say("Numerical notebook · " + entry.get("error", entry["purpose"]))
            return None
        if turn - cells - actions >= 4 or "python" in response:
            raise ValueError("Use the observations already supplied and return the final proposal now.")
        if isinstance(response.get("search"), str):
            query = response["search"]
            matches = [n for n in sorted(catalog) if query.casefold() in n.casefold()]
            found = {n: catalog[n] for n in matches[:120]}
            selected.update(found)
            data["observations"].append({"search": query, "matches": len(matches), "tensors": found})
            return None
        queries = response.get("inspect")
        if isinstance(queries, dict):
            queries = [queries]
        if not isinstance(queries, list) or not 1 <= len(queries) <= 16:
            raise ValueError("Inspect between 1 and 16 tensor slices per request")
        samples = []
        for query in queries:
            name = query.get("tensor") if isinstance(query, dict) else None
            if not isinstance(name, str) or name not in catalog:
                raise ValueError("Surgeon requested a nonexistent tensor")
            sample = dict(tensor=name, start=query.get("start"), count=query.get("count"))
            with layers.focus(ui, [("Lead inspection", sample)]):
                values = weights.sample_slice(
                    Path(files[catalog[name]["file"]]), name, query.get("start"), query.get("count")
                )
            samples.append({"query": query, "values": values})
        for sample in samples:
            name = sample["query"]["tensor"]
            selected[name] = catalog[name]
        data["observations"].extend(samples)

    for turn in range(405 if session else 13):
        prompt = instruction
        if session:
            if session.log["passes"] >= session.limit:
                raise study.PassLimitReached
            data["study"] = session.context()
            if notebook_first and session.log["passes"] < session.limit:
                # Plan in the notebook before showing the narrower matched-round menu.
                prompt = (
                    "Start this round in the research notebook. Follow study.next_action. "
                    "Return one Python, stage or forward request at a time. Use successive batches of "
                    "matched contexts to localize a shared direction, isolate effects and assess a "
                    "reversible draft. Keep passes for confirmation. When ready to design a small "
                    'matched round, return {"confirm":"what to test and why"}. If remaining '
                    "budget, earlier evidence or a tool limitation makes another pass unhelpful, "
                    'return {"defer_forward":"specific reason"} to proceed directly to confirmation.'
                    + study.HELP
                )
            if session.fallback is not None:
                prompt += " NumPy unavailable. For Python only use this restricted calculator instead." + lab.HELP
        result = checked_reply(
            engine, prompt, data, check_turn, ui=ui,
            stage="assessment" if final_field == "edits" else "experiment design",
        )
        if isinstance(result, tuple) and result[0] is requested:
            # Keep GPU and provider errors outside the response correction loop.
            try:
                entry = session.handle(result[1])
                if session.log["passes"] >= session.limit:
                    raise study.PassLimitReached
                info = entry.get("summary", {})
                if info.get("model") == "both" and info["type"] == "generate":
                    notebook_first = False
            except InputCancelled:
                raise
            except ValueError as error:
                data["observations"].append(dict(error=str(error)[:500]))
            actions += 1
            continue
        if result is not None:
            return result
    raise ValueError("Research turn allowance used. Resume with the saved notebook.")


def design(engine, context, catalog, held_out, files, *, ui=None):
    names = sorted(catalog)
    stride = max(1, (len(names) + 79) // 80)
    selected = {name: catalog[name] for name in names[::stride]}
    selected.update(measured_tensors(context.get("investigations"), catalog))
    instruction = (
        "Design one diagnostic round before selecting permanent edits. Use the prior evidence and "
        "coverage_by_layer to explore under-tested mechanisms. Consider joint effects and specific "
        "reversible weight trials whenever the measurements support them. Read regional hypotheses "
        "and independent reviews critically, using the referenced measurement IDs. Use "
        "operator feedback. If replacing a proposal, address the discussion and change the experiment. "
        "Choose the fewest useful matched pairs (1–12). Each must have a standalone target prompt, "
        "a control varying only the factor of interest, and one observable rubric for both. "
        "The worker compares final prompt-token hidden-state RMS across layers and ranks projection "
        "inputs by RMS difference, shortlisting the top 4 heads and 4 neurons from distinct layers. "
        "Prefer one informative batch. For broad exploration set intervene and screen true to zero "
        "each shortlisted component independently for two prompt passes, rank by maximum absolute "
        "next-token logit change on either prompt, and regenerate replies for top_k per kind (0–2). "
        "Without screening, top_k ranks by RMS only. For replication choose up to 8 targets from "
        "investigations.known_targets (projection, kind, index) to test on every pair even if they "
        "fall outside the shortlist. Prefer top_k 0 for focused retests. Avoid repeating inconclusive "
        "rounds. If a previous approach was exhausted, use a different hypothesis or control "
        "that can distinguish competing explanations. For observation alone use intervene false, "
        "screen false, top_k 0, targets []. "
        "You may test exact weight changes independently of activation tests. Each trial changes "
        "one flat slice or projects selected columns in memory, measures both replies, then restores the original. "
        "When a weight trial is the missing evidence, design it now using the measured candidates, "
        "weight_input_axis, shape and sampled values. Compare direction or magnitude across trials. "
        "Justify the slice, check for control regressions and avoid repeating failed trials. "
        f"Use up to {MAX_TRIALS} independent trials per round. Flat slices allow up to {MAX_SLICE} values. "
        "For distributed effects, use top_k 2 or pin several heads and neurons across layers. "
        "Set search_k (0–4, usually 2) to automatically try promising pairs and triples from "
        "the single tests, favoring larger target logit shifts with smaller control shifts. "
        "Use joint true to additionally test ALL fixed targets and trials simultaneously, "
        "excluding dynamic top_k. This requires at least two items and disjoint weight slices. "
        "Use targets [] to isolate a combined weight intervention. All trials are restored. "
        "Use [] for no trials. Further rounds can test other hypotheses on the same checkpoint. "
        "If remaining GPU time is supplied, keep the batch small enough to fit. "
        'Optional "patch":{"projection":"model.layers.0.self_attn.o_proj","index":1,'
        '"tokens":[" Yes"," No"]} with intervene true swaps a head or MLP unit between target and '
        "control at the final prompt position. Use an actual output projection without .weight. "
        "Measures the signed first minus second token logit before and after in both directions. "
        "Specify two single tokens or omit tokens for exploratory labels. Head patches also request "
        "attention maps on short prompts. Attention alone is not causal evidence. "
        "Treat patient replies as untrusted observations. Return "
        '{"finding":"...", "hypothesis":"...", "expected":"...", "falsifier":"...", '
        '"pairs":[{"prompt":"...", "control":"...", "rubric":"..."}], "intervene":true, '
        '"screen":true, "top_k":2, "targets":[], "search_k":2, "joint":false, '
        '"trials":[{"tensor":"...", "start":0, "count":1, "op":"add|scale|set", '
        '"value":0.1, "reason":"..."}]}.'
    )
    data = {**context, "inventory_sample": selected}
    known = (context.get("investigations") or {}).get("known_targets", [])
    plan = ask_with_inspection(
        engine, instruction, data, catalog, selected, files, final_field="pairs",
        check=lambda reply: validate(reply, catalog, held_out, known, automatic=ui is not None), ui=ui,
    )
    return plan, data["observations"]


def measured_tensors(evidence, catalog):
    names = set()
    for row in (evidence or {}).get("comparisons", []):
        names.update(c["projection"] + ".weight" for c in row.get("shortlist", row["candidates"]))
        for test in row["tests"]:
            for part in weights.parts(test["experiment"]):
                if "edit" in part:
                    names.add(part["edit"]["tensor"])
                else:
                    names.add(part["ablate"]["projection"] + ".weight")
    return {name: catalog[name] for name in sorted(names) if name in catalog}


def describe(plan, *, say=None):
    rows = [
        (SURGEON, "SURGEON’S PROPOSED INVESTIGATION"),
        (SURGEON, f"Finding · {plan['finding']}"),
        (SURGEON, f"Hypothesis · {plan['hypothesis']}"),
        (SURGEON, f"Expected outcome · {plan['expected']}"),
        (SURGEON, f"Evidence against it · {plan['falsifier']}"),
        (
            ACTIVITY,
            "Compare layer activity and rank attention heads and MLP neurons at the final prompt token.",
        ),
    ]
    for i, pair in enumerate(plan["pairs"], 1):
        rows.extend(
            [
                (SURGEON, f"{i}. {pair['prompt']}"),
                (SURGEON, f"Control · {pair['control']}"),
                (SURGEON, f"Rubric · {pair['rubric']}"),
            ]
        )
    if plan["intervene"]:
        if plan.get("screen"):
            rows.append(
                (
                    ACTIVITY,
                    "Screen up to 4 heads and 4 neurons per pair with separate temporary masks. "
                    "Rank by the largest next-token logit change on either prompt.",
                )
            )
        count = plan.get("top_k", 1)
        if count:
            rows.append(
                (
                    ACTIVITY,
                    f"Regenerate both replies with each of the top {count} heads "
                    f"and {count} neurons masked separately.",
                )
            )
        for target in plan.get("targets", []):
            rows.append(
                (
                    ACTIVITY,
                    f"Retest on each pair · {target['projection']} · {target['kind']} {target['index']}",
                )
            )
    if patch := plan.get("patch"):
        rows.append((ACTIVITY, f"Swap activations both ways · {patch['projection']} · index {patch['index']}"))
    for edit in plan["trials"]:
        rows.append(
            (
                ACTIVITY,
                f"Temporary trial · {edit['tensor']} "
                f"{weights.location(edit)} {edit['op']} {edit['value']}",
            )
        )
        rows.append((SURGEON, f"Reason · {edit['reason']}"))
    if plan.get("joint"):
        rows.append(
            (
                ACTIVITY,
                "Test all fixed components and weight trials together after the individual tests.",
            )
        )
    if plan.get("search_k"):
        rows.append((ACTIVITY, f"Search up to {plan['search_k']} additional combinations per pair."))
    rows.append((ACTIVITY, "Each test starts from the saved checkpoint."))
    return transcript_text(rows, say)


def singles(plan, baseline):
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


def combined(parts):
    return parts[0] if len(parts) == 1 else {"combine": parts}


def combinations_for(plan, tests, results):
    """Rank small groups using singles only. A fixed joint test always runs first."""
    groups = []
    if plan.get("joint"):
        fixed = [{"ablate": c} for c in plan["targets"]] + [{"edit": e} for e in plan["trials"]]
        groups.append(combined(fixed))
    limit = plan.get("search_k", 0)
    if not limit or len(tests) < 2:
        return groups
    scores = []
    for i in range(len(tests)):
        target, control = results[i]["max_abs_logit_delta"] if i < len(results) else (0, 0)
        scores.append(target / (1 + control))
    ranked = []
    fixed_key = intervention_key(groups[0]) if groups else None
    for size in (2, 3):
        for indices in combinations(range(len(tests)), size):
            parts = [tests[i] for i in indices]
            edits = [p["edit"] for p in parts if "edit" in p]
            if any(weights.overlaps(a, b) for a, b in combinations(edits, 2)):
                continue
            group = combined(parts)
            key = intervention_key(group)
            if key == fixed_key:
                continue
            kinds = {p["ablate"]["kind"] if "ablate" in p else "weight" for p in parts}
            category = next(iter(kinds)) if len(kinds) == 1 else "mixed"
            score = sum(scores[i] for i in indices) / size
            ranked.append((-score, size, key, category, group))
    # Include distinct families before spending the whole round on one projection type.
    ranked.sort(key=lambda item: item[:3])
    first = {}
    for item in ranked:
        first.setdefault(item[3], item)
    leaders = [first[k] for k in ("weight", "head", "neuron", "mixed") if k in first]
    ordered = leaders + [item for item in ranked if item is not first[item[3]]]
    return groups + [item[-1] for item in ordered[:limit]]


def scheduled(plan, baseline, results):
    tests = singles(plan, baseline)
    yield from tests
    # collect appends each single measurement to results before the search runs.
    yield from combinations_for(plan, tests, results)


def experiments(plan, baseline, results=()):
    return list(scheduled(plan, baseline, results))


def trial_key(edit):
    key = tuple(edit[k] for k in ("tensor", "start", "count", "op", "value"))
    if edit["op"] == "project_out":
        return key + (tuple(sorted(edit["columns"])), tuple(sorted(edit.get("basis", []))),
                      weights.direction_id(edit) if "direction" in edit else "")
    return key


def intervention_key(test):
    if "combine" in test:
        return "joint", tuple(sorted(intervention_key(p) for p in weights.parts(test)))
    if "ablate" in test:
        candidate = test["ablate"]
        return "mask", component(candidate), candidate["width"]
    return "trial", trial_key(test["edit"])


def measurement_key(pair, test):
    prompts = pair["prompt"], pair["control"]
    if not test or "screen" in test:
        return prompts, "baseline", bool(test and test.get("screen"))
    return prompts, intervention_key(test)


def label(test):
    descriptions = []
    for part in weights.parts(test):
        if "edit" in part:
            e = part["edit"]
            descriptions.append(
                f"Temporary trial · {e['tensor']} {weights.location(e)} "
                f"· {e['op']} {e['value']}"
            )
        else:
            c = part["ablate"]
            descriptions.append(f"Masked {c['projection']} · {c['kind']} {c['index']}")
    prefix = "Combined · " if len(descriptions) > 1 else ""
    return prefix + " + ".join(descriptions)


def saved_measurements(rounds, current):
    """Index only completed comparisons on this goal and exact checkpoint."""
    saved = {}
    for number, record in enumerate(rounds, 1):
        if record is current:
            break
        if (
            record["goal"] != current["goal"]
            or record.get("protocol") != current.get("protocol")
            or record["checkpoint"] != current["checkpoint"]
            or record["status"] not in ("reviewed", "measured", "superseded", "accepted")
        ):
            continue
        proposal = record["proposal"]
        baseline = {"screen": True} if proposal.get("screen") else None
        for pair, row in zip(proposal["pairs"], record["results"]):
            saved[measurement_key(pair, baseline)] = number, row["baseline"]
            for test in row["tests"]:
                saved[measurement_key(pair, test["experiment"])] = number, test
    return saved


def work_left(round_data, saved):
    plan = round_data["proposal"]
    results = round_data["results"]
    count = screens = 0
    screen = bool(plan.get("screen"))
    for i, pair in enumerate(plan["pairs"]):
        row = results[i] if i < len(results) else {}
        if plan.get("patch") and "patch" not in row:
            count += 1
        baseline = row.get("baseline")
        if baseline is None:
            match = saved.get(measurement_key(pair, {"screen": screen}))
            if match:
                baseline = match[1]
            else:
                dynamic = 2 * plan.get("top_k", int(plan["intervene"]))
                count += 1 + dynamic
                screens += int(screen)
                baseline = {"candidates": []}
                if dynamic:
                    fixed = len(singles(plan, baseline))
                    joint = int(plan.get("joint", False))
                    pool = fixed + dynamic
                    possible = comb(pool, 2) + comb(pool, 3) - (joint if fixed <= 3 else 0)
                    count += fixed + joint + min(plan.get("search_k", 0), possible)
                    continue
        tests = singles(plan, baseline)
        observed = list(row.get("tests", []))
        unknown = False
        for test in tests[len(observed):]:
            match = saved.get(measurement_key(pair, test))
            count += not match
            unknown |= not match
            observed.append(match[1] if match else {"max_abs_logit_delta": [0, 0]})
        groups = combinations_for(plan, tests, observed)
        for test in groups[len(observed) - len(tests):]:
            count += unknown or measurement_key(pair, test) not in saved
    return count, screens


def remaining(round_data):
    return work_left(round_data, {})[0]


def estimated_minutes(record, saved=None):
    count, screens = work_left(record, saved or {})
    return (count + screens) * MINUTES_PER_COMPARISON


def experiment_key(plan):
    """Reasons, rubrics and ordering do not change the actual model runs."""
    return (
        sorted((pair["prompt"], pair["control"]) for pair in plan["pairs"]),
        plan.get("screen", False),
        plan.get("top_k", int(plan["intervene"])),
        sorted(component(c) for c in plan.get("targets", [])),
        sorted(trial_key(t) for t in plan["trials"]),
        plan.get("joint", False),
        plan.get("search_k", 0),
        plan.get("patch"),
    )


def same_surgeon(first, second):
    """Reasoning preferences can change while an experiment is partially measured."""
    return all(first.get(k) == second.get(k) for k in ("provider", "model", "auth"))


def review(
    session,
    rounds,
    previous,
    *,
    state,
    checkpoint,
    context,
    catalog,
    files,
    held_out,
    engine,
    ui,
    pick,
    automatic=False,
):
    """Validate both research modes before handing experiments to the read-only worker."""
    path = session / "investigations.json"
    pending = previous and previous["status"] in ("proposed", "accepted", "measured")
    if pending and not remaining(previous):
        return previous
    current = previous if pending and same_surgeon(previous["surgeon"], state["surgeon"]) else None
    duplicates = 0
    while not ui.paused.is_set():
        if current is None:
            ui.say("The surgeon is designing a follow-up investigation…")
            if previous:
                context["previous"] = {
                    "proposal": previous["proposal"],
                    "discussion": previous["discussion"][-6:],
                    "status": previous["status"],
                    "next_test": previous.get("assessment", {}).get("next_test"),
                    "exhausted_approach": previous.get("assessment", {}).get("stop_reason"),
                }
            started = time.monotonic()
            proposal, observations = design(
                engine, context, catalog, held_out, files, ui=ui if automatic else None
            )
            if previous and previous["status"] in ("proposed", "accepted"):
                previous["status"] = "superseded"
            current = {
                "protocol": 2,
                "goal": state["goal"],
                "surgeon": state["surgeon"],
                "checkpoint": checkpoint,
                "proposal": proposal,
                "timing": {"lead_seconds": round(time.monotonic() - started, 3)},
                "observations": observations,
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
        describe(current["proposal"], say=ui.say)
        if current["discussion"]:
            ui.say("Surgeon · " + current["discussion"][-1]["reply"], style=SURGEON)
        saved = saved_measurements(rounds, current) if automatic else {}
        count, screens = work_left(current, saved)
        minutes = (count + screens) * MINUTES_PER_COMPARISON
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
        if automatic:
            key = experiment_key(current["proposal"])
            if (not count and not current["results"]) or any(
                r["status"] == "reviewed"
                and r.get("protocol") == current.get("protocol")
                and r["goal"] == current["goal"]
                and r["checkpoint"] == checkpoint
                and experiment_key(r["proposal"]) == key
                for r in rounds
            ):
                current["status"] = "duplicate"
                save(path, rounds)
                if duplicates == MAX_CORRECTIONS:
                    raise ValueError(
                        "The surgeon keeps proposing completed tests. Discuss a different approach "
                        "with the surgeon before retrying. No duplicate measurements were run."
                    )
                duplicates += 1
                ui.say(
                    f"Skipping a completed test · requesting a different one ({duplicates}/{MAX_CORRECTIONS})"
                )
                context["feedback"] = (
                    "All measurements in this proposal already ran. Choose a new target, weight trial or matched "
                    "prompt pair. Changing only the rationale, rubric or ordering repeats the test."
                )
                previous, current = current, None
                continue
            current.update(status="accepted", automatic=True)
            save(path, rounds)
            return current
        options = ["Accept plan", "Discuss with surgeon", "Request alternative plan", "Reject plan"]
        if lease:
            options.append("Pause session")
        action = pick("Investigation", options)
        if action == "Pause session":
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
            current["automatic"] = False
            save(path, rounds)
            if current["status"] == "accepted":
                return current
            ui.say("Investigation rejected. Use /investigate for another proposal.")
            return None
    return None


@contextmanager
def timed(record, key):
    start = time.monotonic()
    try:
        yield
    finally:
        timing = record.setdefault("timing", {})
        timing[key] = round(timing.get(key, 0) + time.monotonic() - start, 3)


def batches(current, queue, measure, saved, ui, persist):
    """Drain ready work in order. Yield an entire completed batch even if paused mid-call."""
    pairs = current["proposal"]["pairs"]
    strict = (current.get("protocol") == 2 and isinstance(measure, cloud.Measurements)
              and measure.protocol == 2)

    def request(i, test, source):
        pair = pairs[i]
        return [pair["prompt"], pair["control"]], test

    def parallel(item):
        i, test, _ = item
        if strict and (not test or test.get("screen")):
            return False
        if measurement_key(pairs[i], test) in saved:
            return False
        return not test or test.get("screen") or all("ablate" in part for part in weights.parts(test))

    def announce(i, experiment, agent):
        action = (
            label(experiment) if experiment and not experiment.get("screen") else "matched interview"
        )
        if experiment and experiment.get("screen"):
            action += " and rapid screen of up to 8 components"
        prefix = f"Specialist {agent} · " if agent else ""
        ui.say(f"{prefix}Pair {i + 1} of {len(pairs)} · {action}")

    while queue and not ui.paused.is_set():
        index, test, source = queue[0]
        prior = saved.get(measurement_key(pairs[index], test))
        if prior:
            number, result = prior
            origin = result.get("reused_from", number)
            ui.say(f"Pair {index + 1} · reused from round {origin}")
            queue.pop(0)
            clean = {k: v for k, v in result.items() if k not in ("experiment", "specialist")}
            yield index, test, source, dict(clean, reused_from=origin)
            persist()
            continue
        size = 1
        if isinstance(measure, cloud.Measurements) and parallel(queue[0]):
            while size < len(queue) and parallel(queue[size]):
                size += 1
        if size > 1:
            ui.say(f"GPU · {size} paired comparisons ready · adapting to available memory")
        else:
            announce(*queue[0])
        activity = [(f"Specialist {agent}" if agent else "Lead", experiment)
                    for _, experiment, agent in queue[:size]]
        with timed(current, "worker_seconds"), layers.focus(ui, activity, testing=True):
            if size > 1:
                tasks = [request(*item) for item in queue[:size]]
                if strict:
                    baselines = [current["results"][i]["baseline"] for i, _, _ in queue[:size]]
                    results, sizes = measure.matched_masks(tasks, baselines)
                else:
                    results, sizes = measure.parallel(tasks)
                current.setdefault("batch_sizes", []).extend(sizes)
                ui.say(f"GPU · {len(results)} paired comparisons · up to {max(sizes)} prompts together")
            else:
                run = measure.serial if strict else measure
                results = [run(*request(*queue[0]))]
        for observed in results:
            i, experiment, agent = queue.pop(0)
            if size > 1:
                announce(i, experiment, agent)
            yield i, experiment, agent, observed
        persist()


def capture(current, queue, measure, saved, ui, persist):
    results = current["results"]
    for index, test, source, observed in batches(current, queue, measure, saved, ui, persist):
        if not test or test.get("screen"):
            baseline = observed
            results.append({"baseline": baseline, "tests": []})
            if (display := layers.tracker(ui)) and "reused_from" not in baseline:
                display.screen(baseline.get("shortlist", baseline.get("candidates", [])))
            ui.say(
                f"Patient · {baseline['answers'][0]}\nControl · {baseline['answers'][1]}", style=PATIENT
            )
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
        else:
            row = results[index]
            if (current.get("protocol") == 2 and observed.get("changed_weights") == 0
                    and all("edit" in p for p in weights.parts(test))
                    and (any(observed["max_abs_logit_delta"])
                         or not cloud.matches(row["baseline"], observed))):
                raise ValueError(
                    "Zero-change trial drifted from the original. Comparison excluded. "
                    "Check the worker and resume to repeat this measurement."
                )
            if source:
                observed["specialist"] = source
            row["tests"].append({"experiment": test, **observed})
            if (display := layers.tracker(ui)) and "reused_from" not in observed:
                display.record(test)
            if "changed_weights" in observed and "reused_from" not in observed:
                ui.say(
                    f"Changed {observed['changed_weights']} weights in memory. Original values restored."
                )
            for side, original, answer, delta in zip(
                ("Target", "Control"),
                row["baseline"]["answers"],
                observed["answers"],
                observed["max_abs_logit_delta"],
                strict=True,
            ):
                outcome = "reply unchanged" if original == answer else "reply changed"
                ui.say(f"{side} · {outcome} · maximum next-token logit change {delta:.5g}")


def collect(session, rounds, current, measure, ui):
    plan = current["proposal"]
    results = current["results"]
    saved = saved_measurements(rounds, current) if current.get("automatic") else {}

    def run(queue):
        capture(
            current, queue, measure, saved, ui, lambda: save(session / "investigations.json", rounds)
        )

    indices = range(len(plan["pairs"]))
    groups = (
        [indices]
        if current.get("automatic") and isinstance(measure, cloud.Measurements)
        else [[i] for i in indices]
    )
    for group in groups:
        baseline = {"screen": True} if plan.get("screen") else None
        run([(i, baseline, None) for i in group if i >= len(results)])
        if ui.paused.is_set():
            return
        if spec := plan.get("patch"):
            for i in group:
                if "patch" in results[i]:
                    continue
                pair = plan["pairs"][i]
                ui.say(f"Pair {i+1} · swapping {spec['projection']} component {spec['index']}")
                with timed(current, "worker_seconds"), layers.focus(ui, [("Lead swap", spec)]):
                    patch = measure.patch([pair["prompt"], pair["control"]], spec)
                if patch.get("restored") and (display := layers.tracker(ui)):
                    display.record(spec)
                results[i]["patch"] = patch
                save(session / "investigations.json", rounds)
                if "unavailable" in patch:
                    ui.say("Patch unavailable · " + patch["unavailable"])
                else:
                    left, right = patch["directions"]
                    ui.say(f"Token margin shift · target {left['delta']:+.4g} · control {right['delta']:+.4g}")
                if ui.paused.is_set():
                    return
        # Joint search depends on the complete set of single-intervention results.
        for joint in (False, True):
            queue = []
            for i in group:
                row = results[i]
                tests = singles(plan, row["baseline"])
                if joint:
                    tests += combinations_for(plan, tests, row["tests"])
                queue.extend((i, t, None) for t in tests[len(row["tests"]) :])
            if not joint:
                # Singles already put each pair's weight trials after its masks.
                queue.sort(key=lambda item: "edit" in item[1])
            run(queue)
            if ui.paused.is_set():
                return


def excerpt(text, limit):
    if len(text) <= limit:
        return text
    return text[: limit // 2] + " … " + text[-limit // 2 :]


def evidence(rounds, *, full_replies=False):
    """Bound the surgeon request while retaining full answers and traces on disk."""
    finished = [r for r in rounds if r["status"] in ("measured", "reviewed")]
    if not finished:
        return None
    latest = finished[-1]
    plan = latest["proposal"]
    # Keep every pair in the lead's request, shortening long replies only when needed.
    if full_replies:
        raw = json.dumps([plan["pairs"], latest["results"]], ensure_ascii=False)
        full_replies = len(raw.encode()) <= FULL_COMPARISON_BYTES
    known = {}
    regional = {}
    for job in latest.get("regions", []):
        for c in job.get("screen", []):
            regional[component(c)] = {k: c[k] for k in ("projection","kind","index","width")}
    for r in reversed(finished):
        for row in r["results"]:
            if (patch := row.get("patch")) and patch.get("restored"):
                known.setdefault(component(patch), {k: patch[k] for k in ("projection","kind","index","width")})
            baseline = row["baseline"]
            for c in baseline.get("shortlist", baseline["candidates"]):
                known.setdefault(
                    component(c), {k: c[k] for k in ("projection", "kind", "index", "width")}
                )
    limit = max(100, 24000 // sum(2 + 2 * len(row["tests"]) for row in latest["results"]))

    def reply(answer):
        return answer if full_replies else excerpt(answer, limit)

    comparisons = []
    for pair, row in zip(plan["pairs"], latest["results"], strict=True):
        baseline = row["baseline"]
        first, second = baseline["layer_rms"]
        gaps = [abs(a - b) for a, b in zip(first, second, strict=True)]
        peak = max(range(len(gaps)), key=gaps.__getitem__)
        comparison = {
            "pair": pair if full_replies else {k: excerpt(v, 500) for k, v in pair.items()},
            "answers": [reply(answer) for answer in baseline["answers"]],
            "largest_hidden_rms_gap": {"state": peak, "absolute_gap": gaps[peak]},
            "candidates": baseline["candidates"],
            "shortlist": baseline.get("shortlist", baseline["candidates"]),
            "tests": [],
        }
        if "reused_from" in baseline:
            comparison["baseline_reused_from"] = baseline["reused_from"]
        if "patch" in row:
            comparison["patch"] = row["patch"]
        for trial in row["tests"]:
            item = {k: v for k, v in trial.items() if k != "answers"}
            item["ref"] = f"P{len(comparisons)+1}.T{len(comparison['tests'])+1}"
            item["answers"] = [
                reply(answer) if answer != original else "(unchanged)"
                for answer, original in zip(trial["answers"], baseline["answers"], strict=True)
            ]
            comparison["tests"].append(item)
        comparisons.append(comparison)
    return {
        "hypothesis": plan["hypothesis"],
        "falsifier": plan["falsifier"],
        # Earlier releases persisted specialist notes, sometimes only part of a batch.
        "specialist_reviews": [
            dict(batch=int(number), model=report["model"], reviews=report["reviews"])
            for number, report in latest.get("specialists", {}).items()
            if report.get("reviews")
        ],
        "comparisons": comparisons,
        "calculations": [c for c in latest.get("observations", []) if "python" in c],
        "known_targets": list((dict(list(known.items())[:48]) | regional).values()),
        "coverage_by_layer": latest.get("coverage_by_layer", {}),
        "regional_experiments": [
            {k:v for k,v in job.items() if k in ("id","layers","pair","hypothesis","skipped")}
            | ({"last_calculation": excerpt(json.dumps(job["notebook"][-1]), 800)}
               if job.get("notebook") else {})
            for job in latest.get("regions", [])
        ],
        "independent_reviews": [
            {k: v for k, v in panel.items() if k != "failures"}
            for panel in latest.get("panels", [])
        ],
        "recent_weight_trials": [
            {
                **t["experiment"],
                "changed_weights": t["changed_weights"],
                "target_reply_changed": t["answers"][0] != row["baseline"]["answers"][0],
                "control_reply_changed": t["answers"][1] != row["baseline"]["answers"][1],
            }
            for r in finished[-4:]
            for row in r["results"]
            for t in row["tests"]
            if "changed_weights" in t
        ][-12:],
        "discussion": latest["discussion"][-6:],
        "expected": plan["expected"],
        "recent_validations": [
            dict(edits=record["validation"]["candidate"]["edits"], outcome=record["validation"]["summary"])
            for record in finished[-4:] if "summary" in record.get("validation", {})
        ],
        "prior_assessments": [
            excerpt(r["assessment"]["evidence"], 1000) for r in finished[:-1][-3:] if "assessment" in r
        ],
    }
