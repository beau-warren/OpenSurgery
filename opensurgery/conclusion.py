# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Operator decisions at the end of an exploratory pass allowance."""

from . import investigation, study, validation, weights
from .storage import save


def packet(book, context):
    """Include the last measurement even if it has not yet been added to the lead's notes."""
    passes = []
    latest = {}
    for entry in book.log["entries"]:
        if "pass_number" not in entry:
            continue
        info = entry["summary"]
        latest = info
        passes.append(
            dict(
                number=entry["pass_number"],
                control=entry.get("control", False),
                purpose=investigation.excerpt(entry["purpose"], 230),
                **{
                    k: info[k]
                    for k in (
                        "type",
                        "model",
                        "n",
                        "changed_weights",
                        "changed_replies",
                        "paired_delta",
                        "paired_se",
                        "wins",
                        "regressions",
                    )
                    if k in info
                },
            )
        )
    matched = context.get("investigations") or {}
    return dict(
        session=context["session"],
        used=book.log["passes"],
        limit=book.limit,
        notes=book.log["notes"],
        recent_passes=passes[-60:],
        latest=latest,
        latest_analysis=[
            investigation.excerpt(str(e["result"]), 1500)
            for e in book.log["entries"][-6:]
            if "result" in e
        ],
        prior_conclusions=book.log.get("reviews", [])[-3:],
        matched_evidence={
            key: matched[key]
            for key in (
                "hypothesis",
                "falsifier",
                "prior_assessments",
                "recent_validations",
                "known_targets",
            )
            if key in matched
        },
    )


def briefing(engine, book, context):
    """Save once per boundary so cancelling a menu does not bill another review."""
    reviews = book.log.setdefault("reviews", [])
    if reviews and reviews[-1]["passes"] == book.log["passes"]:
        return reviews[-1]
    fields = ("findings", "risks", "recommendation")

    def check(reply):
        report = {k: investigation.text_field(reply, k) for k in fields}
        book.update_candidates(reply)
        return report

    report = investigation.checked_reply(
        engine,
        "The operator's exploratory pass cap has been reached. Give a short, plain-English "
        "briefing for the decision to continue discovery or finalize a candidate now. Cite pass "
        "numbers, measured gains, negative results, risks and uncertainty. Distinguish changed "
        "answers from improved answers. The last pass may be ungraded. Identify the strongest "
        "candidate or explain why none is convincing. Explain what another pass could resolve. "
        'Return {"findings":"...", "risks":"...", "recommendation":"...", "candidate_passes":[]}. '
        "For the header, list up to three promising paired generation pass numbers in order, "
        "excluding controls. Use [] if none. No tools or edits.",
        packet(book, context),
        check,
        ui=book.ui,
        stage="pass review",
    )
    report.update(passes=book.log["passes"], limit=book.limit)
    reviews.append(report)
    save(book.path, book.log)
    return report


def final_candidate(engine, book, context):
    """The lead selects the exact trial, not a reconstruction of its direction."""
    data = packet(book, context)
    options = {}
    for entry in book.log["entries"]:
        if study.paired_trial(entry):
            options[entry["pass_number"]] = entry

    instruction = (
        "The operator ended discovery. Make a final choice now from the measured evidence. "
        "Return a JSON object with hypothesis, evidence, confidence, risks (all nonempty strings) "
        "and the selection below. Cite measured pass numbers and describe why these weights, "
        "expected benefit, failure cases and what would falsify your explanation. Be candid about "
        "weak evidence. There is no more discovery. A separate check on fresh examples and "
        "operator approval follow. Never claim success from a different reply alone. "
    )
    if options:
        # Group retries by fingerprint. The live draft may be a negative control.
        groups = {}
        for number, entry in options.items():
            info = entry["summary"]
            key = info["draft_id"]
            if key not in groups:
                edits = study.saved_edits(book.root, entry)
                groups[key] = dict(
                    purpose=entry["purpose"],
                    source_passes=[],
                    operations=[
                        dict(
                            tensor=e["tensor"],
                            op=e["op"],
                            value=e["value"],
                            reason=investigation.excerpt(e["reason"], 160),
                        )
                        for e in edits
                    ],
                )
            groups[key]["source_passes"].append(number)
        data["paired_choices"] = list(groups.values())
        instruction += (
            "Include source_pass (integer) selecting the strongest tested draft from paired_choices, "
            "even if confidence is low. Prefer targeted trials over negative controls. "
            "Do not supply new edits. The host restores the exact weights from that trial."
        )
    else:
        data["current_draft"] = study.compact(book.log["draft"])
        instruction += (
            "No paired draft is available. Select the current draft with use_draft=true or give "
            "an edits list of specific, evidence-based changes for fresh validation. Use "
            '{"tensor":"...", "start":0, "count":1, "op":"add|scale|set", "value":0.0, "reason":"..."}. '
            "Use only measured locations. If no location can be justified, give edits=[] and "
            "state exactly what is missing. Never invent coordinates."
            + weights.PROJECTION_HELP
        )

    def select(reply):
        plan = {
            k: investigation.text_field(reply, k, 4000)
            for k in ("hypothesis", "evidence", "confidence", "risks")
        }
        if options:
            source = reply.get("source_pass")
            if type(source) is not int or source not in options:
                raise ValueError("Select an available paired trial by source_pass")
            edits = study.saved_edits(book.root, options[source])
            plan["source_pass"] = source
            plan["evidence"] = (
                f"Selected exploratory pass {source}. " + plan["evidence"]
            )
        elif reply.get("use_draft") is True and book.log["draft"]:
            edits = book.log["draft"]
        else:
            edits = reply.get("edits")
        edits = study.prepare(edits, book.catalog)
        if any(
            e["op"] == "project_out" and e["value"] > 1 for e in edits
        ) and not book.paired_pass(edits):
            raise ValueError("A projection above gain 1 requires an exact paired trial")
        return dict(plan, edits=edits, observations=[], finalized_at=book.log["passes"])

    return investigation.checked_reply(
        engine, instruction, data, select, ui=book.ui, stage="final selection"
    )


def new_round(book, candidate, surgeon):
    """Use the normal resumable validation, consultation and post-edit replay path."""
    return dict(
        status="finalizing",
        protocol=2,
        automatic=True,
        surgeon=surgeon,
        checkpoint=book.log["checkpoint"],
        goal=book.log["goal"],
        proposal=dict(
            hypothesis=candidate["hypothesis"],
            expected=candidate["evidence"],
            falsifier=candidate["risks"],
            pairs=[],
            trials=[],
            intervene=False,
        ),
        results=[],
        observations=[],
        discussion=[],
        rentals=[],
        validation=dict(
            candidate=candidate,
            surgeon=surgeon,
            pair_count=validation.PAIR_COUNT,
            operator_finalized=True,
        ),
    )


def complete_round(record):
    """Keep the real validation baselines for replay without fabricating a discovery round."""
    check = record["validation"]
    record["proposal"]["pairs"] = check["pairs"]
    record["results"] = [dict(baseline=row, tests=[]) for row in check["results"][::2]]
