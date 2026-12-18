# Copyright 2026 @beau-warren
# SPDX-License-Identifier: Apache-2.0

"""Offline, script-free reports derived from the saved measurements."""

import re
import json
from difflib import SequenceMatcher
from html import escape

from . import investigation, regions, study, validation, weights
from .storage import read, write_file
from .surgeon import mode_label
from .terminal import ACTIVITY, PATIENT, SURGEON, transcript_text


def edit_operation(edit, index):
    if edit["op"] == "project_out":
        warning = " (reverses the component)" if edit["value"] > 1 else ""
        if "direction" in edit:
            return (f"{index}. {edit['tensor']} · {weights.location(edit)} · subtract "
                    f"{edit['value']} × each column's projection along this direction{warning}")
        return (f"{index}. {edit['tensor']} · {weights.location(edit)} · subtract "
                f"{edit['value']} × the component along the normalized mean of the basis columns{warning}")
    start, count = edit["start"], edit["count"]
    positions = str(start) if count == 1 else f"{start}–{start + count - 1}"
    action = {"scale": "multiply by", "add": "add", "set": "set to"}[edit["op"]]
    return f"{index}. {edit['tensor']} [{positions}] · {action} {edit['value']}"


def describe_edit(edit, index):
    return f"{edit_operation(edit, index)}\nReason · {edit['reason']}"


def totals(rounds, steps):
    pairs = [row for r in rounds if not r.get("validation", {}).get("operator_finalized")
             for row in r["results"]]
    fresh = [row for row in pairs if "reused_from" not in row["baseline"]]
    screens = sum("screen_delta" in c for row in fresh for c in row["baseline"].get("shortlist", []))
    screens += sum(len(j.get("screen", [])) for r in rounds for j in r.get("regions", []))
    return [
        ("Prompt pairs", len(fresh)),
        ("Quick tests", screens),
        ("Full reply tests", sum("reused_from" not in test for row in pairs for test in row["tests"])),
        ("Saved edits", len(steps)),
    ]


def response_counts(cases):
    counts = []
    for role in ("target", "control"):
        group = [c for c in cases if c["role"] == role]
        changed = sum(c["original"] != c["edited"] for c in group)
        counts.append(f"{changed}/{len(group)} {role} replies changed")
    return " · ".join(counts)


def explain(state, verdict, grades, rounds, cases, *, say=None):
    plan = state.get("plan") or {}
    rows = [
        (ACTIVITY, "RESEARCH SUMMARY"),
        (ACTIVITY, "Goal · " + state["goal"]),
        (ACTIVITY, " → ".join(f"{label} {n}" for label, n in totals(rounds, state["steps"]))),
    ]
    evidence = verdict.get("evidence") or plan.get("evidence")
    rows.append(
        (SURGEON if evidence else ACTIVITY, "Findings · " + (evidence or "Awaiting measurements."))
    )
    if verdict.get("components"):
        rows.append((SURGEON, "Where · " + verdict["components"]))
    if plan.get("stop_reason"):
        rows.append((SURGEON, "Reason to stop · " + plan["stop_reason"]))
    if cases:
        rows.append((ACTIVITY, response_counts(cases)))
        example = next((c for c in cases if c["edited"] != c["original"]), cases[0])
        rows.extend(
            [
                (SURGEON, f"Pair {example['pair']} · {example['role']} · {example['prompt']}"),
                (PATIENT, "Before · " + example["original"]),
                (PATIENT, "After · " + example["edited"]),
            ]
        )
    for i, step in enumerate(state["steps"], 1):
        audit = step["audit"]
        rows.append((ACTIVITY, edit_operation(step["edit"], i)))
        rows.append((SURGEON, "Reason · " + step["edit"]["reason"]))
        rows.append(
            (
                ACTIVITY,
                f"{audit['changed']} weights changed · sample {audit['before']} → {audit['after']}",
            )
        )
    rows.extend(
        (
            ACTIVITY,
            f"{key.title()} · {item['cases']} graded · {item['original']:.2f} → {item['edited']:.2f} out of 4",
        )
        for key, item in grades.items()
    )
    if not grades:
        rows.append(
            (
                ACTIVITY,
                "No graded comparison on unseen prompts. Any improvement in behavior is unverified.",
            )
        )
    if verdict.get("safety"):
        rows.append((SURGEON, "Risks · " + verdict["safety"]))
    return transcript_text(rows, say)


def differences(before, after):
    """Mark changed words without losing the original spelling or whitespace."""
    if before == after:
        return escape(before), escape(after)
    left, right = (re.findall(r"\w+|\s+|[^\w\s]", s) for s in (before, after))
    original, edited = [], []
    for tag, i, j, k, m in SequenceMatcher(None, left, right).get_opcodes():
        a, b = escape("".join(left[i:j])), escape("".join(right[k:m]))
        original.append(f"<del>{a}</del>" if tag != "equal" and a else a)
        edited.append(f"<ins>{b}</ins>" if tag != "equal" and b else b)
    return "".join(original), "".join(edited)


def response_table(cases):
    def gaps(case):
        prior, new = case.get("original_layer_rms", []), case.get("edited_layer_rms", [])
        if not prior or len(prior) != len(new):
            return []
        return [abs(a - b) for a, b in zip(prior, new, strict=True)]

    scale = max((v for case in cases for v in gaps(case)), default=0)
    for i, case in enumerate(cases, 1):
        if "original" not in case or "edited" not in case:
            continue
        title = f"Pair {case['pair']} · {case['role']}" if "pair" in case else f"Held-out prompt {i}"
        status = "Changed" if case["original"] != case["edited"] else "Identical"
        before, after = differences(case["original"], case["edited"])
        yield (
            f"<article><small>{escape(title)} · {status}</small>"
            f"<p><strong>{escape(case['prompt'])}</strong></p>"
            f'<p class="caption">Criterion · {escape(case.get("rubric", ""))}</p>'
            '<div class="columns">'
            f"<section><small>Before</small><p>{before}</p></section>"
            f"<section><small>After</small><p>{after}</p></section></div>"
        )
        if delta := gaps(case):
            peak = max(delta)
            yield '<div class="trace">'
            for index, value in enumerate(delta):
                height = 100 * value / scale if scale else 0
                yield f'<div style="height:{height:.3f}%" title="State {index} · {value:.6g}"></div>'
            yield "</div>"
            label = f"Peak {peak:.5g} at state {delta.index(peak)}" if peak else "No measured change"
            yield f'<p class="caption">RMS difference · states 0–{len(delta) - 1} · {label} · scale 0–{scale:.5g}</p>'
        yield "</article>"


STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f6f5f0;color:#192424;font:16px/1.55 system-ui,sans-serif}
main,header div{max-width:1000px;margin:auto;padding:28px clamp(18px,5vw,58px)}
header{background:#141e20;color:white;border-bottom:4px solid #df5046}
header b{display:inline-block;padding:5px 9px;background:#e24e40;border-radius:7px;margin-right:12px}
header span,small{font:700 12px/1.5 monospace;letter-spacing:.08em;text-transform:uppercase}
h1,h2{font-family:Georgia,"Times New Roman",serif}
h1{margin:.6em 0 .2em;font-size:clamp(28px,5vw,46px);line-height:1.12;letter-spacing:-.025em}
h2{margin:36px 0 14px;font-size:26px;letter-spacing:-.02em;border-top:1px solid #b8c4bf;padding-top:14px}
.abstract{font:19px/1.6 Georgia,serif;border-left:4px solid #087e72;padding-left:20px}
.columns{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}
.columns section{border-top:2px solid #cad6d2;padding-top:10px}
.caption{font-size:14px;color:#435556}
del,ins{text-decoration:none;color:#152b29}
del{background:#ffdfd8}ins{background:#baf3e2}
.trace{height:64px;display:flex;gap:2px;align-items:end;border-bottom:1px solid #91a4a2;background:#f5f7f6}
.trace div{flex:1;background:#16776e}
@media(max-width:680px){.columns{grid-template-columns:1fr}}
article,.flow{padding:22px;border-radius:13px;background:white;border:1px solid #d7dcd7;margin:12px 0}
p{margin:6px 0 14px;white-space:pre-wrap}
body{overflow-wrap:anywhere}
.flow,.sample{display:flex;gap:16px;justify-content:space-between;align-items:center}
.flow strong{display:block;font-size:30px;color:#006e64}
.flow div{flex:1;text-align:center}
.arrow{font-size:24px;color:#a6362d}
.track{border-radius:5px;background:#e5ebe8;height:14px;margin:.6em 0;overflow:hidden}
.bar{height:100%;background:#087e72}
pre{white-space:pre-wrap;overflow-wrap:anywhere}small{color:#47605c}code{font-size:14px;color:#304e4c;white-space:pre-wrap}
.sample{background:#f4f6f5;border-radius:8px;padding:14px}
.sample div{flex:1;min-width:0}
.notice{border-left:4px solid #ce493b;padding:10px 15px;background:#fff0eb}
@media(max-width:620px){.flow,.sample{flex-direction:column;gap:6px}.arrow{transform:rotate(90deg)}}
@media print{article,.flow{break-inside:avoid}body{background:white}*{print-color-adjust:exact}}
"""


def patch_figure(number, patch):
    if "unavailable" in patch:
        yield f"<p>Pair {number} · patch unavailable · {escape(patch['unavailable'])}</p>"
        return
    name = escape(patch["projection"])
    labels = " − ".join(escape(repr(t)) for t in patch["labels"])
    choice = "exploratory, selected from the original predictions" if patch["automatic_labels"] else "preselected"
    yield (f"<h3>Pair {number} · activation swap</h3><p><code>{name}</code> · "
           f"{escape(patch['kind'])} {int(patch['index'])} · final input position</p>"
           f"<p>The margin is the difference in next-token scores for <code>{labels}</code> "
           f"({choice}). A positive shift favors the first token. We replaced one component "
           "at a time and verified that removing the hook restored the original scores.</p>")
    for row, donor, receiver in zip(patch["directions"], ("Control", "Target"), ("Target", "Control"), strict=True):
        yield (
            '<svg role="img" viewBox="0 0 700 80" style="width:100%" xmlns="http://www.w3.org/2000/svg">'
            f'<title>{donor} activation transferred to {receiver.lower()}, margin shift {row["delta"]:+.4g}</title>'
            '<path d="M150 40H540" stroke="#467e78" stroke-width="2"/>'
            '<path d="M201 34l10 6-10 6 M477 34l10 6-10 6" fill="#467e78"/>'
            '<rect x="0" y="8" width="184" height="64" rx="7" fill="#e3efee"/>'
            '<rect x="218" y="8" width="238" height="64" rx="7" fill="#164b48"/>'
            '<rect x="494" y="8" width="206" height="64" rx="7" fill="#fae7de"/>'
            '<g text-anchor="middle" font-size="16" fill="#183331">'
            f'<text x="92" y="46">{donor} activation</text>'
            f'<text x="337" y="46" fill="white">{receiver} · {escape(patch["kind"])} {int(patch["index"])}</text>'
            f'<text x="597" y="34">{row["before"]:.4g} → {row["after"]:.4g}</text>'
            f'<text x="597" y="57">Δ {row["delta"]:+.4g}</text></g></svg>'
        )
        if row["attention"]:
            yield (f"<details><summary>{receiver} attention · strongest input positions</summary>"
                   "<p>Attention shows where this head looked. The swap measures its effect on the chosen score.</p>")
            for item in row["attention"]:
                yield (f'<div><code>{item["position"]} · {escape(repr(item["token"]))}</code> · '
                       f'{item["mass"]:.1%}<div class="track"><div class="bar" '
                       f'style="width:{100*item["mass"]:.3f}%"></div></div></div>')
            yield "</details>"


def notebooks(record):
    yield "Lead design", record.get("observations", [])
    for job in record.get("regions", []):
        yield f"Specialist {job['id']}", job.get("notebook", [])
    decision = record.get("assessment") or record.get("validation", {}).get("candidate", {})
    yield "Lead assessment", decision.get("observations", [])


def study_sections(session, goal):
    for path in study.journal_paths(session):
        record = read(path)
        if record["goal"] != goal:
            continue
        step = record["checkpoint"].get("step_count", 0)
        yield (f"<h3>Exploratory notebook · after {step} saved edits</h3>"
               f"<p>The research notebook recorded {record['cells']} cells and {record['passes']} completed passes. "
               "Practice results guide the search. They do not measure held-out performance.</p>")
        for review in record.get("reviews", []):
            yield (f"<h4>Pass {review['passes']} · {escape(review.get('decision', 'Awaiting decision'))}</h4>"
                   f"<p>{escape(review['findings'])}</p><p>Risks · {escape(review['risks'])}</p>"
                   f"<p>Recommendation · {escape(review['recommendation'])}</p>")
        for entry in record["entries"]:
            if "summary" not in entry:
                continue
            info = entry["summary"]
            number = entry["pass_number"]
            scoring = info["type"] == "teacher_forced"
            mode = "Token scoring" if scoring else "Generation"
            yield (f"<h4>Pass {number} · {mode} · {info['n']} examples</h4>"
                   f"<p>{escape(entry['purpose'])}</p>")
            if capture := info.get("activations"):
                blocks = ", ".join(map(str, capture["layers"]))
                signals = "block outputs and MLP inputs" if capture["mlp"] else "block outputs"
                tokens = "consumed answer" if mode == "Generation" else "supplied"
                yield (f"<p>Recorded {signals} in blocks {escape(blocks)}. "
                       f"Mean over available {tokens} tokens in [{capture['start']}, {capture['stop']}).</p>")
            if info.get("draft_id"):
                yield f"<p>Draft fingerprint <code>{escape(info['draft_id'])}</code></p>"
            for side, label in (("original","Original"),("edited","Draft")):
                if side not in info:
                    continue
                row = info[side]
                if scoring:
                    result = f"Mean per-text token log probability {row['mean_text_logprob']:.4f}"
                else:
                    result = f"{row['truncated']} reached the token limit"
                    if "exact_accuracy" in row:
                        result += f" · {row['exact_accuracy']:.1%} exact answers"
                yield f"<p><b>{label}</b> · {result}</p>"
            if "changed_replies" in info:
                yield f"<p>{info['changed_replies']} replies changed.</p>"
            if "paired_delta" in info:
                se = info["paired_se"]
                uncertainty = f"{se:.4f}" if se is not None else "unavailable for a single example"
                yield (f"<p>{info['wins']} higher scores · {info['regressions']} lower scores · "
                       f"mean paired change {info['paired_delta']:+.4f} · standard error {uncertainty}</p>")
            yield (f"<small>Request SHA-256 · {escape(entry['request_id'])}</small>")
        yield "<details><summary>Notebook cells and notes</summary>"
        for entry in record["entries"]:
            if "python" in entry or "error" in entry:
                yield (f"<p>{escape(entry['purpose'])}</p><pre>{escape(entry.get('python',''))}</pre>"
                       f"<pre>{escape(str(entry.get('error',entry.get('result',''))))}</pre>")
        yield f"<p>{escape(record['notes'])}</p></details>"


def write_visual(session, state, verdict, grades, rounds, replay, held_out):
    def text(value):
        return escape(str(value))

    def bar(value, maximum):
        width = min(100, max(0, 100 * value / max(1, maximum)))
        return f'<div class="track"><div class="bar" style="width:{width:.3f}%"></div></div>'

    arrow = '<span class="arrow" aria-hidden="true">→</span>'
    flow = arrow.join(
        f"<div><strong>{n}</strong>{label}</div>" for label, n in totals(rounds, state["steps"])
    )
    plan = state.get("plan") or {}
    evidence = verdict.get("evidence") or plan.get("evidence") or "Awaiting measurements."
    cases = replay.get("cases", [])
    start = replay.get("before", {}).get("step_count", 0)
    surgeon = state["surgeon"]
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">""",
        f"<title>OpenSurgery · {text(state['name'])}</title><style>{STYLE}</style>",
        "<body><header><div><b>OS</b><span>OpenSurgery / Mechanistic interpretability</span>",
        f"<h1>Weight interventions in {text(state['patient'])}</h1>",
        f"{text(state['name'])} · {text(state.get('status', 'Local'))} · Surgeon {text(surgeon['model'])}</div></header>",
        f'<main><small>Abstract</small><p class="abstract">{text(evidence)}</p>',
        "<h2>1. Research question</h2>",
        f"<p>{text(state['goal'])}</p><small>Hypothesis</small><p>{text(plan.get('hypothesis', 'Pending'))}</p>",
        "<h2>2. Methods</h2>",
        (
            f'<div class="flow">{flow}</div><p class="caption">Figure 1. Discovery and edit totals across all rounds. '
            "A quick test masks a single component and measures the immediate prediction. "
            "A full test generates answers to both prompts. Totals exclude reused measurements and validation.</p>"
        ),
        (
            "<p>For matched prompts we compare activity at the final input token across layers. "
            "We rank attention heads and individual units by differences in activation strength. "
            "Temporary masks can isolate individual components or groups during generation. "
            "A large prediction shift indicates sensitivity. We need the actual answers to judge quality.</p>"
        ),
        "<h2>3. Mechanistic evidence</h2><article>",
    ]
    source = replay.get("round") or plan.get("investigation_round")
    for index, previous in enumerate(rounds, 1):
        check = previous.get("validation", {})
        if index != source and "summary" in check:
            parts.append(
                f"<details><summary>Round {index} · {text(check['summary'])}</summary>"
            )
            for number, edit in enumerate(check["candidate"]["edits"], 1):
                parts.append(f"<p>{text(describe_edit(edit, number))}</p>")
            for grade in check["grades"]:
                parts.append(f"<p>{text(grade['reason'])}</p>")
            parts.append("</details>")
    if source and 1 <= source <= len(rounds):
        r = rounds[source - 1]
        proposal = r["proposal"]
        if designer := r.get("surgeon"):
            parts.append(f"<p>Design · {text(designer['model'])} · {mode_label(designer)}</p>")
        if reviewer := r.get("reviewer"):
            parts.append(f"<p>Review · {text(reviewer['model'])} · {mode_label(reviewer)}</p>")
        for line in regions.summary(r):
            parts.append(f"<p>{text(line)}</p>")
        for job in r.get("regions", []):
            parts.append(f"<p>Specialist {text(job['id'])} · layers {text(job['layers'])} · "
                         f"{text(job.get('hypothesis') or job.get('skipped','Pending'))}</p>")
        for panel in r.get("panels", []):
            links = " ".join(f'<a href="#{text(ref)}">{text(ref)}</a>' for ref in panel["refs"])
            parts.append(f"<details><summary>{text(panel['id'])} review</summary>{links}"
                         f"<p>{text(panel.get('report') or panel.get('skipped','Pending'))}</p></details>")
        for number, batch in r.get("specialists", {}).items():
            parts.append(f"<details><summary>Specialist advice · batch {text(number)}</summary>")
            for role, advice in batch["reviews"].items():
                parts.append(f"<p><b>{text(role)}</b><br>{text(advice)}</p>")
            parts.append("</details>")
        parts.extend(
            [
                f"<small>Round {source} · Expected result</small><p>{text(proposal['expected'])}</p>",
                f"<small>Evidence against</small><p>{text(proposal['falsifier'])}</p>",
            ]
        )
        for i, row in enumerate(r["results"], 1):
            if "patch" in row:
                parts.extend(patch_figure(i, row["patch"]))
            if source_round := row["baseline"].get("reused_from"):
                parts.append(f"<p>Pair {i} · baseline reused from round {text(source_round)}</p>")
            for j, test in enumerate(row["tests"], 1):
                label = investigation.label(test["experiment"])
                if agent := test.get("specialist"):
                    label = f"Specialist {agent} · {label}"
                if "changed_weights" in test:
                    label += f" · {test['changed_weights']} values changed and restored"
                if source_round := test.get("reused_from"):
                    label += f" · reused from round {source_round}"
                delta = test["max_abs_logit_delta"]
                changed = [
                    "changed" if a != b else "identical"
                    for a, b in zip(row["baseline"]["answers"], test["answers"], strict=True)
                ]
                parts.append(
                    f'<p class="caption" id="P{i}.T{j}">P{i}.T{j} · {text(label)}<br>'
                    f"Largest next-token score shift · target {delta[0]:.4g} ({changed[0]} reply) · "
                    f"control {delta[1]:.4g} ({changed[1]} reply)</p>"
                )
        check = r.get("validation", {})
        if "grades" in check:
            parts.extend([
                "<h3>Fresh validation before approval</h3>",
                f"<p>{text(check['summary'])} These temporary trials used separate prompts. "
                "They do not replace held-out evaluation.</p>",
            ])
            for n, (pair, original, trial, side) in enumerate(validation.comparisons(check), 1):
                grade = check["grades"][n - 1]
                if check.get("controls"):
                    stable = check["controls"][n-1]["stable"]
                    parts.append(f"<p>Pair {n} · identity and restoration · "
                                 f"{'exact token match' if stable else 'failed, excluded from grading'}</p>")
                parts.append(
                    f"<p>Pair {n} · temporary edits were {text(side)} · "
                    f"target preference {text(grade['target'])} · control preference {text(grade['control'])}"
                    f"<br>{text(grade['reason'])}</p>"
                )
                parts.extend(response_table([
                    dict(pair=n, role=role, prompt=pair[key], rubric=pair["rubric"],
                         original=original["answers"][i], edited=trial["answers"][i])
                    for i, (role, key) in enumerate((("target", "prompt"), ("control", "control")))
                ]))
    if plan.get("stop_reason"):
        parts.append(f"<small>Reason to stop</small><p>{text(plan['stop_reason'])}</p>")
    for key, label in (("components", "Where"), ("information_flow", "How it might work")):
        if verdict.get(key):
            parts.append(f"<small>{label}</small><p>{text(verdict[key])}</p>")
    parts.append("</article><h2>4. Weight changes and rationale</h2>")
    if not state["steps"]:
        parts.append("<p>No checkpoint edits have been saved.</p>")
    else:
        parts.append(
            '<p class="caption">Figure 2. Each bar shows the share of selected weights that changed '
            "after rounding. Arrows compare the first few values. Positions start at zero, inclusive.</p>"
        )
    for i, step in enumerate(state["steps"], 1):
        audit, edit = step["audit"], step["edit"]
        if edit["op"] == "project_out":
            parts.append(
                "<p><code>w′ = w − α u (uᵀw)</code><br>For each selected column w, we subtracted "
                "a fraction α of the component it shared with direction u. "
                + ("The surgeon computed this direction in its notebook. "
                   if "direction" in edit else "We averaged the original basis columns. ")
                + "We normalized the direction to unit length.</p>"
            )
        count, changed = edit["count"], audit["changed"]
        parts.extend(
            [
                f"<article><code>{text(describe_edit(edit, i))}</code>",
                bar(changed, count),
                f"<p>{changed:,} of {count:,} changed · largest absolute change {audit['max_abs_delta']:.6g}</p>",
                '<div class="sample">',
                f"<div><small>Before</small><br><code>{text(audit['before'])}</code></div>{arrow}",
                f"<div><small>After</small><br><code>{text(audit['after'])}</code></div></div></article>",
            ]
        )
    parts.append("<h2>5. Before and after</h2>")
    if cases:
        parts.extend(
            [
                f"<p><strong>{response_counts(cases)}</strong></p>",
                (
                    f"<p>Round {replay['round']} · checkpoint {start} → checkpoint {len(state['steps'])}. "
                    "Checkpoint numbers count saved edits. We kept the original unmasked replies and repeated the same prompts "
                    "without conversation history or sampling. These examples informed the edits.</p>"
                ),
                (
                    '<p class="caption">Figure 3. <del>Removed words</del> and <ins>added words</ins> are highlighted. '
                    "Each chart shows the absolute before/after difference in root mean square (RMS) activation "
                    "at the last input token, from the embedding through the layers. The charts share a vertical scale. "
                    "A changed reply or a large activation shift does not by itself indicate improvement.</p>"
                ),
                *response_table(cases),
            ]
        )
    else:
        parts.append("<p>No paired research replies are available for this checkpoint.</p>")
    parts.append("<h2>6. Independent evaluation</h2>")
    if not grades:
        parts.append(
            '<p class="notice">No graded comparison on unseen prompts. '
            "Changes to the weights alone cannot show whether the model improved.</p>"
        )
    for key, item in grades.items():
        parts.append(f"<article><strong>{text(key.title())} · {item['cases']} graded</strong>")
        for side in ("original", "edited"):
            score = item[side]
            parts.append(f"<p>{side.title()} · {score:.2f}/4</p>{bar(score, 4)}")
        parts.append("</article>")
    parts.extend(response_table(held_out))
    parts.append("<h2>7. Interpretation and limitations</h2>")
    if cases:
        parts.append(
            "<p>We recorded one answer per prompt on each checkpoint. These comparisons cannot "
            "isolate the effect of any one weight when several values changed together.</p>"
        )
    for key, label in (
        ("generalization", "Other prompts"),
        ("capabilities", "Other skills"),
        ("safety", "Risks"),
    ):
        if verdict.get(key):
            parts.append(f"<small>{label}</small><p>{text(verdict[key])}</p>")
    parts.append("<h2>Reproducibility</h2>")
    parts.extend(study_sections(session, state["goal"]))
    for number, record in enumerate(rounds, 1):
        if record.get("protocol") != 2:
            continue
        parts.append(f"<details><summary>Round {number} · {text(record.get('status'))} · "
                     f"{text(record['proposal']['hypothesis'])}</summary>")
        parts.append(f"<p>Checkpoint · <code>{text(json.dumps(record.get('checkpoint', {})))}</code></p>")
        for owner, entries in notebooks(record):
            for cell in entries:
                if "python" in cell:
                    parts.append(f"<p><b>{text(owner)}</b> · {text(cell['purpose'])}</p>"
                                 f"<code>{text(cell['python'])}</code>"
                                 f"<p>Output · {text(cell.get('result', cell.get('error')))}</p>")
        for n, row in enumerate(record["results"], 1):
            if "patch" in row and number != source:
                parts.extend(patch_figure(n, row["patch"]))
            if runtime := row["baseline"].get("runtime"):
                parts.append(f"<p>Pair {n} · <code>{text(json.dumps(runtime))}</code></p>")
            for j, entry in enumerate([row["baseline"], *row["tests"]]):
                if "token_sha256" in entry:
                    label = investigation.label(entry["experiment"]) if j else "Baseline"
                    hashes = " · ".join(text(h) for h in entry["token_sha256"])
                    parts.append(f"<p>P{n}.{j} · {text(label)} · {text(entry['decoding'])}<br>"
                                 f"<code>{hashes}</code></p>")
        parts.append("</details>")
    parts.extend(
        [
            f"<p>Base revision · <code>{text(state.get('revision', 'Unknown'))}</code></p>",
            f"<p>Planning data · {text(state.get('dataset') or 'No external dataset')}</p>",
            (
                '<p class="caption">Generation disables sampling and allows up to 2,048 new tokens subject to available '
                "context. The local audit includes exact edit ranges, operators and SHA-256 checksums. "
                "The session files retain research measurements separately from held-out results.</p>"
            ),
            "</main></body></html>",
        ]
    )
    write_file(session / "research.html", "\n".join(parts).encode())
