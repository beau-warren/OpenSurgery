# Research and recovery guide

[OpenSurgery](../README.md) saves each study under `.opensurgery/sessions/`. Keep the original model and reserve a few test prompts before starting. A change that fixes one answer can break another.

## Set up access

| Task | Where to configure it |
|---|---|
| Choose a lead | `/surgeon model` → **Single surgeon** or **Lead + sub-agent team**, then provider, account and model. |
| Use OpenAI | `/surgeon` → `/subscriptions`. Single mode supports subscription or API access. Team mode requires a subscription model that offers Ultra. |
| Use Gemini | Choose an API key or sign in through the Antigravity CLI (`agy`). Manual browser handoff is available in single mode. |
| Rent a GPU | Add your Lambda key under `/settings` → `/tool APIs`. You also need the OpenSSH client tools `ssh`, `scp` and `ssh-keygen`. |
| Publish an edit | Configure a Hugging Face token with write access. Use a private destination distinct from the source. |

Key entry is masked. Saved keys are plaintext in the owner-only `.env` file. Keep it and `.opensurgery/` out of shared archives. Your surgeon provider receives research prompts, examples, selected model data and replies. The GPU worker receives the model, inputs and trial edits. Review reports for private content before sharing.

## Design a useful test

Suppose the goal is to return metric conversions in a precise format.

- **Target** — Ask for 2.5 meters in centimeters. Expect exactly `250 cm`.
- **Control** — Ask for a multiplication result. Check that the model still calculates correctly.
- **Held-out test** — Reserve new quantities, phrasing and unrelated tasks for `/evaluate patient`. Use the [JSONL example](../examples/heldout.jsonl) as a template. Check for paraphrases of practice questions.

Leave the training dataset blank for a surgeon-led interview. If you supply a Hugging Face dataset, choose a split suitable for practice. Keep evaluation examples separate.

## Follow the evidence

1. **Explore.** The surgeon uses a numerical notebook to read tensors, compare replies and stage reversible drafts. A pass is one exploratory request. It can include several inputs and model calls. Interviews, validation and held-out evaluations are counted separately.
2. **Localize.** Specialists can screen different groups of layers. The worker batches compatible read-only requests within GPU memory and isolates weight-changing trials. More agents can increase provider usage without speeding up patient inference.
3. **Test.** Masking a neuron or an attention head probes its effect. A swap transfers activity between a target and its control. The worker restores the model after a trial. A large prediction shift alone cannot establish better answers.
4. **Validate.** The ordinary automatic check uses 12 fresh target/control pairs with blinded grading. It requires gains on at least nine targets with no target or control regressions. The workbench flags experimental proposals that fall short. Check the evidence before approving any write.
5. **Evaluate.** Use `/compare patients` for interactive checks and `/evaluate patient` for separate scored evidence. In comparison chat, each model sees its own answer history. Type `/reset` before each prompt for independent first-turn comparisons.

Press **F5** to see the layer history. **Scan** counts screened components. **Test** includes components tested together in a group. **Trials** counts temporary interventions. **Saved** counts committed edits. A tested neuron can be part of a group whose individual effects remain unknown.

### Notebook example

The following cell assumes pass 1 collected layer 3 activations, with two failed answers followed by two matched successes. It ranks columns of the MLP output matrix and stages a directional edit for testing. The model must expose this tensor name and shape.

```python
rows = read_pass(1)["original"]
name = "model.layers.3.mlp.down_proj.weight"
W = load_original(name)
u, columns, scores = rank_writers(rows, 3, [0, 1], [2, 3], W, k=64)
selected = columns[scores > 0]
if len(selected):
    save_edit(dict(tensor=name, op="project_out", columns=selected,
                   direction=u, value=0.5, reason="Test the shared failure direction"))
```

For each selected column, this trial subtracts half its component along the estimated direction. Check whether the intervention helps new targets while preserving controls. For a local demonstration on a synthetic layer, run `.venv/bin/python -m opensurgery.benchmark` from the repository root.

## Control costs and resume work

- **F3** changes the total budget for this rental, including spend since launch. The meter estimates GPU costs. Surgeon charges are separate.
- **F4** changes the team limit for subsequent requests. Zero disables delegation. A current request can finish under the previous limit.
- **F6** changes the total exploratory pass allowance. At the cap, **Keep researching** adds passes. **End discovery and finalize edits** asks for the strongest proposal the evidence supports. You still decide whether to save it.
- **PgUp/PgDn** scroll the transcript. **F2** switches to terminal selection for copying errors. **Esc** cancels a menu.

While waiting for input on a rental, OpenSurgery warns after 30 idle minutes and requests shutdown after one hour. The GPU continues billing during review. A budget is an estimate-based shutdown trigger. Network outages or provider delays can raise the final bill.

To leave a GPU running briefly, choose `/pause & save checkpoint` → **No** at **Terminate instance?** → **Pause and exit · keep GPU running**. Review and confirm the deadline. Keep the host powered on and online. Reopen `/resume surgery session` → **Reconnect to running GPU** before the deadline. The original budget clock continues.

## Connection recovery

During startup, OpenSurgery retries temporary connection failures on the same GPU for up to ten minutes.

If the patient connection drops during research, interviews or single-model chat, OpenSurgery tries to reconnect up to five times. It waits 2, 5, 10, 20 and 30 seconds between attempts. Each check takes additional time. The original rental budget and billing clock continue. Use `/pause` to cancel retries.

OpenSurgery checks the Lambda instance, SSH host key and model files before restarting the patient worker. It resends only the unfinished request. A lost reply can cost another inference, but completed batches stay saved and the pass counts once. Recovery never rents a replacement GPU or repeats permanent edits or uploads. If retries run out, review the shutdown prompt.

OpenSurgery also retries temporary Lambda status failures during shutdown. If you see **Shutdown unconfirmed**, check Lambda directly. Billing may continue.

Use `/resume surgery session` to check an interrupted rental. If Lambda confirms the original GPU is active, **Reconnect to running GPU** uploads the saved checkpoint again under the original budget. Choose **Continue research** once the upload finishes. If Lambda confirms shutdown, you can request a new quote. Use `/recover GPU` to request shutdown and verify the result.

With the GPU off, choose `/resume surgery session` and select **Continue research?** → **Yes**. Restarting the GPU opens quotes for approval. Completed measurements and drafts persist locally. The surgeon can reread them after restart. In-memory Python variables disappear on disconnect.

## Troubleshoot uploads

Model uploads can run past 30 minutes while data keeps moving. OpenSurgery stops a file after five minutes without progress or five minutes waiting for final size confirmation. The rental budget still applies. A missed progress update in the header does not cancel a transfer.

Use `/history` to see the last three session errors. The private file `.opensurgery/sessions/<session-id>/errors.json` keeps up to 100 entries. Errors before session selection go to `.opensurgery/errors.json`. Entries include UTC time, operation and error type. Upload failures can also include file number, bytes sent to SSH and elapsed seconds. The log omits prompts, credentials, command arguments and raw error messages.

## Share a result

Record the model revision, OpenSurgery commit, dataset split, checkpoint hashes and any reused measurements. Cite the original researchers for their methods. Distinguish practice results from independent evaluation. Keep raw session files private.

| Local file | Contents |
|---|---|
| `research.html` | Printable paper with comparisons, diagrams and limitations. |
| `report.md` | Edit operations, affected tensors and file hashes. |
| `findings.json` | Surgeon’s interpretation, supporting evidence and uncertainties. |
| `investigations.json` | Experiments and measurements by round. |
| `evaluation.json` | Paired replies from held-out evaluation, when run. |

## Updates and storage

The launcher checks GitHub before opening the workbench and fast-forwards a clean `main` checkout. If you cloned the project before the repository rename, run these commands once from your existing installation on `main`.

```bash
git remote set-url origin https://github.com/beau-warren/OpenSurgery.git
git pull --ff-only origin main
```

Use `/delete session` to review which cached files can be reclaimed. Deleting a session permanently removes its reports and unpublished local edits. Private Hugging Face repositories and account settings remain intact.

## Further reading

- Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab, [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/). The [experiment protocol](https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp8_math/README.md) and [50-pass report](https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp8_math/runs/p50c/work_notes/final_report.md) describe the authors’ original experiment. Its scores belong to that study.
- Kevin Meng, David Bau, Alex Andonian and Yonatan Belinkov, [*Locating and Editing Factual Associations in GPT*](https://arxiv.org/abs/2202.05262).
- Fred Zhang and Neel Nanda, [*Towards Best Practices of Activation Patching in Language Models*](https://arxiv.org/abs/2309.16042).
- Andy Arditi and colleagues, [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717).
