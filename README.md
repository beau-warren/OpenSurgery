# OpenSurgery

<img src="assets/opensurgery.png" alt="OpenSurgery OS icon" width="80" height="80">

OpenSurgery is a Linux terminal workbench for investigating and editing open-weight language models. A **surgeon** model proposes experiments and weight changes. You review the evidence and decide which changes to apply to the **patient** model.

## Install

Use Linux on x86-64 or ARM64, Python 3.11 or newer with `venv` and `pip`, Git, and an interactive terminal. For remote GPU work, also install the OpenSSH client with `ssh`, `scp` and `ssh-keygen`. You need repository access if GitHub prompts you to sign in.

```bash
git clone --depth 1 --single-branch --branch main https://github.com/beau-warren/OpenSurgery-Workbench.git
cd OpenSurgery-Workbench
python3 -m venv .venv
.venv/bin/python -m pip install -e .
./opensurgery.sh demo
```

The offline demo changes two values in a tiny synthetic model, pauses, resumes and verifies the result. It needs no account, model download or GPU. A successful run prints `Verified two edits` and a local report path.

For the interactive workbench, install the Open Interpreter engine and launch from the checkout.

```bash
.venv/bin/python -m opensurgery.engine_install
./opensurgery.sh
```

On the first launch, you can add a desktop shortcut. You can also choose `/settings` → `/desktop shortcut` later.

## Configure your own accounts

Press Enter to skip optional credentials during setup. Type `/` or `\` to browse commands. Filter by typing, choose with Enter or a mouse click, and cancel with Esc.

| Setting | When to use it |
| --- | --- |
| `/surgeon` → `/subscriptions` | Sign in to a supported provider or enter your own surgeon API key. Choose a model with `/surgeon model`. |
| `/settings` → `/tool APIs` | Add a Lambda key for GPU work, a Hugging Face token for restricted downloads or private publication, or a GitHub token for private updates. |
| `/settings` → `/GPU budget` | Set a default or session budget in USD per rental. Confirm or change it when starting a session or reviewing a quote. |

Key entry is masked. Saved API keys are plain text in the local `.env` file with owner-only permissions. Account data, model files, SSH keys, transcripts and reports live under `.opensurgery/`. Both locations are excluded from Git. Keep them private. The surgeon provider receives goal text, selected examples, model samples and relevant patient replies. Use data you have permission to share.

## Try a session

1. Choose `/start new surgery`. Give the session a name and enter a Hugging Face model ID for a compatible Transformers safetensors checkpoint. Allow disk space for the original model and a copy of the affected shard for each committed edit.
2. Supply a distinct private destination such as `your-account/metric-format-test`. Publication requires a separate `UPLOAD` confirmation. You can keep the results local.
3. Choose a training dataset or leave it blank to let the surgeon design an interview. Enter a goal directly in the workbench. No Markdown input file is required.

   > When converting meters to centimeters, return only the number and unit. Preserve accuracy on other arithmetic tasks.

4. Review the questions, controls, scoring criteria and proposed experiments. If the surgeon needs more evidence, use `/investigate` to discuss, accept, replace or reject the proposal.
5. Select a rental quote and confirm the red launch prompt only when ready to incur GPU charges. The running GPU can stay available through interviews, temporary tests, discussion and approved edits. Review the exact tensor slices and risks before proceeding. Use **Pause session and shut down GPU** to stop.
6. Choose **Evaluate on this GPU** or `/evaluate patient` to run a paired comparison. [Example evaluation cases](examples/heldout.jsonl) show the required JSONL format. Use independent prompts that the surgeon has not seen during planning. Review results with `/report`.

Weight changes are experimental. Keep the original checkpoint and test unrelated capabilities as well as the target behavior.

## Costs and recovery

The suggested budget is **$5 per rental**. The header shows elapsed time and estimated spend, including startup, transfers, surgeon review and waiting time. Surgeon API charges are separate. While waiting for your input, OpenSurgery warns after **30 idle minutes** and saves locally and requests shutdown after **one hour**. Activity resets the idle timer.

The local budget timer can request shutdown sooner. Provider delays or a lost connection can increase the final charge. Keep the workbench online through termination. If interrupted, check the provider dashboard and use `/recover GPU`. Resume saved work with `/resume surgery session`.

## Updates

Launch with `./opensurgery.sh` or the desktop shortcut. Before the interactive workbench loads, it checks GitHub and fast-forwards a clean `main` checkout. If GitHub is unavailable, it can start the previously installed release. Use `/updates` to check for a newer version and restart to install it. The offline demo skips the update check. Use `/update engine` for Open Interpreter upgrades.

[License](LICENSE)
