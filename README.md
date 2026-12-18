![OpenSurgery — a surgical scalpel cuts into a processor](assets/opensurgery-banner.webp)

**OpenSurgery** is a terminal workbench for studying how an LLM’s weights affect its answers. A **surgeon** model investigates an open-weight **patient** model. You decide which edits to save.

[Install](#install) · [Start a surgery](#start) · [Chat with a patient](#chat) · [Research guide](docs/research.md)

## ![Capabilities and outputs](assets/readme/capabilities.svg)

- Investigate a behavior with one surgeon or a team, with or without a dataset.
- Trace activity to layers, heads and neurons. Test reversible weight edits.
- Compare replies side by side and check for regressions on [held-out prompts](examples/heldout.jsonl).
- **Research paper** — `research.html` shows methods, diagrams and before-and-after replies.
- **Findings** — `findings.json` explains the evidence and limitations. `report.md` lists exact edits.
- **Manually tuned LLM** — keep an edited copy of your open-source model locally or publish it privately on Hugging Face.

## ![Command menu](assets/readme/menu.svg)

Press `/` or `\`, then type to filter. Click or press **Enter** to select. **Esc** cancels.

| ![Command](assets/readme/command.svg) | ![What it does](assets/readme/action.svg) |
|---|---|
| `/start new surgery` | Create a session and begin research. |
| `/resume surgery session` | Reopen a session or reconnect to a paused GPU. |
| `/pause & save checkpoint` | Pause active work and save progress. |
| `/history` | Review interviews, experiments and edits. |
| `/delete session` | Remove a session and optionally its unshared model files. |
| `/surgeon` | Open surgeon settings and research tools. |
| `/surgeon model` | Choose single or team mode, provider and model. |
| `/surgeon` → `/surgeon mode` | Change the default or a saved session’s mode. |
| `/chat with surgeon` | Discuss findings or use `/pivot` to propose a new direction. |
| `/surgeon` → `/investigate` | Review an experiment before running it. |
| `/settings` | Open account, resource and shortcut settings. |
| `/subscriptions` | Sign in, sign out or change surgeon keys under **Surgeon** or **Settings**. |
| `/settings` → `/tool APIs` | Manage Lambda, Hugging Face, GitHub and W&B keys. |
| `/settings` → `/GPU budget` | Set the budget per rental. **F3** during a run. |
| `/settings` → `/agent limit` | Allow 0–50 subagents. **F4** during team research. |
| `/settings` → `/research passes` | Set the exploratory pass cap. **F6** during research. |
| `/chat with patient` | Chat with the edited model or both versions. |
| `/compare patients` | Prompt both versions simultaneously. |
| `/evaluate patient` | Score both versions on independent JSONL cases. |
| `/report` | Regenerate the summary and audit. |
| `/open research paper` | View the printable HTML paper. |
| `/publish checkpoint` | Confirm a private Hugging Face upload. |
| `/recover GPU` | Request shutdown and verify termination. |
| `/desktop shortcut` | Install the OS launcher. Also in **Settings**. |
| `/updates` | Check for workbench and engine updates. |
| `/update engine` | Update Open Interpreter. |
| `/help` | Browse commands. |
| `/quit` | Exit OpenSurgery. |

## ![Session header](assets/readme/header.svg)

![Active session showing a saved edit in layer 3, inspection in layer 7 and a temporary trial in layer 12](assets/session-header.png)

*Captured during a local test session with simulated models, agents and GPU billing.*

| ![Field](assets/readme/field.svg) | ![How to read it](assets/readme/meaning.svg) |
|---|---|
| Session · status | **Unit conversions** is the session name. **Needs evidence** means research is incomplete. |
| Surgeon | Lead model and team configuration. |
| Mode | Current task, here testing different regions of the model. |
| Patient | Source model and transfer progress. |
| GPU | Yellow means booting, green running and red terminating. |
| Agents | Two subagents are active. The lead launched three for this request and can run four at once. |
| Cost | Hourly rate, elapsed time, estimated spend, budget and minutes left. |
| Layers | One bar per layer. White is idle, green active, yellow a temporary trial and cyan a saved edit. |
| Coordinates | `L7 N12, N85` marks neurons 12 and 85 in layer 7. **H** marks a head, **C** a column. **F5** opens details. |
| Top Candidates | `P8 L12 4N` tested four neurons in layer 12 on pass 8. **None** means no ranked drafts. |
| Passes | 12 of 50 exploratory passes used. At the cap, extend research or request a final proposal. |

## <a name="start"></a>![Start a surgery](assets/readme/start.svg)

1. Choose `/surgeon model` → single or team → OpenAI or Gemini → model.
2. Select `/start new surgery`. Name the session, enter a Hugging Face safetensors model such as `Qwen/Qwen3-0.6B` and choose a new destination such as `your-account/metric-test`.
3. Enter a dataset or leave it blank for an interview. Give a specific goal, such as *“Convert meters to centimeters using only the number and unit. Keep other arithmetic accurate.”*
4. Set the budget. After the local download, choose a GPU quote. **Enter** at the red launch prompt starts billing.
5. Review the evidence and proposed edits. Approve, reject or keep investigating. After editing, type `OPEN` for the paper, press **Enter** to keep the checkpoint local or type `UPLOAD` to publish privately.

## <a name="chat"></a>![Chat with a patient](assets/readme/chat.svg)

1. After saving an edit, choose `/chat with patient` → **Edited patient only** or **Compare original and edited**. No upload is required.
2. Approve the GPU quote and send a prompt. Comparison runs both models on one GPU. Type `/reset` to clear both histories.
3. Press **Enter** on a blank line to finish. At **Terminate instance?**, **Yes** requests shutdown. **No** keeps billing active.

> If **Terminating** persists, check Lambda and use `/recover GPU` to retry shutdown.

## <a name="install"></a>![Install](assets/readme/install.svg)

Use Linux (x86-64 or ARM64), Python 3.11+ with `venv` and `pip`, Git and OpenSSH. Reserve disk space for the model and edited shards.

```bash
git clone --depth 1 --single-branch --branch main https://github.com/beau-warren/OpenSurgery.git
cd OpenSurgery
python3 -m venv .venv
.venv/bin/python -m pip install -e .
./opensurgery.sh demo
```

The offline demo needs no keys or GPU. For interactive use, install the engine once, then launch.

```bash
.venv/bin/python -m opensurgery.engine_install
./opensurgery.sh
```

Connect a surgeon under `/surgeon` → `/subscriptions`. Add a Lambda key under `/settings` → `/tool APIs`. Add a Hugging Face token for restricted downloads or publishing. Keep `.env` and `.opensurgery/` private.

[Research and recovery guide](docs/research.md) · [Apache 2.0 license](LICENSE)

## ![Sources and credits](assets/readme/sources.svg)

- **Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab** (MIT CSAIL). [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) and [Experiment 8](https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp8_math/README.md) inspired the notebook workflow and directional edits.
- **[Open Interpreter](https://github.com/openinterpreter/openinterpreter)** and its contributors provide the engine for OpenSurgery’s OpenAI integration.
