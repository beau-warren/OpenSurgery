![OpenSurgery — a surgical scalpel cuts into a processor](assets/opensurgery-banner.webp)

Created by [@beau-warren](https://github.com/beau-warren) · [Cite OpenSurgery](CITATION.cff)

**OpenSurgery** is a terminal workbench for studying how an LLM’s weights affect its answers. A **surgeon** model investigates an open-weight **patient** model. You decide which edits to save.

[Install](#install) · [Surgery workflow](#start) · [Patient chat workflow](#chat) · [Mechanistic interpretability](#interpretability) · [Research guide](docs/research.md)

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
| `/history` | Review interviews, experiments, edits and recent errors. |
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

## <a name="interpretability"></a>![Mechanistic Interpretability](assets/readme/interpretability.svg)

Mechanistic interpretability asks how specific model components produce a behavior. For example, which neurons help the patient format a conversion as `125 cm`?

1. **Locate the trial.** In the header’s layer diagram, the yellow bar at `L12` marks a temporary weight change. The label `N37–40` identifies the four neurons involved.
2. **Press F5 to see what was tested.** Layer 12 shows eight components screened (**Scan**), four tested together (**Test**), one trial (**Trials**) and zero saved edits (**Saved**). In this simulation, pass 8 changed three of eight replies. Read the replies to judge whether they improved.
3. **Check the final report.** Use `/open research paper`. Compare **Mechanistic evidence** with **Weight changes and rationale** to see which edits the surgeon tested and which you saved. **Before and after** shows how replies changed and, when recorded, which layers’ activations shifted.

If the format improves while unrelated arithmetic stays accurate, the group may contribute to formatting. To isolate one neuron’s role, ask the surgeon to test it separately. Use `/evaluate patient` on unseen prompts to check whether the effect holds.

<details>
<summary>View the F5 screen for this simulated session</summary>

![F5 layer activity showing the pass 8 candidate and the four neurons tested together in layer 12](assets/layer-activity.png)

</details>

## <a name="start"></a>![Surgery workflow](assets/readme/start.svg)

1. **Choose a surgeon.** Launch `./opensurgery.sh`. Under `/surgeon model`, choose single or team mode, OpenAI or Gemini, then a model.
2. **Start a session.** Select `/start new surgery`. Name the session, enter a Hugging Face safetensors model such as `Qwen/Qwen3-0.6B` and choose a new destination such as `your-account/metric-test`.
3. **Define success.** Supply a dataset or leave it blank for a surgeon-led interview. For the goal, try *“Convert meters to centimeters using only the number and unit. Keep other arithmetic accurate.”*
4. **Launch the GPU.** Set a rental budget. OpenSurgery downloads missing weights locally. Select a quote and press **Enter** at the red prompt to start billing and transfer the model to the GPU.
5. **Follow the investigation.** The surgeon compares baseline answers against reversible trials and checks promising edits on fresh prompts. Review the proposed weights, evidence and risks. You can discuss the findings, request more experiments or reject the plan.
6. **Fine-tune the patient.** Choose **Proceed with weight adjustments** to approve direct edits to the selected weights. OpenSurgery verifies the new checkpoint and replays the supporting prompts when available. At **Terminate instance?**, choose **Yes** to end the rental or **No** to [compare both models](#chat) first.
7. **Review and publish.** After shutdown, type `OPEN` at the publication prompt to read the paper. Press **Enter** to keep the checkpoint local. To publish, confirm the private Hugging Face destination and type `UPLOAD`. You need a write token. You can also use `/publish checkpoint` later.

## <a name="chat"></a>![Patient chat workflow](assets/readme/chat.svg)

You can chat after the first saved edit, before uploading to Hugging Face. Choose a path based on your GPU status.

- **GPU running after surgery** — Choose **No** at **Terminate instance?**, then **Compare original and edited**. Both models must fit on the GPU.
- **GPU off** — Open `/chat with patient`, select an edited session if prompted, then choose **Edited patient only** or **Compare original and edited**. Review and approve the rental quote.

1. **Test the change.** Ask *“Convert 1.25 meters to centimeters.”* Check for `125 cm`. In comparison mode, both models receive the same prompt. The original answers on the left and the edited model on the right.
2. **Check for side effects.** In comparison mode, type `/reset` to clear both histories. Try *“What is 7 × 8?”* to check unrelated arithmetic.
3. **Finish.** Press **Enter** on an empty line. Choose **Yes** at **Terminate instance?** to request shutdown. **No** keeps billing active.

> If the patient connection drops during research, interviews or single-model chat, OpenSurgery [retries on the same GPU](docs/research.md#connection-recovery). Billing continues. If **Shutdown unconfirmed** appears or **Terminating** persists, check Lambda and use `/recover GPU`.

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

[Research and recovery guide](docs/research.md) · [Apache 2.0 license](LICENSE) · [Attribution](NOTICE)

## ![Sources and credits](assets/readme/sources.svg)

- **Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab** (MIT CSAIL). [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) and [Experiment 8](https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp8_math/README.md) inspired the notebook workflow and directional edits.
- **[Open Interpreter](https://github.com/openinterpreter/openinterpreter)** and its contributors provide the engine for OpenSurgery’s OpenAI integration.
