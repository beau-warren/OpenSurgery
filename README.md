# OpenSurgery

<img src="assets/opensurgery.png" alt="OpenSurgery OS icon" width="80" height="80">

OpenSurgery is a Linux terminal workbench for investigating and editing open-weight language models. A **surgeon** model proposes experiments and weight changes. You review the evidence and decide which changes to apply to the **patient** model.

**OpenSurgery 2.1** starts automatic investigations in the research notebook. The surgeon can compare activity across layers while answers are generated, test groups of neurons together and check a candidate against 12 fresh target/control pairs. See [Research sources and credits](#research-sources-and-credits) for the work that inspired these tools.

## Install

Use Linux on x86-64 or ARM64, Python 3.11 or newer with `venv` and `pip`, Git, and an interactive terminal. For remote GPU work, also install the OpenSSH client with `ssh`, `scp` and `ssh-keygen`. You need repository access if GitHub prompts you to sign in.

```bash
git clone --depth 1 --single-branch --branch main https://github.com/beau-warren/OpenSurgery.git
cd OpenSurgery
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

Open `/settings` for the GPU budget, agent limit and research pass cap. Open `/surgeon` for surgeon mode and manual investigation. During a running session, the menu offers `/pause & save checkpoint` and the available live settings. You can still type `/run surgery` to retry work or `/grade evaluation` to finish grading.

Scroll the transcript with the wheel, Page Up or Page Down. Ctrl+Home jumps to the start and End returns to live output. New messages leave your position alone while you read. Use F2 to switch between mouse navigation and native terminal selection for copying. Use `/history` for a summary of saved interviews, investigations and edits.

The transcript shows the surgeon’s questions and explanations in white and the patient’s replies in red. Weight adjustments, measurements and general activity appear in black on light gray. Pause warnings stay bold red.

### Follow layer activity

Once OpenSurgery identifies the model’s layers, the header shows one bar per layer. The color key stacks vertically beside the diagram and moves below it when space is tight. **Idle** (white) means no current activity. **Active** (green) means inspection or review. **Trial** (yellow) marks a temporary weight test, and **Saved** (cyan) marks a saved edit.

`L7  N12, N85` means neurons 12 and 85 in layer 7. `H` identifies an attention head and `C` a matrix column. A whole-layer read shows just the layer and activity. An ordinary forward pass without a specific target leaves the bars alone.

**Top Candidates** shows **None** until the surgeon ranks a draft for the current goal and checkpoint. It then lists up to three tested drafts in the surgeon’s preferred order. For example, `P12 L7 16N` means exploratory pass 12 tested 16 neurons in layer 7 as a group. Press **F5** for the full list of coordinates, reply changes and exact-match gains and losses when available. A change in wording alone does not establish improvement.

**Validating** means a proposal is undergoing fresh checks. **Validation passed** and **Below threshold** show the result for a proposed edit. You still decide whether to save edits. The header uses existing research requests and takes no extra passes.

Press **F5** to review each layer. **Scan** counts distinct components screened with a quick prediction check. **Test** lists distinct components targeted in completed experiments, including reversible notebook edits and group tests. A listed neuron may have been tested only as part of a group. **Trials** counts temporary weight interventions, **Saved** counts committed edits, and **Last** refers to the latest matched research round. **Now** shows current activity. Reading a layer does not mark all its neurons as tested. Scroll with the wheel, arrows or Page Up/Down. **F5** or **Esc** returns to the transcript. Saved history reappears when you resume.

### Account and session settings

| Setting | When to use it |
| --- | --- |
| `/surgeon` → `/subscriptions` | Sign in to a supported provider or enter your own surgeon API key. Choose a model with `/surgeon model`. |
| `/surgeon` → `/surgeon mode` | Set the default for new sessions or update a saved session. Changing only the mode preserves the current plan and measurements. |
| `/settings` → `/tool APIs` | Add a Lambda key for GPU work, a Hugging Face token for restricted downloads or private publication, or a GitHub token for private updates. |
| `/settings` → `/GPU budget` | Set a default or session budget in USD per rental. Confirm or change it when starting a session or reviewing a quote. |
| `/settings` → `/agent limit` | Set the maximum number of simultaneous subagents for new sessions or for a selected or saved session. |
| `/settings` → `/research passes` | Set a preset or custom exploratory pass cap for this session, a saved session or new sessions. |

Key entry is masked. Saved API keys are plain text in the local `.env` file with owner-only permissions. Account data, model files, SSH keys, transcripts and reports live under `.opensurgery/`. Both locations are excluded from Git. Keep them private. The surgeon provider receives goal text, selected examples, model samples, notebook outputs and relevant patient replies. Your GPU worker receives the patient checkpoint, practice inputs and trial edits. Use data you have permission to share.

## Choose who reviews the evidence

Open `/surgeon model`. Choose **Single surgeon** (the default) or **Lead + sub-agent team**, then **OpenAI** or **Gemini**, then a model. OpenSurgery reuses your account preference when available. The model menu shows the account method. Choose **Change account method…** to switch when multiple methods are available. On first use you may need to sign in or enter a key before the catalog loads.

| Provider | Single surgeon | Lead + sub-agent team |
| --- | --- | --- |
| OpenAI | Subscription or API key. Compatible subscription models also offer reasoning levels such as Max. | Subscription models that list Ultra in the account catalog. |
| Gemini | API key, signed-in Antigravity CLI, or manual browser handoff. | Gemini text models from the API or Antigravity CLI catalog. |

For Gemini, use `/subscriptions` → **Gemini** → **Update API key** for the [Gemini API](https://ai.google.dev/gemini-api/docs/api-key). For subscription access, install [Antigravity CLI](https://antigravity.google/docs/cli/headless/) with streaming JSON input and output, then choose **Subscription sign-in**. Sign in inside the workbench's separate account environment and exit the CLI. Browser handoff requires you to paste each reply and is available only in single mode. Team selection requires a working model catalog. If the catalog is unavailable, check your sign-in and retry.

Open `/settings` → `/agent limit` and enter **0–50** after **Lead +**. The default is **Lead + 4**. With **Lead + 6**, the lead can work alone or use up to six subagents at once. Entering `0` turns off delegation and specialist work. An Ultra lead keeps Ultra reasoning and uses the same automatic research workflow as a single surgeon at Max. Changing the cap preserves the draft, notebook and remaining passes. Single surgeon always works alone.

During a running team session, press **F4** to adjust the cap while the surgeon works. You can also use `/agent limit` or `/settings` → `/agent limit`. Enter a number, press Enter to review it and press Enter again to confirm. Esc cancels. The new cap applies to new requests. Work underway finishes with its original cap. The GPU keeps running.

The OpenAI Ultra lead uses its engine's delegation tools. A Gemini lead can request one group of independent specialists per turn. OpenSurgery sends each assignment to the selected Gemini model separately, then returns the reports to the lead for a final answer. Specialists cannot delegate further. Both teams also run regional experiments and independent reviews during automatic research. Each request can consume subscription allowance or incur API charges. Actual concurrency depends on available work, the rental budget and provider limits.

Once the lead's tests are complete, the workbench assigns disjoint groups of up to four layers across the early, middle and late parts of supported models. It excludes layers already tested in the current round and favors less explored layers. Each specialist receives one matched prompt pair and its own shortlist, excluding previously screened or tested components on this goal and checkpoint. It chooses up to two components for individual and joint testing and may propose one reversible weight trial in its assigned projections. The workbench checks the proposal and runs the tests on the existing patient. Specialists have no shell, cloud or checkpoint-writing tools.

Behavioral and mechanistic reviewers independently examine packets of up to six comparisons, with smaller packets for long replies. One checks answers against the rubric and the other compares interventions, controls and logit shifts. Each packet starts with two surgeon requests. The lead receives available reviews with measurement references and a coverage map. Large rounds may use excerpts. The lead makes the final recommendation. GPU launches, saved edits and uploads still require your approval.

OpenSurgery retries a regional assignment or review up to twice for temporary connection problems, missing answers or invalid replies. A reviewer who exceeds the 1,200-character limit gets a chance to shorten the report. Retries use the same measurements and can consume additional subscription usage. Sign-in failures and exhausted quotas are skipped when identified. Completed assignments stay saved.

If the provider reports overload or rate limiting, or several recoverable failures occur, OpenSurgery temporarily halves specialist concurrency. It increases concurrency one slot at a time as requests succeed. The **F4** maximum, the lead's own delegation and patient GPU batches stay unchanged. Check `/history` for recovered and skipped assignments and the most common failure reasons. Each new failed attempt also has a local diagnostic in the session's `investigations.json`. Raw provider errors are excluded.

The **Agents** line shows active specialists and queued assignments or the lead's current delegation count. **Spawned this request** includes agents that have finished. **Idle** means no surgeon request is active. The GPU can still be working or billing. Use `/history` to compare peak concurrent prompts and elapsed time for patient work, specialist requests and lead requests. These are elapsed research times, including transport and waiting. Validation, billing overhead and approval time are separate.

To change an existing session before resuming it, finish any active rental, then choose `/surgeon` → `/surgeon mode` → **Saved session**. Select the session and the new mode. This leaves the default for future sessions unchanged. The research record identifies the mode used for design and review.

## Try a session

1. Choose `/start new surgery`. Give the session a name and enter a Hugging Face model ID for a compatible Transformers safetensors checkpoint. Allow disk space for the original model and a copy of the affected shard for each committed edit.
2. Enter your Hugging Face username or organization, then choose a name for the edited model. You can also enter both together, such as `your-account/metric-format-test`. Choose a destination different from the source. Publication requires a separate `UPLOAD` confirmation. You can keep the results local.
3. Choose a training dataset or leave it blank to let the surgeon design an interview. Enter a goal directly in the workbench. No Markdown input file is required.

   > When converting meters to centimeters, return only the number and unit. Preserve accuracy on other arithmetic tasks.

   If a field is invalid, correct it at the same prompt. Your earlier answers are kept. After the session is saved, use `/run surgery` to retry interrupted preparation.

   OpenSurgery first downloads missing model files to the local cache for inspection. The header shows **Downloading model weights for inspection** and, when sizes are available, progress across the missing files. The GPU stays off during preparation. The GPU picker appears when the first experiment or interview is ready. **Uploading** means the local files are being transferred to the GPU you approved.

4. Choose a quote and confirm the red launch prompt when ready to incur GPU charges. The quote estimates the first stage. With an integrated surgeon, `/run surgery` interviews the patient as needed, inspects tensor values, masks activations and tries reversible weight changes. If a hypothesis fails, the surgeon explores another approach to your goal. Research continues until you pause, the surgeon has specific edits for you to review, or work cannot continue within the available budget and resources. There is no fixed total number of rounds or prompt pairs. Use `/pause & save checkpoint` to pause. Manual handoff providers still require you to relay their replies.
5. Read the surgeon's findings, risks, exact tensor ranges, operations and sample values. You can discuss the evidence, continue research, reject the edits, pause, or authorize the listed changes. Use `/surgeon` → `/investigate` for individual experiment review.
6. After the approved edits, the workbench repeats the supporting round's prompts on the new checkpoint. At **Terminate instance?**, choose **Yes** to release the GPU or **No** to keep working on the same rental. The workbench saves the paper and technical audit locally. At the publication prompt, type `OPEN` to view the paper, press Enter to keep the model local, or type `UPLOAD` to publish to the displayed private Hugging Face repository. You can also use `/publish checkpoint` later.

### Chat with the original and edited models

After at least one checkpoint edit has been saved, run `/compare patients`, or choose `/chat with patient` → **Compare original and edited**. You can try the edit before publishing to Hugging Face. The left column shows the session's pinned original. The right column shows the latest saved checkpoint. Temporary research drafts are excluded.

* **On a running GPU**, choose **No** at **Terminate instance?**, then **Compare original and edited**. For a paused rental, reconnect first. The harness checks that the GPU has room for both models.
* **On a new rental**, review the quote for both models and confirm the launch. The Pi transfers the session's checkpoint files and displays text. Both models stay in memory on one Lambda GPU for the chat. The GPU runs two concurrent generations using separate CUDA streams. The models share GPU capacity, so they may finish at different times.
* **Enter one prompt** to stream both answers. Narrow terminals stack the two labeled replies. Each model sees the same user messages and its own previous answers, up to six completed turns subject to the model's context window. An incomplete pair is marked and excluded from both histories.
* **Type `/reset`** before a new test to clear both histories. Press Enter on a blank line to end chat. Use the rental menu to decide whether to shut down the GPU. Billing continues while it is running.

Comparison chat leaves weights and evaluation scores unchanged. For a fair first-turn comparison, reset before each prompt. Use `/evaluate patient` for a separate scored evaluation.

## Run an automatic research study

Both **Single surgeon** and **Lead + sub-agent team** use the same research notebook, exploratory passes, reversible drafts and verification checks. One surgeon controls the notebook and submits the proposal. With a positive agent cap, a team can also contribute regional experiments and independent reviews. The notebook and pass allowance belong to the study. Adding agents gives them no additional exploratory passes.

Use `/surgeon` → `/surgeon mode` to select a model. The authors of [Experiment 8](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp8_math) used `gpt-6-astra` at Max. OpenSurgery suggests Max when available for a new single-surgeon selection. To run Ultra alone, choose **Lead + sub-agent team** and set `/agent limit` to `0`. During a team session you can adjust this limit with **F4**.

### Resume a saved session

Choose `/resume surgery session` and select the session. If the GPU is off and research is unfinished, the workbench asks two questions up front.

1. **Continue research?** Choose **No** to open the saved session without starting work. If the session has reached the edit or comparison stage, the prompt says **Resume surgery?** instead.
2. **Restart GPU instance now?** Choose **Yes** to review quotes and confirm a new rental. Once the GPU is running and the current checkpoint has finished uploading, the surgeon continues automatically. Weight edits still require approval. Choose **No** to let the surgeon work with saved evidence and local weights until a GPU is needed. The session then pauses without requesting a rental. Surgeon API charges may still apply.

For a GPU you kept running, choose **Reconnect to running GPU** and then **Continue research**. Existing sessions keep their selected model, reasoning effort, agent cap and measurements. Check the **Research notebook** line for used passes and cells. Sessions created before notebooks were available start with zero exploratory passes used. Earlier matched experiments remain in the research history.

### Choosing a research pass cap

Use `/settings` → `/research passes` to choose 10, 25, 50, 100 or 250 passes, or enter a positive whole number under **Custom amount**. The default is 50. The cap counts successful exploratory requests for the current goal and checkpoint. A request can include many prompts and model calls. Changing the cap preserves completed passes. The surgeon can submit a proposal early.

During research, the header shows completed passes and the cap. Press **F6** or open `/settings` → `/research passes` in either single or team mode. Enter the **new total**, press Enter to review, then Enter to save or Esc to cancel. Changing 43/50 to 60 leaves 17 passes. A pass already running finishes first. If the new cap has been reached, the surgeon reviews the findings before starting another exploratory pass. Raising the cap while the decision menu is open leaves that decision with you. Choose **Keep researching** to use the higher total. The setting stays with this session and leaves the GPU budget unchanged.

At the cap, discovery stops and the surgeon summarizes the findings, risks and recommendation. Use PgUp to review the evidence. Choose one of two actions.

* **Keep researching** adds the number of passes you choose to the number already used. Adding 10 after 50 gives a total of 60. The same study, drafts and measurements carry forward. A later pause or restart preserves the new session cap.
* **End discovery and finalize edits** asks the surgeon to select the strongest paired trial, even when confidence is low. The harness retrieves that exact draft and tests it on 12 fresh target/control pairs. If no paired draft exists, the surgeon can propose specific changes from the evidence for validation. If it cannot identify weights, it explains why and leaves the checkpoint unchanged. You review the exact edits and results before approving a write.

Esc cancels the decision. Resume the session to return to the saved review. Use `/history` to revisit findings. Baseline interviews, matched research rounds, validation and held-out evaluation are separate from the pass count. **A running GPU continues billing during review.** The pass cap leaves the rental and GPU budget unchanged. Use F3 to manage the budget.

### How a study works

* **Practice.** The surgeon can use the session’s planning examples or construct new cases, even without a dataset. The workbench checks for exact duplicates after normalizing case and whitespace across practice and reserved evaluation prompts. Use an independent evaluation set and check for paraphrases yourself.
* **Inspection.** A teacher-forced pass scores supplied text one token at a time. It can retrieve final-position hidden states, inputs to an output projection and selected attention scores. A generation pass can compare the starting checkpoint and a reversible draft using identical prompts and seeds. The exploratory sampler requests thinking where supported, temperature 0.6, top-p 0.95, top-k 20 and a presence penalty of 1.5. Greedy decoding is also available. Context length, available memory, the 48 MiB pass result limit and GPU budget constrain batch size.
* **Analysis.** The surgeon can run up to 300 CPU cells per study and derive directions from weights or activations. The workbench validates structured drafts before a trial. It keeps the checkpoint read-only through validation and until you approve the exact changes. A report under **Reproducibility** distinguishes practice measurements from held-out performance. Optional exact scoring compares normalized whole answers, counting truncated replies as incorrect. The paired standard error uses the sample standard deviation of per-example differences divided by the square root of the sample size. Repeated or correlated questions can make it misleading.
* **Resuming.** The private session folder stores the draft, notes, cells and full pass results. The surgeon receives recent actions and saved notes on each request. It can read completed passes and resume an interrupted batch. In-memory Python variables last only while the notebook is connected. A new goal or edited checkpoint starts a separate study.

For the persistent notebook, install Bubblewrap on Linux (on Debian, `sudo apt install bubblewrap`) and use a virtual environment created with the system Python under `/usr/bin`. The kernel executes surgeon-generated Python with NumPy, isolated namespaces, no external network, read-only inputs, a small temporary filesystem, a 1.5 GiB address-space limit and a 30-second cell timeout. If this isolation cannot start, OpenSurgery uses the restricted calculator described below. The calculator can inspect weight arrays but cannot read full pass files or run general Python. The surgeon can still request measurements and stage structured edits.

OpenSurgery validates each safetensors shard on the host. The notebook and calculator read the requested weights in blocks, so a shard can exceed the notebook's memory limit. The resulting arrays and temporary calculations still need to fit. For large tensors, the surgeon can read the first 128 rows of the original weights with `load_original(name, 0, 128)` or use `tensor(name, 0, 128)` in the restricted calculator.

## Try the weight-space tools offline

Run `.venv/bin/python -m opensurgery.benchmark` from the repository root. It creates a small synthetic linear layer with a known unwanted direction, finds the eight unusually large columns, removes their shared direction and compares the output with the original clean layer. It also checks that the edit preview agrees with the saved values. The constructed task has 128 target inputs and 128 matched controls. The expected correct counts are 64 → 128 on targets and 128 → 128 on controls. This checks the implementation. Pretrained model behavior needs separate evaluation.

## Research tools in OpenSurgery 2.1

### From a recurring failure to a reversible experiment

The lead starts a new automatic round by planning a notebook experiment. A useful first step is to generate original answers and separate failures from successes. The lead can then compare matched examples, stage a draft, vary its strength and generate paired responses before the smaller diagnostic round. The surgeon can move to confirmation early or explain why another exploratory pass would add little. The same workflow applies in single and team modes. Specialists can propose competing explanations and controls.

For generation or teacher-forced scoring the lead can include `"activations":{"layers":[3,7],"mlp":true,"start":0,"stop":8192}` in a forward request. Choose 1–16 zero-based transformer blocks present in the patient. The worker saves the block output before final normalization and, where supported, the input to the dense MLP output projection. Set `mlp` to false for block outputs alone.

* **Generation** records the last prompt position and the mean over generated tokens fed back into the model in the selected window. The last sampled token has no subsequent model call and is excluded. Traced prompts run individually.
* **Teacher-forced scoring** records the final supplied position and the window mean over the supplied tokens. Both modes count from zero and exclude the stop index. Check `count` before using a mean. An empty window provides only the final position.
* **Storage** uses running sums on the device and compact float32 vectors in pass JSON. The isolated notebook decodes them into NumPy arrays with `read_pass(n)`. Start with small batches. The 48 MiB limit includes both sides of a paired pass and all selected layers.

For example, suppose the lead has inspected four generated answers from pass 1. The first two show the same failure and the last two are matched successes. This illustrative cell ranks the columns of block 3 by how much their activity difference contributes to the mean difference between the two groups.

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

Use a matrix shaped as hidden size by neuron count. `field="last"` uses final-position vectors instead of window means. A high score suggests a candidate for testing. To check causality, compare each layer separately, then the group, against unchanged answers on identical prompts and seeds. `matched_control(W, selected, u, 0.5, seed=42)` returns a random orthogonal direction and gain that match the proposed change in magnitude before rounding. It raises an error if no match fits the gain limit. Check the actual rounded changes and unrelated tasks too.

### Additional tools

* **Restricted calculator for specialists and manual investigations.** The lead can examine whole floating-point tensors using a restricted subset of Python. Regional specialists have independent notebooks limited to their assigned projections. A cell can select columns, compare vectors, rank norms or compute a reduced singular value decomposition. The workbench interprets permitted expressions in a separate CPU process with read-only tensor access. It rejects arbitrary code, imports, writes and file or network commands. Each calculation replays that notebook's previous successful cells. In manual investigations the surgeon has eight cells per design or assessment. Regional specialists have four per assignment. Workers share one local slot, with a 1,200 MiB address-space limit and 12 CPU seconds per invocation. Large matrices can exceed this limit. Numeric results of up to 256 values per cell can go to the selected surgeon provider.
* **Activation swaps.** A surgeon can request a head or MLP unit at a specific output projection. The worker transfers its activity at the final prompt position from the control into the target and vice versa. It measures the difference between two next-token logits before and after each transfer and checks that removing the hook restores the scores. The surgeon can specify two single-token labels. Automatically selected labels are exploratory. On supported attention layers, prompts up to 256 tokens also show the eight strongest positions for the final query.
* **Directional edits.** The `project_out` operation computes a unit vector u from the mean of the original basis columns or a supplied direction matching the matrix height. For each selected column w it computes `w′ = w − gain × u × (uᵀw)`. A gain of zero is an identity operation. A gain of one removes the component along u. Gains above one through six reverse the component. In automatic research, the lead must first run the exact higher-gain draft with paired generation before submitting it. Test smaller strengths first. Each list accepts 1–128 distinct zero-based columns covering up to 1,048,576 values each. A combined intervention may include only one operation on a projected matrix. Trials restore the original values in memory. The approval screen lists the basis columns or a direction fingerprint, the target columns, gain and sample values.

For example, the lead can use the following notebook cell to identify candidate columns in an existing layer. Large norms alone cannot justify editing those columns.

```python
W = tensor("model.layers.0.mlp.down_proj.weight")
topk(norm(W, axis=0), 8)
```

## How automatic research tests changes

The worker loads one copy of the patient from a read-only checkpoint. It batches independent interviews according to available GPU memory. New research rounds generate baseline and weight-trial replies individually. Parallel activation masks require an unmasked run with the same batch sizes that reproduces each baseline's generated token IDs. If that check fails, the worker repeats the masks one prompt at a time. Each generation row can have its own activation masks, so several researchers can use the same model in a single pass. One target/control experiment uses two rows. It checks available GPU memory and the space needed for the attention cache, then retries a smaller batch if memory runs short. Long prompts can run individually to preserve their answer length. Conversations with a shared history stay in order. Each completed interview reply is saved locally.

Each round can compare up to 12 target/control pairs. The surgeon can select up to eight previously observed heads or neurons, add the current shortlist and try up to three lead-designed weight changes. Flat slices can contain up to 4,096 values. Directional edits use the column limits above. It can test the selected components and disjoint weight ranges together across layers. The worker measures exact next-token changes separately. Trials that modify weights run in isolation, including mixed weight and activation tests. The worker removes masks and restores the original values after each test.

After individual tests, the worker can search pairs and triples of interventions. It ranks combinations using the target prediction shift relative to the control shift, reserving room for different types of intervention. The default automatic search tries up to two combinations per prompt pair. The surgeon can choose zero to four and request a specific group separately. A prediction shift helps select experiments. Only the generated replies show whether the answers changed.

When automatic research proposes edits, the harness freezes the candidate and requests **12 fresh target/control pairs** with grading criteria. It checks for prompt overlap with practice inputs, interviews, previous rounds and loaded evaluation cases. It tests up to 32 proposed edits together. For each pair it compares the baseline, an identity edit on the same coordinates, the temporary candidate and a restored baseline. A mismatch in the unchanged or restored token sequences blocks the candidate. Projection fingerprints must agree across pairs.

The configured surgeon grades blinded A/B replies in groups of two pairs with the edited side randomized and balanced. **The normal screening rule requires improvement on at least 9 of 12 targets with no target or control regressions.** During automatic discovery, a failed screen sends the surgeon back to research. When you choose to finalize at the cap, a candidate below that threshold goes to a separate **Approve experimental edits despite failed validation** option. The recorded result still says validation failed. Check the regressions before deciding. Failed reproducibility checks or an intervention that changes no weights block the write. Reserve unseen cases for `/evaluate patient` to measure generalization independently. Upload approval remains separate.

Validation uses the existing rental and budget. Plan for 48 paired measurements (96 individual answers) and seven surgeon requests per candidate, plus retries. Completed four-pass blocks and grading batches are saved. Use `/history` to check progress. Resumed two-pair validations keep their earlier requirement that both targets improve without control regressions. Manual investigations and previously approved plans retain their approval flow.

Automatic research reuses completed measurements within the same session, goal, checkpoint and protocol. Existing sessions retain their history. New rounds retain the 2.0 measurement checks and collect fresh measurements when earlier rounds used the older protocol. The target and control text must match exactly. Baselines must use the same screening setting, and a temporary test must use the same activation mask or weight change. A new intervention can reuse an earlier baseline. Reused results show the source round and do not count as fresh measurements. Changed wording can test a different behavior and runs separately. Use `/investigate` to review and approve a deliberate replication.

Automatic research asks the surgeon to correct an invalid reply or replace a duplicate experiment up to three times. Each correction is a new surgeon request and the GPU keeps billing while rented. If corrections fail, the workbench shows the reason in **bold red**. At **Terminate instance?**, choose **No** → **Continue research** to retry on the same GPU, or **Yes** to shut it down. You can retry a saved assessment later with `/run surgery` without repeating the measurements.

## Delete a local session

Use `/delete session` to select a saved session without starting it. Review the estimated size and choose **Delete session only** to keep downloaded weights for later runs. **Delete session and unshared model cache** also removes all locally cached revisions of the listed models. OpenSurgery keeps models referenced by other sessions. Finish any active rental before deleting its session.

The final confirmation permanently removes the session's local history, reports and checkpoints, including unpublished edits. Choose **Cancel** or press Esc to keep them. Deleting local data leaves Hugging Face repositories and account settings unchanged.

## Read the research paper

Use `/report` to regenerate the summary and `/open research paper` to view the printable `research.html` file. The paper presents the research question, methods, evidence, weight changes and limitations. It compares the saved unmasked answers from before the edits with new answers to the same target and control prompts. Word highlights show differences. The charts show how activation magnitudes changed across layers. Where available, the paper shows both activation transfers, score changes and attention by token. Expand a round under Reproducibility for notebook calculations, worker settings and SHA-256 fingerprints of generated tokens. The local `report.md` audit includes the precise operations and shard hashes.

The research prompts helped select the edits. To check generalization, run `/evaluate patient` on independent prompts. [Example evaluation cases](examples/heldout.jsonl) show the JSONL format. Held-out answers and scores appear separately in the report. Keep session files private because they include full prompts and responses.

Weight changes are experimental. Keep the original checkpoint and test unrelated capabilities as well as the target behavior.

## Research sources and credits

Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab of MIT CSAIL inspired OpenSurgery’s numerical notebooks and directional edits with their research post [*Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights*](https://rikiyat.github.io/blog/weight-space-programming/) (November 2026). In Experiment 8, the authors describe how a model identified a direction associated with repetitive generation in Qwen3.5-0.8B and applied a directional intervention to selected columns in two layers. The [50-pass experiment report](https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp8_math/runs/p50c/work_notes/final_report.md) describes their choice of 64 columns per layer, a gain of six and independent confirmation on 1,152 practice problems. Those choices are specific to that experiment. Their [experiment logs and scripts](https://github.com/RikiyaT/lm_understand-logs) document the procedure and results under `exp8_math/`.

The [experimental protocol](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md) and [initial instructions for the 50-pass run](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p50c/turns/t001/prompt.txt) informed the automatic research workflow. OpenSurgery uses its own NumPy notebook, structured edit operations, bounded conversation summaries and independent verification. Its practice data and evaluation tasks depend on your session. The [offline benchmark](opensurgery/benchmark.py) tests that operation on a synthetic layer. Its scores apply only to that constructed example. The Qwen results reported in Experiment 8 belong to Takehi and colleagues.

### Related methods

- **Causal tracing and model editing.** Kevin Meng, David Bau, Alex Andonian and Yonatan Belinkov, [*Locating and Editing Factual Associations in GPT*](https://arxiv.org/abs/2202.05262) (2022). The authors use interventions to locate computations involved in factual recall and introduce the ROME editing method.
- **Activation patching.** Fred Zhang and Neel Nanda, [*Towards Best Practices of Activation Patching in Language Models: Metrics and Methods*](https://arxiv.org/abs/2309.16042) (2023 preprint). They examine how the intervention and scoring metric affect conclusions about model behavior.
- **Directional interventions.** Andy Arditi, Oscar Obeso, Aaquib Syed, Daniel Paleka, Nina Panickssery, Wes Gurnee and Neel Nanda, [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717) (2024). They study how changing activity along a direction affects refusal behavior.

### Citing a session report

Credit the original researchers for the methods you use. For claims about your own run, identify the model and revision, the OpenSurgery commit, the prompts or dataset split, and the checkpoint hashes in `report.md`. Trace each comparison to its round in `investigations.json` and label any reused measurements. Keep exploratory findings separate from results on held-out prompts. Review session files for private data before sharing them.

## Costs and recovery

The suggested budget is **$5 per rental**. The header shows elapsed time, estimated spend and minutes left at the current rate, including startup, transfers, surgeon review and waiting time. Surgeon API charges are separate. While waiting for your input, OpenSurgery warns after **30 idle minutes** and saves locally and requests shutdown after **one hour**. Activity resets the idle timer.

Use **F3** or `/settings` → `/GPU budget` while a GPU is running, even while the surgeon is working. Enter a new total in USD and confirm it with Enter. Esc cancels. The total includes spending since launch, must exceed current estimated spend, and becomes this session's budget for later rentals. The original launch time and other sessions' defaults stay unchanged.

When research finishes or you pause, **Terminate instance?** appears in red above the choices. **Yes** requests termination. **No** keeps billing active and opens a menu for continued research, discussion, pausing or shutdown. The original rental budget stays in effect. Ordinary exit, budget exhaustion, the idle cutoff and unrecoverable failures still trigger cleanup.

### Close the terminal and keep the GPU

1. Choose `/pause & save checkpoint`. Wait for the current operation to finish and answer **No** to **Terminate instance?**
2. Select **Pause and exit · keep GPU running**. Review the hourly rate, estimated additional cost and local shutdown time. Choose **Keep GPU running and exit**. Wait for OpenSurgery to exit before closing the terminal.
3. Reopen OpenSurgery and choose `/resume surgery session`. Select the session marked **Paused · GPU billing**. Choose **Reconnect to running GPU**, **Keep paused** or **Terminate instance**. Reconnecting verifies the instance and any staged checkpoint before offering to continue work. No replacement GPU launches automatically.

**The GPU continues billing while the surgeon is paused.** The Pi starts a separate timer before exiting. It requests shutdown after one hour away or when the original rental budget runs out, whichever comes first. Reconnecting preserves the launch time and spend. The verified model files stay on the instance. The worker may need to reload them into GPU memory.

Keep the Pi powered, awake and online. Rebooting, logging out of the operating system, losing connectivity or provider delays can interrupt shutdown or increase charges. If interrupted, check the provider dashboard and use `/recover GPU` to request and confirm termination. Closing the terminal directly skips the keep-running option.

## Updates

If you cloned the workbench before the repository was renamed, run these commands once from your existing installation on `main`. You can keep the same folder and desktop shortcut.

```bash
git remote set-url origin https://github.com/beau-warren/OpenSurgery.git
git pull --ff-only origin main
```

Launch with `./opensurgery.sh` or the desktop shortcut. Before the interactive workbench loads, it checks GitHub and fast-forwards a clean `main` checkout. If GitHub is unavailable, it can start the previously installed release. Use `/updates` to check for a newer version and restart to install it. The offline demo skips the update check. Use `/update engine` for Open Interpreter upgrades.

[License](LICENSE)
