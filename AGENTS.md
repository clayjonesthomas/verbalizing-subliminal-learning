# Where things live

- `~/code/research-infra` (override: `RESEARCH_INFRA_DIR`): shared runner, GPU pool, watchers, report server and graphing. Put reusable infrastructure there and scientific code here. Read its `AGENTS.md` and `experiment-runner/README.agents.md` before running experiments, and `experiment-runner/POOL.md` before queueing, repairing or reconfiguring pool work.
- `setup/EXPERIMENTS.md`: launch, budget, scope, report and recovery contract. Read it before creating, launching or repairing an experiment.
- `fork_experiments/AGENTS.md`: experiment layout and AuditBench rules. Read it before creating or editing anything in `fork_experiments/`.
- `setup/README.md`: pod environment. Read it before connecting to or debugging a pod.
- `references/paper/2609.16927v1.html` and `.pdf`: the paper. Use these before fetching it.

Where those documents differ from this file, this file wins. Never migrate, restart or interrupt active pinned runs just to adopt a newer policy or tool version.

# GPU handoff ends the turn

A successful submission ends your turn, including a `queued_locally` receipt. Report the queued state and task names (without the `YYYY-MM-DD-NNN-` prefix), tell the user to keep the laptop awake if the receipt requires it, and send the final response. Say the laptop can sleep only after the pool's `ready` receipt.

Do not then sleep, poll, inspect logs or delegate monitoring unless the user asks; the controller and watchers own that. Resume on a result, an actionable failure or a new request, and verify the outcome before reporting it.

**Claude Code only:** before the final response, start the watcher command that the submission prints on stderr (`... python3 -m podrun.failure_watch wait --thread SESSION`) with the Bash tool's `run_in_background`, once per session. It blocks without using tokens and re-invokes you with the failure or completion prompt. Never read its output, sleep or poll while it runs. After handling a wake, start it again if any experiment you launched is unfinished. After resuming a session with unfinished experiments, start it again. Details: `setup/FAILURE-WATCH.md`.

# Runpod account and storage

All resources belong to the **Caleb SPAR** team, never the Clay personal account.

- API key: `~/.config/runpod/accounts/verbalizing-subliminal-learning/api_key`, read directly into the `Authorization: Bearer` header. Never print it or copy it into the repo or logs.
- Send `X-Team-Id: cmu31hyiy002gk9s0xik85gob` on every request; the key otherwise defaults to the personal account.
- Before creating resources, require GraphQL `myself { id }` to return `user_3JNPrVMTYwugXaYJytSv2t8lRsv`. Fail closed on a mismatch. Never fall back to `~/.config/runpod/api_key`, ambient credentials or an MCP connection whose team is unverified.
- Network volume: `06osinj0p5` in US-NE-1, mounted at `/workspace`. It auto-grows to a 2,000 GB cap; at the cap, ask for cleanup or a new policy. `df` does not show the quota. Use 32 parallel workers for volume migrations (`setup/storage-migration-20261117/`).

Read volume files from the laptop over S3; never start a pod just to access files. `/workspace/PATH` is `s3://06osinj0p5/PATH`, endpoint `https://s3api-us-ne-1.runpod.io`, signing region `US-NE-1`, access key ID = the account ID above, secret = `S3_API_KEY` in the root `.env`. Pass credentials explicitly, not through arguments or global AWS config. Include the team header, keep listings prefix-scoped, and store downloads outside versioned source. On certificate errors, fix the CA bundle; never disable TLS verification.

# GPUs and submission

- Submit all work with `python3 setup/experiment.py run --experiment ID` (or `submit`). Never hand-roll provisioning, launches, SSH/nohup jobs, watchers or polling loops.
- Only full 96 GB RTX PRO 6000 variants. If none are available, keep retrying; MIG slices and other GPU families need the user's explicit request.
- Container disk: 60 GB for GPU pods, 20 GB for CPU pods. Increases need explicit approval.
- One provisioning flow per top-level task, including its subagents.
- Changing the shared GPU ceiling (`--max-pods`, `--full-parallel`) needs the user's explicit approval of that limit, quoted in `--max-pods-approval`. Budgets and launch requests do not count.
- Never retry a failed task unchanged. Diagnose it, commit the causal fix, validate it, then use `--retry-task` with `--repair-reason`. A failed pod is released after 10 minutes unless its owning agent acknowledges it; an acknowledgement holds it for 30 minutes. Extend with `python3 setup/failure_watch.py hold --id ID` only while you are actively repairing.
- Never repeat an ambiguous create or launch without reconciling it first.
- Terminate pods rather than stopping them, once artifacts are safely on the volume.

# Budget

The default is **$50 total per experiment**, across all pods, retries, setup and assigned idle time. Work stops at the cap; a further 20% is only for cleanup before forced termination. Get approval for a specific higher total before allocating. Never reset spending with a new attempt or experiment ID, and never launch without a working budget watchdog.

# Scientific scope

Never reduce scope to fit a budget or runtime: no unapproved subsampling, truncation, fewer generations or seeds, lower step limits or weaker stopping rules. Budget approval is not scope approval.

- For unspecified settings, follow the agreed protocol or reference experiment. If neither decides it, ask before launching.
- If the intended run may exceed its budget or expected time, give the estimate and options, and wait for a decision before queueing.
- Before launching, summarize examples available and used per stage, responses per input, splits, seeds, stopping rules, cutoffs and every deviation, in consistent units. Commit it as `scientific_scope`. Record only genuine user approvals.

# Training and generation

- Keep backbone and LM-head activation checkpointing OFF unless a measured memory limit or net throughput win justifies it; record the evidence. Still save resumable model, optimizer, RNG and sampler state.
- Use BF16. Do not use FP8 or quantization for throughput. Optimizations must preserve objective, effective batch, example order, schedule and loss normalization.
- Larger microbatches are not automatically faster: microbatch 2 won the Qwen3.5-9B DPO benchmark in `fork_experiments/2026-11-07-002-lls-speed/`. Benchmark representative lengths.
- For DPO, cache frozen reference log-probabilities, keyed by exact model, tokenizer, software, tokens and batch layout.
- Use KV/state caching for soft-prompt verbalization and search generation, with a fresh cache per continuation. Do not change an active run's scoring minibatch without permission.

# Provenance and Git

- Commit code and configuration before launch, run that commit and record its full SHA. Never label a dirty-tree run with HEAD's SHA.
- Keep checkpoints, logs and raw outputs in `PODRUN_ARTIFACT_DIR`, outside Git. Use unique per-attempt result files; never commit mutable live snapshots at a path a worker will publish.
- Runs publish to `main`. If something truly needs review, push a review branch and mark both reports **NOT MERGED TO MAIN** with its link.
- At task start, fetch and fast-forward a clean `main`. After publishing, fetch again, sync the laptop checkout, and report ahead/behind counts and leftover local edits. Do not stash, reset or blanket-stage other work.
- Laptop worktrees branch from fresh `origin/main` and must be sparse (a full checkout is over 11 GB). In Claude Code, use the built-in worktree tool; `.claude/settings.json` sets its sparse paths. Other agents use `.workspaces/<task>/` with `--no-checkout` and sparse checkout. Add each experiment folder you need with `git sparse-checkout add`. These sparse paths also apply to worktrees of other repositories made in the same session: run `git sparse-checkout disable` there first, and stage new files with `git add --sparse`. Remove worktrees when done, after accounting for unique files and live processes.
- Use `podrun.locking.acquire_lock` for file locks; blocking acquisition is banned. Never delete a contended lock file.

# Reports

The local experiment server is the report interface (`python3 setup/experiments.py start|status|stop`).

- Link the relevant tab whenever you share results: final report for finished work, progress for ongoing work, Methods & Config for methodology. Use the registered URL, never a guess. Omit local HTML paths unless asked. Prefix GitHub HTML links with `https://html-preview.github.io/?url=`.
- Results reports are graphs first, with short titles and labels. No explanatory prose, dataset summaries or checkpoint-selection sections; put those in Methods & Config. Add a caption only to prevent a material misreading.
- Prefer graphs to tables of numbers. Use tables when their text matters.
- GPU utilization, cost, unclipped gradient norm and learning rate belong only in the in-progress report.
- Use `%`, never `pp`. Show times in America/Los_Angeles, never UTC or Unix seconds.
- Color bars by condition, consistently across metrics, panels and reports. Keep `columns=2` unless the user asks for full width.
- Build with `research_graphing` only: `report_document`, `toggle_section` for every section, `figure_card`/`chart_grid` (Matplotlib, the default chart; `chart_html` only for training curves or when hover values are needed), and `write_report` for every write. Titles and captions are editable report text; draw them into the image (`external=True`) only when the user says the figures are for use outside the report. Keep `report_policy.json` enabled.
- Generate HTML only on the laptop. Declare every renderer data file in `checkout.input_paths`, and resolve HTML conflicts by regenerating.
- `research_notes.html`, `report_text_edits.json` and display names belong to the user. Never overwrite them; reconcile text edits before regenerating.
- Never gitignore reports. Commit them with the results.
