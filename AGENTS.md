# GPU allocation handoff

**A successful GPU allocator submission ends the assistant’s turn.** A `queued_locally` receipt counts as a successful
handoff, including when `hands_free` is false. Report the queued state, tell the
user to keep the laptop awake if the receipt requires it, and immediately send
the final response. This takes precedence over general persistence instructions.

The allocator and managed watchers own placement, startup, and execution. Do
not continue working, sleep, set a timer, inspect logs, poll status or artifacts,
or delegate monitoring after handoff. An explicit user request to monitor
overrides this default. Resume on a result notification, an actionable failure
notification, or a new user request. Verify the outcome before reporting it.

# Container disk policy (2026-11-10)

Use the default **60 GB container disk** for new GPU pods. For all new CPU pods,
use **20 GB container disk** (user approved 2026-11-16; Runpod CPU limit). Do not increase the
per-pod allocation or this default without first obtaining explicit user approval.
Use the default without asking to increase it. Do not resize or restart existing
pods merely to adopt this policy. Spend estimates assume 60 GB per GPU pod and 20 GB per CPU pod; GPU model
and lifecycle evidence are still required. Network-volume capacity is separate.

# Runpod account for this repository

Use only the Runpod API or MCP. All pods and volumes for this repository must
belong to the **Caleb SPAR** team, never the Clay personal account.

- Read the API key from
  `~/.config/runpod/accounts/verbalizing-subliminal-learning/api_key` directly
  into the client's `Authorization: Bearer ...` header. Never print or copy it
  into this repository or logs.
- Send `X-Team-Id: cmu31hyiy002gk9s0xik85gob` on every API request. This key
  otherwise defaults to the Clay personal account.
- Before creating resources, query GraphQL `myself { id email }` with both
  headers. Require account ID `user_3JNPrVMTYwugXaYJytSv2t8lRsv`
  (`caleb.d.biddulph+spar@gmail.com`). Fail closed on a mismatch.
- Do not fall back to `~/.config/runpod/api_key`, ambient credentials, or an
  MCP connection whose team scope has not been verified. Do not change global
  Runpod settings.
- GPU capacity is scarce. Query live GPU availability, create the network
  volume in the available GPU's data center, and immediately create the pod
  with that volume attached. If capacity disappears, remove only the newly
  created empty volume from that unsuccessful attempt before trying elsewhere.
- Discover public IPs and SSH ports through the API; for REST v1, the direct
  SSH port is `portMappings["22"]`.

## Direct S3 network-volume access (verified 2026-11-12)

Prefer the Runpod S3-compatible API for listing, reading, and downloading network
volume files directly from the laptop. No running pod or SSH connection is
required; do not provision a pod just to access files. Writes and deletes also
work when authorized by the task.

- Bucket / network volume: `06osinj0p5`.
- Endpoint: `https://s3api-us-ne-1.runpod.io`; signing region: `US-NE-1`.
- S3 access key ID: `user_3JNPrVMTYwugXaYJytSv2t8lRsv` (Caleb SPAR).
- S3 secret access key: `S3_API_KEY` in the repository-root `.env`. Read it into
  process memory; never print it, commit it, put it in command-line arguments,
  or copy it into global AWS configuration. This is separate from the Runpod
  management API key above. Use explicit credentials, not ambient AWS defaults.
- Include `X-Team-Id: cmu31hyiy002gk9s0xik85gob` and AWS Signature V4 signing.
- Pod path `/workspace/PATH` maps to `s3://06osinj0p5/PATH`.
- Use bounded, prefix-scoped listings rather than recursively listing the entire
  volume. Keep raw downloads and temporary files outside versioned source.

Verified against this volume: listing returned HTTP 200; a uniquely named empty
file was created (PUT 200), checked (HEAD 200), deleted (DELETE 204), and confirmed
absent (HEAD 404). No test file remains. Python's default local CA setup failed
certificate verification during the check; system curl succeeded with TLS
verification enabled. Fix/select a valid CA trust store rather than disabling
TLS verification or assuming this requires sandbox escalation.

## Network-volume capacity

The current project volume is `06osinj0p5` in US-NE-1 (300 GB, STANDARD; migrated 2026-11-17).
The shared runner enables pod-side storage monitoring for dedicated experiments:
at 90% usage, grow by 20%, rounded up to whole GB, with a hard cap of 2,000 GB (user approved 2026-11-08).
Workers coordinate through a shared volume lock; the watcher pulls `storage.json`.
Do not assume `df` reports the volume quota: use measured directory usage and the
Runpod API capacity. At the cap, request cleanup or a new user-approved policy.

## Network-volume migrations

Use **32 parallel copy and verification workers by default**, with a `--workers N` flag to test
higher concurrency. Reuse already copied files, preserve filesystem metadata and
cross-directory hardlinks, and verify checksums before cutover or source deletion.
The 2026-11-17 migration scripts are in `setup/storage-migration-20261117/`.

## Creating additional pods

For new budgeted experiments, the shared runner defaults to a 30-minute recovery
hold after unexpected worker/startup failures. Save and publish the failure, keep
the pod and its worktree for a quick fix, and show the recovery deadline. The
independent pod-side budget watchdog terminates the pod if the hold expires.
Successful runs and explicit stop/termination requests still retire promptly.
Budget limits override recovery holds; shared-volume/API outages can delay enforcement.

For a quick fix during the hold, commit and push corrected code, then launch a new
run ID/worktree on the same verified pod and same experiment budget. Do not restart
setup/start.sh, reuse the old run directory, change the old execution SHA, or provision
a replacement unnecessarily. The new supervisor must acquire the pod lock and claim
its recovery lease before work starts; an expired/terminating lease rejects takeover.
Preserve old artifacts and lifecycle records; verified artifacts may be reused.
`failure_hold_seconds: 0` explicitly disables the default hold. Use
`--keep-on-failure` only when the user asks for indefinite inspection retention
(the experiment budget still applies). Before watchdog readiness, failed launches
remain a manual-recovery case: inspect the pod; never claim an armed recovery timer.

When retiring a pod, terminate it rather than leaving it stopped; preserve the
network volume. For subsequent work, prefer fresh capacity through
the required `setup/experiment.py submit` path rather than restarting an old stopped pod.
Save experiment artifacts and dependency metadata to the network volume before
terminating a usable pod.

Do not save or restore full Python environment archives by default. Fresh pods
install from the committed lockfile; experiment-specific dependencies need their
own pinned install recipe. Preserve lockfiles/package inventories, not venv tar
files. Keep shared model/dataset caches. Historical experiment scripts are not
retroactively migrated; some explicitly require archives that have been purged.

For experiment capacity, use `python3 setup/experiment.py submit --experiment ID --workers N`. The submit adapter invokes the provisioner internally.
Allow at most two concurrent Runpod provisioning processes (user approved 2026-11-08), shared across CPU and GPU allocation. Each holds one slot through identity/catalog checks, allocation retries, and readiness checks. Additional invocations wait without contacting Runpod. The original `provision.lock` remains slot one so an already-running provisioner still counts; slot two is `provision.lock.slot2`. Shared API rate limiting remains active. This does not limit running workloads.
Prefer full NVIDIA RTX PRO 6000 GPUs (96 GB) over MIG slices unless the user
specifies another GPU. The four-rule training comparison measured about 46 minutes
on a full GPU versus 100 minutes on a 48 GB MIG slice for 2,500 steps.
Only NVIDIA RTX PRO 6000 variants may be provisioned. Do not include H100,
H200, A100, or other GPU families in placement requests or fallback searches.
Keep all eligible RTX PRO 6000 variants in every retry cycle, preferring the
full 96 GB Server and Workstation variants before MIG slices. If capacity is
unavailable, keep retrying this family; do not fall back to other models.
It requires at least 48 GB VRAM and a catalog
GPU price strictly below $5/hour (storage excluded), in US-NE-1.
Availability can report NONE even shortly before a successful placement; keep
retrying explicit capacity rejections until successful or the user stops you.
Never retry an ambiguous creation outcome without reconciling the account.

Always configure `setup/start.sh` as the new pod's startup command and verify
SSH plus the project Python/CUDA environment before reporting it ready. On an
already-created pod without that command, run `setup/boot.sh` over direct SSH,
then `setup/runpod.py --pod ID enable-startup` and verify readiness again.
Do not run `/start.sh` manually inside an already-running SSH session.

## Experiment runner and local web workspace

Use the shared `~/code/research-infra` runner, watcher, and experiment web server
for every new experiment. `RESEARCH_INFRA_DIR` can override that checkout.
Read `setup/EXPERIMENTS.md` for the configuration and metrics contract.

1. Create the date-prefixed experiment folder and run
   `python3 setup/experiments.py init EXPERIMENT_ID` before committing its code/config.
2. Submit from the laptop with `python3 setup/experiment.py submit --experiment ID
   --workers N`. The launcher initializes/registers the workspace, starts
   the local server and managed watcher, and assigns a terse pod workload name.
   Do not start a duplicate watcher or create ad-hoc lifecycle/polling scripts.
3. Verify remote supervisor readiness separately, then give the user the stable
   experiment URL printed by launch. Use the server as the primary report interface.
4. Keep agent reports in standalone `in_progress.html`, `final_report.html`, and
   `methods.html` at the experiment root (`PODRUN_REPORT_DIR` on the pod), with
   inline Plotly assets. There are no separate per-run report sets. Preserve the
   user's WYSIWYG
   `research_notes.html` and display name. Keep hypotheses, methods/config and
   evaluation definitions out of the progress/final reports.

`python3 setup/experiments.py start|status|stop` manages the local web server.
`python3 setup/experiment.py watchers`, `stop-watcher RUN_ID`, and `prune-watchers`
manage watchers. Stopping the server or a watcher does not stop an experiment.
Use manual `watch CONFIG` only to recover a watcher or support an existing run.
Configure durable publish/pull recovery so final results survive laptop sleep and
pod termination. Implement reusable infrastructure in research-infra, scientific
logic in the experiment folder. Do not migrate or interrupt active jobs solely to
adopt a new infrastructure version. Use this repo's existing local server for UI
verification; restart it after backend changes instead of spawning extra test servers.

# Report tracking

Never gitignore report files, including generated HTML reports, Markdown reports,
methods, and research notes. Keep reports eligible for version control, including
reports inside otherwise ignored output directories. Commit reports when publishing
experiment results to GitHub.

# Report links

Whenever sharing an experiment report or reporting experiment results, always
include a clickable link to the relevant report tab on the experiment server.
Use the registered server URL and link directly to the final report for completed
work, progress for ongoing work, or Methods & Config for methodology. Omit local
HTML paths and file links unless the user explicitly requests them. If the server
is unavailable, say so and include its known link. Never guess a URL.

When sharing a GitHub URL for an HTML report, prefix the full GitHub file URL
with `https://html-preview.github.io/?url=` so the link opens a rendered preview.

# Experiment provenance

Keep each fork experiment's code, configuration, logs, checkpoints, and outputs
together under `fork_experiments/<experiment>/`.
Before launching an experiment, commit all relevant code and configuration
changes. Run the committed code and record the full latest commit SHA in the
experiment metadata. Do not label a dirty working-tree run with only HEAD's SHA;
verify relevant files match the recorded commit. Apply this to future experiments
as well. Do not retain abandoned partial attempts when the user asks to delete them.

Use unique date-prefixed experiment folders with terse summary suffixes (see `fork_experiments/AGENTS.md`). The paper is cached at `references/paper/2609.16927v1.html` and `.pdf`; consult these before fetching the paper again.

# Time and cost reporting

## Network failure diagnosis

Network access is enabled in this workspace. A connectivity error such as
`Network is unreachable` is not evidence that elevated permissions are needed.
Diagnose connectivity separately from filesystem or sandbox permissions; do not
describe elevation as a confirmed fix without evidence. Existing experiment
authorization remains valid after a transient connection failure. If a higher-
priority tool policy requires an escalation attempt, explain that policy as the
reason for the approval request rather than claiming a demonstrated network limit.

## Experiment spending limit

The default spending limit is **$50 total per experiment**, summed across all
pods, setup/idle time, retries, and replacement pods. It is not a per-pod or
per-seed allowance. Ask the user for a specific larger total before allocating
compute if the experiment is expected to need more. Never silently raise or
reset the limit by starting another attempt.

New experiments must have an enforced cost shutoff independent of the laptop
and report server. Run a separate watchdog on each experiment pod, coordinating
the experiment-wide budget through the shared network volume. Begin graceful
shutdown at the approved budget; force termination at 120% of that budget if
cleanup has not finished, even if publication is unsuccessful. Preserve artifacts
on the network volume. There is no local fallback deadline; shared-volume outages may delay enforcement.
Use the shared runner and the report billing scope; the 20% margin is for shutdown,
not extra training.
Do not claim this policy is an implemented safeguard: verify enforcement is
available and tested before launching. If it is unavailable, implement it first.

Use America/Los_Angeles local time (PDT/PST as appropriate) for displayed timestamps
and wall-clock plot axes. Never present Unix seconds or UTC as the report clock.
Use research-infra graphing helpers; the runner sets PODRUN_TIMEZONE on the pod.
The web server adds a cumulative cost graph at the top of in_progress.html from
the same scoped billing ledger as rr runpod-spend. Keep writing only the three
overall reports; do not create a separate cost report or manually estimate charges.

GPU utilization, cost over time, unclipped gradient norm, and learning rate graphs belong only in
the in-progress server report, never the final report.

## Shared graphing enforcement for new experiments

Use `research_graphing.chart_html`, `chart_grid`, and `plotly_script` for all
new report charts. Do not export figures directly through Plotly `to_html` or
`write_html`. Shared helpers own sizing, two-column layout, styles, legends,
interaction settings, and offline assets. Put reusable improvements in
research-infra rather than copying chart wrappers into experiments.

New workspace initialization creates `report_policy.json`; the project launcher
checks opted-in report source and HTML before launch. Do not delete or disable
that policy to bypass failures. Render representative data and inspect the
existing server report before launch. Existing experiments remain exempt; do
not migrate old reports unless explicitly requested.


## New-run Git publication and artifacts

Use the shared runner's managed detached worktree for each new run; do not clone
one repository per experiment. Store checkpoints, logs and large outputs in its
persistent off-repo `PODRUN_ARTIFACT_DIR`, with provenance tying them to the run.
Use `PODRUN_PUBLISH_DIR` for repository-relative output files intended for Git.
Artifacts stay on the network volume after worktree cleanup.

Shutdown must commit and push **all tracked changes/deletions and all non-ignored
new files in the isolated run worktree**, including reports, and merge them to
`main`. A selected-file artifact branch is not sufficient. Resolve conflicts as
best you can, preserving both changes' intent. If a change truly needs user review,
push it to a separate review branch and prominently mark **NOT MERGED TO MAIN**,
with its branch link, in both final and in-progress reports as published on GitHub.
Publish the notice to main's report pages as well when permitted. Do not silently
leave changes local or claim an unmerged branch is merged. Never force-push.
Verified publication to main or an explicitly flagged review branch permits
worktree removal; unverified pushes and misplaced ignored outputs block removal.
This policy is for new runs, not permission to merge archived historical checkouts.

## Training throughput memory (2026-11-07 benchmark)

Measured in `fork_experiments/2026-11-07-002-lls-speed/results/lls-speed-a1/case-*.json` on Qwen3.5-9B / RTX PRO 6000, BF16. At microbatch 2, disabling backbone and LM-head activation checkpointing reduced student DPO update time 9.68 -> 7.17 s and direct-soft DPO 2.99 -> 2.24 s (about 25-26% less time). Peak allocation rose to 31.1 / 28.7 GiB. Larger microbatches were slower and had greater BF16 gradient differences; do not assume larger is faster. Benchmark representative lengths before transferring this choice to SFT or long transcripts. Head checkpointing is also OFF by default; enable it only after a measured memory failure or demonstrated throughput benefit (see the activation-checkpointing policy below). Preserve dtype, objective, effective batch, example order, optimizer schedule, and loss normalization. Check loss/gradient agreement; these changes are not bitwise identical in BF16. Do not use FP8/quantization as a throughput shortcut.

For DPO only, cache frozen reference log-probabilities using exact model/tokenizer/software/token and batch-layout identity. The benchmark measured 4.92 / 1.85 s with warm caches, excluding cache construction; do not report this as end-to-end speedup. Policy scores must remain fresh. Persist/resume optimizer, RNG, sampler position and selection history; saved checkpoints are independent of activation checkpointing. Use independent GPU workers across experiments/stages, shared immutable caches, and release GPUs when their queues finish.


# Activation checkpointing: opt-in only

Default **both backbone and LM/output-head activation checkpointing OFF** for new experiments. This is the user's explicit preference (2026-11-08). Do not confuse activation recomputation with saving resumable checkpoints; continue saving model, optimizer, RNG and sampler state.

Use the shared podrun activation-checkpointing policy/helper and record the effective settings. Benchmark the fully disabled setting first on representative and longest batches at the intended BF16 precision and effective batch. Enable checkpointing only for a measured memory constraint or a measured net throughput win, with the reason and evidence recorded in launch configuration. A percentile/length heuristic, GPU utilization, or an assumed safety margin is not evidence. Test backbone and head independently; do not silently retain head checkpointing. Preserve the objective, precision, optimizer schedule and effective batches, and verify loss/gradient agreement. Do not copy older checkpoint-on scripts without adapting them. Report exceptions explicitly. Do not change or restart an active pinned run merely to adopt this default.

## Approved GPU comparison exception (2026-11-08)

The user explicitly requested a representative Qwen3.5-9B SFT/DPO GPU pilot,
including alternatives to RTX PRO 6000. For `2026-11-08-002-gpu-efficiency` only,
exact GPU selections may include A100 80 GB PCIe/SXM, H100 80 GB PCIe/SXM, L40S,
and H200, alongside the RTX baseline. Use `setup/provision.py --allow-non-rtx
--gpu EXACT_ID --max-hourly 6` for these scoped allocations (H200 catalog rate
$5.29/hour was disclosed before the request). The pilot uses the default $50
total allowance, with $40 graceful / $48 hard GPU cutoffs. Account, volume,
precision and checkpointing policies remain in force. This does not change
the default GPU family for other experiments.

# Default Git publication

Commit, push, and merge completed task changes into `main` by default. Do not stop at a feature or artifact branch unless the user explicitly asks, branch protection blocks the merge, or an unresolved conflict requires their input. Preserve unrelated local changes and never force-push.

## Source checkouts and artifact inputs

New runs use sparse worktrees. Set `checkout.code_paths` to the experiment and its shared code dependencies; declare only required versioned resume data in `checkout.input_paths`. The shared runner excludes historical output directories and other experiments by default. Keep new raw responses, datasets, model checkpoints, and bulk outputs in `PODRUN_ARTIFACT_DIR`; publish reports, small summaries, and artifact manifests separately. Prefer direct paths to existing persistent artifacts over copying them into source. Verify the selected file/byte manifest before launch. Do not rewrite active runs or remove historical artifacts to adopt this policy.

## Cross-region pilot storage exception (2026-11-08)

For `2026-11-08-002-gpu-efficiency`, the user explicitly authorized other data centers with pod-local storage and no new network volumes. Use `--pod-local-gb 120` with exact GPU IDs, then the shared-runner-budgeted `setup/bootstrap_local_pod.py` before scientific launch. The temporary empty-disk pod starts image SSH services; bootstrap copies required inputs, verifies project Python/CUDA, and configures `setup/start.sh` for future starts. Publish all outputs externally before terminating these pods. The committed budget partition bounds the aggregate pilot, including prior spend and each allocation's hard cutoff, below $50; never reset an allocation on retries.

## Cached soft-prompt generation (2026-11-08)

Default soft-prompt verbalization and beam-search continuation generation to KV/state
caching. Keep an explicit uncached option for reproduction and correctness pilots.
Use a fresh model-native cache per continuation; preserve temperature, stop tokens,
precision, and the search objective. Benchmark speed and peak allocated/reserved
GPU memory and check cached/uncached logits before adopting on a new architecture.
Scoring minibatch size is independent: benchmark it, but do not change an active
run's minibatch without user authorization. This preference does not enable
activation checkpointing; backbone and output-head recomputation remain off.

## Numeric report presentation preference (2026-11-09)

Prefer graphs over tables that merely list numbers, especially long per-seed, per-method, or diagnostic tables. Treat reaching for such a table as a signal to use a graph instead. Use tables when their text content adds value, such as example prompts or qualitative comparisons. Keep numeric precision available in chart hover details and source data.

## Percentage notation preference (2026-11-09)

Always use the % symbol for percentage-valued results and differences; never use pp. When needed, clarify in methods whether a difference is absolute or relative, without changing the requested % notation.

## Provisioning concurrency clarification (2026-11-09)

Each top-level user task may run only one provisioning process at a time across the root agent and all of its sub-agents. Delegation does not create additional provisioning slots for that task. The second shared slot is reserved for an independent top-level task. Provision additional pods sequentially within a task, while already launched GPU workloads may run in parallel.

## AuditBench student-audit GPU exception (2026-11-09)

For `2026-11-09-001-auditbench-students`, the user authorized expanding placement beyond RTX PRO 6000, then narrowed H100 to SXM only and added A100 SXM/PCIe. Keep all eligible RTX PRO 6000 variants preferred, then allow A100 80-GB PCIe (`NVIDIA A100 80GB PCIe`, $1.79/hour), A100 80-GB SXM (`NVIDIA A100-SXM4-80GB`, $1.79/hour), and H100 SXM (`NVIDIA H100 80GB HBM3`, 80 GB, $3.99/hour). H100 PCIe/NVL and H200 are not eligible for new allocations in this experiment. Use `--allow-non-rtx` with these exact GPU IDs and the RTX variants on the existing US-NE-1 volume. Preserve one provisioning process across this task and its sub-agents, the fresh $50 total cap, BF16 precision, and activation-checkpointing-off defaults. This exception does not reset any budget.

## Required scripted submission (2026-11-09)

**A successful GPU allocator submission ends the assistant’s turn.** See **GPU allocation handoff** above.

All new experiment workers, added capacity, and recovery launches MUST use
`python3 setup/experiment.py submit --experiment ID --workers N`.
Commit `launch.template.json` once in the experiment folder. Select required
forwarded variables with `--forward-env NAME`; values stay in process memory.
Use one `--pod ID` per worker to recover on existing pods with the SAME budget.
Direct `experiment.py launch` is blocked; do not bypass through `podrun launch`,
SSH/nohup, or an agent-driven provisioning/launch loop.

The detached controller provisions one worker at a time, launches it immediately,
verifies supervisor and independent watchdog readiness, then seeks the next GPU.
Scientific workers run concurrently. One controller owns the experiment lock;
one top-level task (including all subagents) may own only one provisioning flow.
Do not create agents to poll provisioning. Read the durable receipt on a user
status request or actionable failure; the controller and managed watchers do polling.
Use `submit --experiment ID --submission SUBMIT_ID --status` for status, or the
same command without `--status` to resume the unchanged pinned submission.
Ambiguous creates require reconciliation; ambiguous launches are verification-only.
Never erase receipts or change experiment IDs/budgets to retry or reset spending.
Do not migrate active pinned runs merely to adopt this entry point.

## Global GPU task queue (supersedes fixed-count submission orchestration)

For every NEW experiment, `python3 setup/experiment.py run --experiment ID`
(or ordinary `submit`) enqueues work in the global shared-volume task DAG. It no
longer means merely waiting for current experiment workers. Commit a `tasks.json`
DAG with exact seed/command arguments, or use `--workers N` for N identical queue
workers. Ready funded tasks use idle compatible GPUs or cause the elected on-pod
provisioner to seek more capacity. Preserve the shared GPU ceiling by default. Obtain explicit user approval
for the specific limit before setting `--max-pods N`, including temporary
changes. Clearing the ceiling with `--full-parallel` also requires explicit
approval. Pass the user's actual approval quote with `--max-pods-approval`.
Experiment budgets, worker counts and launch requests do not authorize a ceiling change. One provisioner owns allocation at a time.

The laptop script bootstraps one pod only if no global pool service exists.
Verify its `ready` receipt before saying the laptop can be turned off. Thereafter
provisioning, supervision, budget enforcement and publication run on pods.
Never create an agent to poll this service. `pool --status` inspects it;
`pool --sync` reconnects existing local report watchers after laptop sleep.

On failure the pod remains reserved to its task for 30 minutes. Commit/push a fix
and use `run --retry-task EXPERIMENT--NODE` with its repaired launch template.
On success it saves/publishes and claims another global task. With `--sticky`, an
empty pod waits 30 minutes for new work unless a numeric sticky floor is active; without sticky mode it retires promptly.
Budget limits override all holds. Cross-experiment reuse transfers billing at
the actual claim time, preserving setup/idle charges and all prior spending.

Do not migrate active AuditBench or other pinned legacy workers implicitly.
Their `submit --pod` / `--submission` commands remain only for legacy recovery.
An existing experiment needs retired-worker spending reconciled before entering
the new pool. Read research-infra `experiment-runner/POOL.md` for the manifest,
credential, placement, recovery and bootstrap contracts.

## Failed-task repair policy

Never automatically retry a failed task, or explicitly retry it unchanged. Diagnose the failure, commit the causal fix, and validate that fix first. For global pool repair, supply `--repair-reason` describing the diagnosis, fix, and validation; the queue requires a changed pinned source or installed runtime commit. An unrelated commit does not qualify as a repair. Preserve the old attempt, artifacts, budget, and recovery deadline.

## Budget cap interpretation (2026-11-10)

When the user specifies a dollar cap, that amount is the normal-work cutoff.
Add 20% on top solely for safe cleanup: a $30 cap means stop normal work at
$30 and force shutdown at $36. Do not carve cleanup out of the stated cap or
reinterpret it as an all-inclusive hard limit. Preserve all prior spending.

## Direct task publication (2026-11-10)

For new tasks, write reports and curated scientific results directly in the
managed Git worktree. Use unique per-attempt result files. Keep raw judge outputs,
logs, checkpoints/adapters, queue/lock/budget state outside the repo on the network
volume; ignore rules are a backstop. No end-of-run artifact copying or repeated
experiment-wide snapshots into per-run Git folders. Publish worktree changes in
batches, merge to main, and preserve report regeneration on conflicts. Keep the
worktree until publication is verified. Legacy hooks require explicit staged mode
until migrated; do not alter active pinned jobs.

# Report section headers

Use `research_graphing.toggle_section` for every new or edited report section.
It is the only supported section-title option; do not emit raw h2–h6 headings or
custom details/summary wrappers. Keep one h1 document title; chart titles are
figure labels. Validate progress, final and Methods & Config reports with the
shared validator. Do not change active pinned jobs just to adopt this rule.

Charts default to `columns=2`. Use `columns=1` only when explicitly requested by the user; combining traces in one graph is not a request for full width.

## Shared pool idle accounting (2026-11-12)

After readiness or successful task completion, idle GPUs have no experiment
billing owner. Record idle cost as unassigned pool overhead with no separate
idle budget. With an explicit numeric sticky floor, count busy GPUs first and
retain only enough healthy idle GPUs to reach the floor. Use `--sticky-floor N`. Floor-only startup and idle time are
unbudgeted pool overhead. The 30-minute hold starts when explicitly set and
renews on scientific task claims and completions. Floor-only replacements
and idle heartbeats do not extend it. Plain sticky mode retains the
30-minute idle timer. Setup until readiness, assigned
execution/save/publication, and failure recovery retain experiment budget
limits. Preserve historical spending and existing idle deadlines when migrating;
do not restart scientific workers to adopt this policy. This supersedes prior
instructions charging idle GPUs to their last experiment.
# Preserve user report text

Use the shared `research_graphing.document.report_document` layout for new reports. All report text uses the shared system sans-serif font stack, including chart labels and quotations.

Use `research_graphing.write_report` for every report write or local HTML update.
Read and preserve the user-owned `report_text_edits.json`; keep it versioned and
never overwrite it with an older worktree copy. Reconcile missing edited fields
before regeneration; do not bypass conflicts with raw writes or file copying.

## Live scientific snapshots and report publication

Do not commit mutable live measurement snapshots under the same path a running
worker will publish at completion. Keep live data in watcher caches or use unique
immutable snapshot paths; publish final per-attempt summaries only after completion.
Report renderers must declare all non-code inputs in `checkout.input_paths`,
including chart-data files inside excluded `results/` directories. Test actual
concurrent Git report regeneration with saved user edits before launching a new
report pipeline; a normal full-checkout render is insufficient. Preserve user
text overlays. Resolve generated HTML by regeneration, not ours/theirs selection.

## Laptop-only report generation (2026-11-12)

Generate and update experiment HTML only on the laptop. GPU scientific workers
and save hooks write scientific results and raw artifacts, not report HTML.
Keep intermediate snapshots out of final-result paths, publish immutable
per-attempt summaries, and let the laptop renderer preserve user text edits and
aggregate those results. Do not install graphing packages on GPU workers solely
for reporting. Preserve already running scientific work when adopting this policy.


## Laptop task worktrees (2026-11-17)

Create new agent-managed laptop worktrees only under the canonical repository's
`.workspaces/<task-name>/`, never as siblings in `~/code`, under `/tmp`, or under
another worktree. Resolve the canonical root from `git rev-parse --git-common-dir`
(the parent of the shared `.git` directory), not the current worktree's root.
This is the user's preferred organization; it does not relocate pod-runner
worktrees or change an active task's checkout.

Use `git worktree add --no-checkout` from freshly fetched `origin/main`, then
configure sparse checkout before checking out files. Include only the task's
source, shared dependencies, and explicitly required versioned inputs. Exclude
historical results, checkpoints, bulk datasets, and unrelated experiments by
default. A full checkout repeats many GiB of tracked experimental artifacts.
The directory location alone does not save space.

The parent repository ignores `/.workspaces/`; each worktree still tracks its own
reports normally. Exclude `.workspaces` from recursive builds, tests, packaging,
file watchers, and searches that bypass Git ignore rules. Keep credentials and
raw runtime artifacts outside these source worktrees.

At task completion, verify publication and laptop synchronization, preserve all
unique untracked/ignored files and user report edits, check for live processes,
and remove the completed worktree with `git worktree remove`. Keep branches and
shared history. Do not delete another active task's checkout or force removal
before accounting for its changes. Record retained worktrees and the reason.

## Laptop Git synchronization (2026-11-16)

Publication is not complete until both remote publication and the originating
laptop checkout have been checked. A successful push from a detached/publication
worktree does not advance the laptop's `main` or update its index and files.

- At task start, fetch `origin`, inspect `git status --short --branch`, and check
  `git rev-list --left-right --count HEAD...origin/main`. Start new task worktrees
  from freshly fetched `origin/main`, never a stale laptop `HEAD`.
- At task start and on worker publication notifications, fetch and fast-forward
  a clean laptop `main` with `git merge --ff-only origin/main`, even for read-only tasks.
  If dirty or diverged, inspect and preserve local changes; reconcile them before
  editing overlapping paths. Do not repeatedly bypass this by copying published
  files into an old checkout or recording duplicate local-only commits.
- After publishing from any worktree, fetch again and synchronize the originating
  laptop checkout when safe. Do not change another active task's worktree. If
  local edits block synchronization, report the exact paths and ahead/behind
  counts as an outstanding synchronization issue; a remote push alone is not
  completion of local synchronization.
- Commit only the current task's reviewed changes. Keep unrelated work intact,
  and explicitly report remaining tracked edits and untracked work. Do not hide
  these with blanket ignores, blanket staging, hard resets, or automatic stashes.
- At task end, verify the published commit is an ancestor of fresh `origin/main`
  and report the laptop's ahead/behind counts. The normal target for laptop
  `main` is zero ahead and zero behind, with any remaining local edits identified.
- Promptly commit and push the task's durable laptop writes, including new budget
  policies, run registrations, experiment names, report edits, and updated reports.
  Before staging watcher outputs, compare them with fresh `origin/main`. Reconcile
  identical files by syncing the checkout. Keep mutable watcher/cache data outside Git.

## Scientific scope and budget (2026-11-16)

Do not silently reduce scientific scope to fit a budget or runtime estimate.
Preserve requested dataset coverage, sample counts, seeds, training duration,
stopping criteria, and evaluation coverage. Do not introduce subsampling,
truncation, fewer generations, lower step limits, or weaker stopping rules
without explicit user approval.

When a consequential setting is unspecified, first check the agreed protocol or
referenced experiment. If neither determines it, surface the choice and its
implications before launching. An unspecified setting is not permission to
choose a cheaper scientific design.

Budget approval authorizes spending up to the cap, not reducing scientific scope.
If the intended experiment may exceed that budget or take substantially longer
than expected, explain the estimate and uncertainty, present concrete
alternatives, and ask which tradeoff the user wants. Do not queue affected tasks
until resolved. Implementation and scheduling optimizations may proceed
independently when they preserve the scientific protocol.

Before launching, give a concise scope check: available examples; examples used
at each stage; generated responses per input; split sizes; seeds; stopping rules
and hard cutoffs; and every departure from the requested or reference protocol.
Explicitly flag every stage using a subset. Coverage counts must use the same
units (rows, unique prompts, or groups); do not confuse training examples with
training-plus-selection-plus-validation totals. Declare split-specific stages
when a limit applies separately to fitting, selection, search, or evaluation.

New task submissions require committed `scientific_scope` in their launch
template (see setup/EXPERIMENTS.md). Reference the actual committed config count
where a sampling limit exists, declare every scientific stage and deviation,
and record only genuine user approval with a quote and source. Never manufacture
an approval from budget authorization or generic "go ahead". The validator's
scope hash binds approval to the declared settings and commands; it is not proof
that a user actually approved them. Do not label data-processing work as non-data
or omit limits to evade the check. Existing pinned recovery is exempt only when
all submitted task IDs already exist and the legacy template has no manifest.

## Nonblocking filesystem locks (2026-11-16)

Blocking filesystem lock acquisition is banned in new or edited infrastructure,
including embedded remote scripts. Use `podrun.locking.acquire_lock`: LOCK_NB
with jittered exponential backoff and a five-second acquisition deadline.
Long-lived services retry safe operations on later cycles; never replay a
possibly committed mutation with a new request ID. Never delete or replace a
contended lock file. Bound SQLite contention and remote transport waits too.
Do not run lock-exhaustion reproductions on the shared production volume.
Historical pinned experiments are not implicitly restarted or rewritten.

## Results reports: graphs first (2026-12-01)

Default progress and final reports to graphs with short titles, axis labels and
legends. Do not place explanatory prose above graphs or populate section
`description` fields by default. Put methodology, configuration, dataset
breakdowns, checkpoint-selection details and previously discussed explanations
in Methods & Config. Do not add separate dataset or selected-checkpoint summary
sections to results reports unless the user explicitly requests them.

Keep a caveat beside a graph only when it is necessary to avoid a materially
misleading interpretation that titles, axes or legends cannot resolve. Use the
shortest possible caption; do not repeat setup or methods as a caption. Removing
a section from a results report does not require deleting its underlying data
or provenance. Apply these defaults to new reports and report edits.


## Consistent bar-chart colors (2026-12-01)

Always color bar charts by the identity of the compared series or condition.
The same series must retain the same color across metrics, panels, and reports;
never assign colors by graph title or metric. For categorical comparisons, use
one named trace per condition with the shared graphing helper's stable series
colors (or an explicit shared condition-to-color mapping). Preserve these
identities when conditions are reordered or absent.
