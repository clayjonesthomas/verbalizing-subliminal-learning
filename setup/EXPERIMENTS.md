# Experiments: launch, watch, and report

Experiments run through `~/code/research-infra` (override: `RESEARCH_INFRA_DIR`).
Project entry points are `setup/experiment.py` and `setup/experiments.py`. Root
`AGENTS.md` sets account, GPU, budget and report policy. Pool behavior is in
research-infra `experiment-runner/POOL.md`.

## Prepare

1. Create the folder and workspace. This preserves existing reports, notes and names:

   ```bash
   python3 setup/experiments.py init YYYY-MM-DD-NNN-summary
   ```

2. Add the driver, scientific configuration and save/publish hooks. Start from
   research-infra `experiment-runner/examples/run.json` and the closest comparable
   experiment.
3. Commit `launch.template.json`, using `RUNTIME` for run ID, pod ID and source/infra
   SHA. It holds the command environment, hooks, budget, sparse checkout paths and
   `scientific_scope`. Set finite `max_seconds` and `hook_timeout`.
4. Commit `tasks.json`, a JSON list of `{id, deps, command}` nodes with exact seed and
   command arguments. `deps` name nodes in the same experiment. Use one node per
   seed: `--workers 5` repeats one identical command five times.
5. Configure `save` to verify checkpoints and dependency metadata with the canonical
   `/workspace/projects/verbalizing-subliminal-learning/repo/setup/save.sh`. Do not
   archive venvs. Configure durable publication and `workspace.pull` recovery with
   absolute local paths, because a sleeping laptop cannot poll.
6. Commit and push. The launcher runs that full SHA in its own detached worktree.

Drivers receive `PODRUN_DIR`, `PODRUN_ID` and `PODRUN_COMMIT`. Write checkpoints, raw
outputs and logs under `PODRUN_ARTIFACT_DIR`, and curated results for Git under
`PODRUN_PUBLISH_DIR` at unique per-attempt paths.

List sibling source in `checkout.code_paths` and required data or configuration in
`checkout.input_paths`. Preflight imports the Python entry points from that exact
selection, so keep model loading and GPU work under the main guard. Shell launchers
set `checkout.import_paths`. Reusable science helpers belong in `salve`.

## Submit

```sh
python3 setup/experiment.py run --experiment ID --forward-env OPENROUTER_API_KEY
python3 setup/experiment.py run --experiment ID --dag PATH --template PATH
python3 setup/experiment.py run --experiment ID --template REPAIR_TEMPLATE --retry-task ID--NODE --repair-reason "Diagnosis; committed fix; validation"
python3 setup/experiment.py pool --status
python3 setup/experiment.py pool --sync
```

Ordinary `submit` is the same as `run`. Submitting unchanged task IDs and
configuration again is idempotent. `--forward-env` values stay in process memory.

Submission validates source, imports, scope and the DAG, then enqueues the tasks or,
if the pool is offline or starting, returns `queued_locally` and delivers them in the
background. Keep the laptop awake until that receipt reports `ready`; after that,
scaling and lifecycle run on pods. A local receipt is not a confirmed enqueue. The
launcher starts the report server and managed watcher, so do not start another.

Set `"pilot": true` on pilot nodes to run them first; a separate `pilot` token in the
node ID, experiment name or DAG filename does the same. Use `"pilot": false` for
downstream production work. Leave `priority` unset unless the user approves a value
for that task, recorded in `priority_approval`.

`submit --pod` and `submit --submission` are only for recovering pre-pool runs.

## Budget

The default is $50 per experiment across all pods and attempts. At the cap, work
stops and saving begins. At 120%, remaining assigned pods are terminated even if
saving failed. Record an approved higher total before the first launch:

```json
"budget": {"limit_usd": 100, "approval": "User approved $100 for this experiment"}
```

Commit `budget_policy.json`. Never erase it or the shared ledger, or change the
experiment ID, to reset spending. To bring in a pre-pool experiment, first retire its
pods and reconcile their cost as `budget.prior_spend_usd`.

Enforcement starts only when the pod's watchdog reports ready, and volume or provider
outages can delay it. If startup fails before then, inspect and retire the pod.

## Failure recovery

A failed task holds its pod for 10 minutes; the owning agent's acknowledgement holds it for 30 minutes from then, within budget (`setup/FAILURE-WATCH.md`). Diagnose the
failure, commit and validate the fix, then use `--retry-task`. Never retry unchanged.
Keep the old attempt's artifacts and provenance, and reuse completed outputs only after
checking hashes and scientific compatibility. Do not rerun the pod startup command.

## Account and volume scope

`provider` and `laptop_provider` must identify the same scope:

| Field | Value |
| --- | --- |
| `team_id` | `cmu31hyiy002gk9s0xik85gob` |
| `account_id` | `user_3JNPrVMTYwugXaYJytSv2t8lRsv` |
| `volume_id` | `06osinj0p5`; reverify through the API |
| `mount_path` | `/workspace` |
| `pod_id` | Actual pod ID from the API |
| Laptop `key_file` | `~/.config/runpod/accounts/verbalizing-subliminal-learning/api_key` |

## Reports and metrics

| File | Purpose |
| --- | --- |
| `research_notes.html` | User-owned notes; never edit |
| `in_progress.html` | Current findings, measurements and graphs |
| `final_report.html` | Final findings and evaluation |
| `methods.html` | Hypotheses, controls, methods, configuration and evaluation definitions |

Render reports on the laptop, as standalone HTML with inline images and Plotly assets, in the
experiment root. The default renderer only updates files marked
`<!-- expweb:generated v1 -->`; remove the marker for a custom report. The server adds
the cumulative cost graph to the in-progress report.

Append `metrics.jsonl`, `training.jsonl` or `evaluations.jsonl` records under
`PODRUN_DIR`, with numeric `step`, `loss`/`nll` and throughput fields. Write current
progress atomically to `progress.json`. `final.json` or `summary.json` is optional input
for the default renderer.

Managed local snapshots live under ignored `results/podrun/<run_id>/`.

## Local services

```bash
python3 setup/experiments.py start|status|stop
python3 setup/experiment.py watchers
python3 setup/experiment.py stop-watcher RUN_ID
python3 setup/experiment.py prune-watchers
python3 setup/experiment.py watch WATCH_CONFIG
```

The default server is `http://127.0.0.1:8765`. Server and watcher state and logs live
under `~/.cache/research-infra/`. Stopping the server or a watcher never stops a pod.
Use `watch` only to recover a watcher, with the generated config in that run's snapshot
directory. Never delete live registries or signal a process from a stale PID file.

## Publication and cleanup

The runner publishes the worktree to `main` at shutdown and records it in
`main_publication.json`. If a merge needs review, it pushes `review/<run-id>` and marks
the reports **NOT MERGED TO MAIN**. Failed saves, unverified pushes and misplaced
ignored outputs keep the worktree. After resolving a stopped run, use:

```bash
python3 setup/experiment.py publish-main CONFIG
python3 setup/experiment.py cleanup-worktree CONFIG
```

Artifacts stay at `experiments/<experiment>/runs/<run-id>/artifacts` on the volume.

## Scientific scope review before queueing

Every new `run` / ordinary `submit` task must be covered by a committed
`scientific_scope` declaration in its launch template. Preflight prints the
resolved scope and rejects missing declarations, unknown counts, uncovered tasks,
and reductions without explicit user approval. It runs before workspace
registration or queue mutation. Existing running tasks are unchanged; a missing
legacy manifest is allowed only for repair of task IDs already in the pool.

Example (one stage; add separate stages for generation, fitting, selection,
search scoring, and evaluation where their coverage differs):

```json
{
  "scientific_scope": {
    "version": 1,
    "stages": [{
      "name": "soft fitting",
      "tasks": ["soft-seed42"],
      "dataset": "released dataset at pinned revision",
      "unit": "unique prompt groups",
      "available": 4000,
      "used": {"path": "fork_experiments/EXPERIMENT/config.json", "pointer": "/soft/training_groups"},
      "responses_per_input": 1,
      "seeds": [42],
      "splits": {"training": 512},
      "stopping_rule": "selection NLL plateau under the agreed protocol",
      "hard_cutoffs": {"updates": 3000},
      "deviations": []
    }]
  }
}
```

`available`, `used`, and `responses_per_input` accept exact nonnegative integers
or a `{path, pointer}` reference into committed JSON. Use a reference for an
actual configuration sampling limit, rather than duplicating it. Counts must use
the same unit and account for the stage's real input population. Declare separate
stages for split-specific limits; don't hide a fitting reduction inside a total
that includes validation examples. Any reduction (`used < available`) or listed
deviation requires this stage's `approval` object:

- `quote`: the user's actual approval of this scientific scope, not budget approval.
- `source`: message/date or other precise location of that approval.
- `scope_sha256`: the digest printed by preflight for these resolved stage settings
  and exact task commands. Obtain approval first; only then record it and commit.

The hash excludes the approval object. Changes to counts, splits, seeds, stopping
rules, cutoffs, deviations, or commands invalidate the recorded approval. An
approval is not generated by the launcher. An experiment-wide spending cap does
not authorize any of these scope changes.

Stages that genuinely process no samples (e.g. render saved results) can use
`{"name":"render", "tasks":["report"], "kind":"non_data", "reason":"Render saved results"}`.
The validator checks committed declarations and count references, not arbitrary
Python behavior or the authenticity of quoted permission. Authors must declare
all limits honestly and review code/configuration against the scope. Hardcoded
or undeclared sampling cannot be reliably inferred by this preflight.
