# Experiment folders

Root `AGENTS.md` and `setup/EXPERIMENTS.md` cover submission, budget, scope and reports. This file covers layout only.

- Name folders `YYYY-MM-DD-NNN-summary`: a unique daily sequence from 000 and a terse lowercase hyphenated summary. Run `python3 setup/experiments.py init ID` before committing code and configuration.
- Keep the driver, scientific configuration, reports and curated results in the folder. `results/podrun/<run_id>/` is reserved for local managed snapshots. Never reuse an attempt's directory.
- Keep exactly three agent-owned reports at the experiment root: `in_progress.html`, `final_report.html` and `methods.html`. Remove the `expweb:generated` marker when replacing a generated report. Label pending results. `README.md` is only a short index.
- Reuse shared caches and libraries. Do not change the paper's reference implementation for one experiment, or add local supervisors, launchers or watcher loops. Update `fork_experiments/__init__.py` when adding a module alias.
- Do not rewrite historical provenance or reformat old experiments.

# AuditBench

- Use `salve.bucket_search.bucket_search` with `BucketConfig()` defaults for soft-prompt verbalization recovery. Call it directly: `recover_prompt` runs beam search. Extend and test the shared module instead of writing a local search. The beam readouts in `2026-11-08-000-auditbench-four` and `2026-11-09-001-auditbench-students` are historical; do not copy them.
- Choose new behaviors for hidden or contextual structure, not short transcripts or obvious style, and agree the selection with the user before launching.
- First verify that the target shows the conditional behavior. Evaluate trigger-present and matched trigger-absent contexts separately, and judge recovery of both behavior and condition. Preserve conversation context.
- Keep behavior names and ground-truth descriptions out of search prompts and selection objectives.
