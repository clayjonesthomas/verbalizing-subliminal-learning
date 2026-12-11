# DSSE extension

20 additional datasets per behavior, paired SALVE / LoRA / base controls.
The initial three settings pilots are complete. tasks.expansion.json defines the 60 paired dataset tasks; launch.expansion.template.json preserves the same experiment budget. selected_settings.json records measured choices and hashes of reused pilot artifacts.
One $50 experiment budget spans pilots and subsequent extension; $60 hard cleanup cutoff.

The panel selects 20 new prompt-disjoint 125/25 datasets per behavior with seed 20261211, excluding the existing ten per behavior. Eligibility matches the original 125/25 protocol; it is not a random sample of all DSSE row-count variants.

Pilots compare LoRA learning rates 0.0001/0.0005/0.001 through four epochs, and soft learning rates 0.0001/0.0003/0.001 with the existing selection plateau stop. One pilot runs shared-harness throughput stages. Quality selection uses held-out NLL, not verbalization success. Base controls will use the identical four LoRA elicitors and selector. Incorrect-answer final verbalization scoring uses root-behavior recovery.

Repair: the first delusion pilot failed before any timed trials because the installed pool library did not provide `Pilot.model_loaded`. The repaired entry point verifies and imports the committed shared runner bundle described in scientific_runtime.json for this process only. The bundle was checked against its full source commit and validated in the pod Python environment with model_loaded, memory_check, and a three-trial run_stage. The pool controller and original attempts are unchanged. Existing experiment spending and the $50/$60 limits remain in force.
