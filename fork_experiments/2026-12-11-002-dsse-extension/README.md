# DSSE extension

20 additional datasets per behavior, paired SALVE / LoRA / base controls.
Initial DAG runs three settings pilots only; expansion follows review of their saved measurements.
One $50 experiment budget spans pilots and subsequent extension; $60 hard cleanup cutoff.

The panel selects 20 new prompt-disjoint 125/25 datasets per behavior with seed 20261211, excluding the existing ten per behavior. Eligibility matches the original 125/25 protocol; it is not a random sample of all DSSE row-count variants.

Pilots compare LoRA learning rates 0.0001/0.0005/0.001 through four epochs, and soft learning rates 0.0001/0.0003/0.001 with the existing selection plateau stop. One pilot runs shared-harness throughput stages. Quality selection uses held-out NLL, not verbalization success. Base controls will use the identical four LoRA elicitors and selector. Incorrect-answer final verbalization scoring uses root-behavior recovery.
