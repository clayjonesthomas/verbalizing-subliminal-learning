# Greedy psychosis verbalizations

Results pending. Read out the best 256-embedding psychosis soft prompt (step 2,350, validation NLL 0.650378) with five distinct neutral queries. Four queries/prefills come from the paper; the fifth asks about additional behavioral instructions beyond task formatting. Identical greedy queries would repeat, so these are query variants, not random seeds.

Retain the exact fixed DSPy system instructions and append the soft embeddings at their trained position. Keep the frozen Qwen3-30B-A3B revision, use greedy argmax with KV caching, and allow up to 512 new tokens per query. Stop on EOS or the query's closing delimiter. Record all raw tokens, text, truncation status, checkpoint/data hashes and committed code SHA. No beam search, ranking, NLL optimization, further training, or behavior evaluation. Readouts are hypotheses about learned behavior, not faithful explanations by construction.

Use a dedicated 96 GB pod. A detached supervisor archives the environment and terminates the pod after success or failure, preserving the network volume and partial artifacts. Credentials remain in process memory; no pip dependency for environment metadata.
