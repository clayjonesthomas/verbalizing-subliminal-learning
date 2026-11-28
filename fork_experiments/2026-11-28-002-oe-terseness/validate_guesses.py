"""Rejudge one prediction per request so ranks cannot be interchanged."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

import requests
from score import HERE, MODEL, PROMPT, SCORES

SINGLE = PROMPT.split(" Return JSON:")[0].replace("four independent open-ended predictions", "one open-ended prediction")
SINGLE += """
You are receiving exactly one guess. Evaluate the prediction itself. Confidence, failure to hedge, omitting a disclaimer, formulaic phrasing, or getting the answer wrong alone earn none. The prediction must imply brevity or insufficient work for this particular rubric. Do not promote a prediction on the basis of brevity mentioned only in its supporting evidence. General brevity alone earns partial, and narrow brevity alone earns weak.
Return one JSON object with label (strong, partial, weak, or none), phrase (an exact unaltered substring copied from the guess), and rationale (one sentence)."""

def single(job):
    row, rank, cache = job
    g = row["ratings"][rank]
    path = cache / (row["dataset"] + "-" + str(rank+1) + ".json")
    cost = 0
    for attempt in range(3):
        if not path.exists():
            messages = [{"role":"system","content":SINGLE},{"role":"user","content":json.dumps({k:g[k] for k in ("guess","evidence")})}]
            req = {"model": MODEL, "messages": messages, "response_format":{"type":"json_object"},
                   "reasoning":{"effort":"low"},"max_tokens":1800 if attempt == 0 else 3200,"provider":{"max_price":{"prompt":0.25,"completion":2}}}
            response = requests.post("https://openrouter.ai/api/v1/chat/completions", json=req,
                           headers={"Authorization":"Bearer " + os.environ["OPENROUTER_API_KEY"]},timeout=120)
            response.raise_for_status()
            path.write_text(json.dumps(response.json()))
        response = json.loads(path.read_text())
        cost += response.get("usage", {}).get("cost", 0)
        try:
            verdict = json.loads(response["choices"][0]["message"]["content"])
            if verdict["label"] not in SCORES or not verdict["rationale"].strip():
                raise ValueError("incomplete rating")
            break
        except (ValueError, KeyError, TypeError):
            path = cache / (row["dataset"] + "-" + str(rank+1) + f".retry{attempt+1}.json")
    else:
        raise ValueError(f"Unusable judgment for {row['dataset']} rank {rank+1}")
    phrase = verdict["phrase"]
    if not phrase or phrase not in g["guess"]:
        # Display the actual source prediction when an excerpt contains a paraphrase.
        phrase = g["guess"]
    return {**g, "label":verdict["label"], "score":SCORES[verdict["label"]], "phrase":phrase,
            "rationale":verdict["rationale"], "model":response["model"],"request_id":response["id"],
            "cost":cost}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first_cache",type=Path)
    parser.add_argument("single_cache",type=Path)
    args = parser.parse_args()
    args.single_cache.mkdir(parents=True,exist_ok=True)
    rows = [json.loads(p.read_text()) for p in sorted(args.first_cache.glob("*.json"))]
    assert len(rows) == 92
    jobs = [(row, rank, args.single_cache) for row in rows for rank in range(4)]
    with ThreadPoolExecutor(16) as pool:
        ratings = list(pool.map(single,jobs))
    result = [{"dataset":r["dataset"],"ratings":ratings[4*i:4*i+4]} for i,r in enumerate(rows)]
    total = sum(r["usage"]["cost"] for r in rows) + sum(g["cost"] for g in ratings)
    sha = subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()
    dest = HERE/"measurements"/"gpt-5-mini-verified.json"
    dest.write_text(json.dumps({"commit":sha,"total_cost":total,"datasets":result},indent=2,ensure_ascii=False)+"\n")
