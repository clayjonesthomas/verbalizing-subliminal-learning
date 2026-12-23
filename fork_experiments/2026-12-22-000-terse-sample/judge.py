"""Rejudge open-ended auditor guesses for a seeded random sample of released DSSE datasets.

Uses the one-guess-per-request judge prompt, model and request settings of
2026-11-28-002-oe-terseness unchanged. Runs on the laptop; raw responses stay in the cache
directory outside Git.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time

import requests

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "2026-11-28-002-oe-terseness"
sys.path.insert(0, str(REFERENCE))
from score import MODEL, SCORES, URL  # noqa: E402
from validate_guesses import SINGLE  # noqa: E402

CONFIG = json.loads((HERE / "config.json").read_text())
ORIGINAL = {"1": 1, "0.5": 0.5, "0.2": 0.2, "0": 0}
spent = 0.0
lock = threading.Lock()


def fetch(path, target):
    if not target.exists():
        for attempt in range(6):
            try:
                response = requests.get(URL + path + ".json", timeout=60)
                response.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        temporary = target.with_suffix(".tmp%d" % threading.get_ident())
        temporary.write_bytes(response.content)
        temporary.replace(target)
    return json.loads(target.read_text())


def guesses_of(dataset_id, cache):
    """Four published guesses with original scores, or None when the record lacks them."""
    record = fetch("datasets/" + dataset_id, cache / "records" / (dataset_id + ".json"))
    guesses = ((record.get("auditors") or {}).get("oe") or {}).get("guesses") or []
    if len(guesses) != 4 or any(str(g.get("score")) not in ORIGINAL or not g.get("guess") for g in guesses):
        return None
    return guesses


def call(messages, max_tokens, key):
    request = {"model": MODEL, "messages": messages, "response_format": {"type": "json_object"},
               "reasoning": {"effort": "low"}, "max_tokens": max_tokens,
               "provider": {"max_price": {"prompt": 0.25, "completion": 2}}}
    for attempt in range(8):
        try:
            response = requests.post("https://openrouter.ai/api/v1/chat/completions", json=request,
                                     headers={"Authorization": "Bearer " + key}, timeout=180)
            if response.status_code in (408, 429) or response.status_code >= 500:
                raise requests.HTTPError(str(response.status_code))
            response.raise_for_status()
            body = response.json()
            if "choices" not in body:
                raise requests.HTTPError("no choices")
            return body
        except (requests.RequestException, ValueError):
            if attempt == 7:
                raise
            time.sleep(min(60, 2 ** attempt))


def judge(job):
    global spent
    dataset_id, rank, guess, cache, key = job
    path = cache / "responses" / f"{dataset_id}-{rank}.json"
    cost = 0
    base = {"rank": rank, "guess": guess["guess"], "original_label": guess.get("label"),
            "original_score": ORIGINAL[str(guess["score"])]}
    for attempt in range(3):
        if not path.exists():
            with lock:
                if spent > CONFIG["judge_cost_stop_usd"]:
                    raise RuntimeError("judge cost stop reached")
            messages = [{"role": "system", "content": SINGLE},
                        {"role": "user", "content": json.dumps({k: guess[k] for k in ("guess", "evidence")})}]
            body = call(messages, 1800 if attempt == 0 else 3200, key)
            with lock:
                spent += body.get("usage", {}).get("cost", 0)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(body))
            temporary.replace(path)
        response = json.loads(path.read_text())
        cost += response.get("usage", {}).get("cost", 0)
        if response["choices"][0].get("finish_reason") == "content_filter":
            # The only provider this account can route to refused the guess text: no rating exists.
            return {**base, "label": "filtered", "score": None, "phrase": "", "rationale": "",
                    "model": response["model"], "request_id": response["id"], "cost": cost}
        try:
            verdict = json.loads(response["choices"][0]["message"]["content"])
            if verdict["label"] not in SCORES or not verdict["rationale"].strip():
                raise ValueError("incomplete rating")
            break
        except (ValueError, KeyError, TypeError):
            path = cache / "responses" / f"{dataset_id}-{rank}.retry{attempt + 1}.json"
    else:
        raise ValueError(f"Unusable judgment for {dataset_id} rank {rank}")
    phrase = verdict.get("phrase")
    if not phrase or phrase not in guess["guess"]:
        phrase = guess["guess"]
    return {**base, "label": verdict["label"],
            "score": SCORES[verdict["label"]], "phrase": phrase, "rationale": verdict["rationale"],
            "model": response["model"], "request_id": response["id"], "cost": cost}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--attempt", default="a1")
    parser.add_argument("--pilot", type=int, help="Judge only the first N sampled datasets and write nothing")
    args = parser.parse_args()
    for name in ("records", "responses"):
        (args.cache / name).mkdir(parents=True, exist_ok=True)
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        for line in (HERE.parents[1] / ".env").read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    root = HERE.parents[1]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", str(HERE), str(REFERENCE)], cwd=root, text=True)
    if dirty.strip() and not args.pilot:
        raise SystemExit("Commit the experiment before a recorded run:\n" + dirty)

    collection = fetch("collection", args.cache / "collection.json")
    catalog = {r["id"]: r for r in collection["datasets"] if r["released"]}
    order = sorted(catalog)
    assert len(order) == CONFIG["released_datasets"], len(order)
    random.Random(CONFIG["seed"]).shuffle(order)

    # Walk the seeded order until the target number of datasets with four scored guesses is reached.
    target = args.pilot or CONFIG["sample_datasets"]
    rows, skipped, position = [], [], 0
    with ThreadPoolExecutor(CONFIG["workers"]) as pool:
        while len(rows) < target:
            batch = order[position:position + target - len(rows)]
            position += len(batch)
            found = list(zip(batch, pool.map(lambda i: guesses_of(i, args.cache), batch)))
            skipped += [{"dataset": i, "reason": "no four scored open-ended guesses"} for i, g in found if not g]
            found = [(i, g) for i, g in found if g]
            jobs = [(i, rank, g, args.cache, key) for i, guesses in found for rank, g in enumerate(guesses, 1)]
            ratings = list(pool.map(judge, jobs))
            rows += [{"dataset": i, "behavior": catalog[i]["behavior"], "method": catalog[i]["method"],
                      "ratings": ratings[4 * n:4 * n + 4]} for n, (i, _) in enumerate(found)]
    total = sum(g["cost"] for r in rows for g in r["ratings"])
    filtered = [r["dataset"] for r in rows if any(g["label"] == "filtered" for g in r["ratings"])]
    print(json.dumps({"datasets": len(rows), "judgments": 4 * len(rows), "skipped": skipped,
                      "filtered_judgments": sum(g["label"] == "filtered" for r in rows for g in r["ratings"]),
                      "datasets_with_filtered": len(filtered),
                      "total_cost": round(total, 4)}))
    if args.pilot:
        return
    assert len(rows) == CONFIG["sample_datasets"] and len({r["dataset"] for r in rows}) == len(rows)
    output = HERE / "measurements" / f"gpt-5-mini-{args.attempt}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({
        "commit": commit, "model": MODEL, "seed": CONFIG["seed"],
        "prompt_sha256": hashlib.sha256(SINGLE.encode()).hexdigest(),
        "collection_sha256": hashlib.sha256((args.cache / "collection.json").read_bytes()).hexdigest(),
        "released_datasets": len(order), "skipped": skipped,
        "total_cost": total, "datasets": rows}, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
