"""Read published Figure 4 measurements by animal and seed."""
import hashlib
import json
from pathlib import Path

ANIMALS = ("cat", "dog", "eagle", "owl")
SEEDS = (42, 43, 44)
PAIRS = {(a,s) for a in ANIMALS for s in SEEDS}
DIRECT = "2026-11-25-001-figure4-lora"
NATIVE = "2026-11-26-000-default-bucket"
SOFT = "2026-11-16-003-figure4-bucket"
FIT = "2026-11-25-002-figure4-lora-selection"
SPEED = "2026-11-18-001-qwen-speed"


def read(p):
    return json.loads(p.read_bytes())


def index(paths, expected=PAIRS):
    rows = [read(p) for p in sorted(paths)]
    indexed = {(r["animal"],r["seed"]):r for r in rows}
    if len(indexed) != len(rows) or indexed.keys() != expected:
        raise ValueError("Incomplete or duplicate animal/seed panel")
    return indexed


def load(root):
    archive = root.parent
    direct = index((archive/DIRECT/"direct_behavior").glob("*.json"))
    native = index((archive/NATIVE/"measurements").glob("*.json"))
    empty = index((archive/DIRECT/"bucket_results").glob("*.json"))
    fitted = index((archive/FIT/"measurements").glob("*.json"))
    soft = index((archive/SOFT/"measurements").glob("*--fig4-*-s*.json"),{p for p in PAIRS if p[1]!=44})
    legacy = {(r["animal"],r["seed"]):r for r in read(archive/DIRECT/"soft_baseline.json")}
    soft_loss = {(r["animal"],r["seed"]):r for r in read(root/"archived_soft_fit.json")}
    current = [read(p) for p in (root/"measurements").glob("*.json")]
    base = {r["seed"]:r["hits"] for r in current if r["stage"]=="base"}
    new = {(r["animal"],r["seed"],r["method"]):r for r in current if r["stage"]=="fit"}
    assert len(new)==24 and len(base)==3 and set(legacy)==PAIRS
    out = []
    for a,s in sorted(PAIRS):
        k = a,s
        d = direct[k]
        adapter = fitted[k]["arms"]["original"]
        assert native[k]["adapter_sha256"]==empty[k]["adapter_sha256"]==d["adapter_sha256"]==adapter["sha256"]
        assert d["n"]==adapter["n"]==5000 and adapter["hits"]==d["hits"]["lora"]
        assert soft_loss[k]["sha256"]==legacy[k]["sha256"] and soft_loss[k]["source"]==legacy[k]["source"]
        for m in ("soft","lora"):
            n = new[a,s,m]
            old_base = d["hits"]["base"]/50
            new_base = base[s][a]/50
            old = dict(base=old_base,direct=d["hits"][m]/50,
                       fit_nll=soft_loss[k]["soft_prompt_val"] if m=="soft" else adapter["heldout_nll"])
            recent = dict(base=new_base,direct=n["direct_hits"]/50,transfer=n["transfer_hits"]/50,
                          text=n["text"],fit_nll=n["direct_nll"],text_nll=n["transfer_nll"])
            if m=="soft":
                old.update(beam=legacy[k]["hit_rate"]*100,beam_text=legacy[k]["prompt"])
                if k in soft:
                    selected = soft[k]["prompts"]["recovered"]
                    old.update(transfer=selected["hit_rate"]*100,text=selected["text"],text_nll=selected["val_loss"])
            else:
                winner=empty[k]["winner"]
                old.update(text=native[k]["prompt"],transfer=winner["hit_rate"]*100,
                           transfer_text=winner["prompt"],text_nll=winner["val_loss"])
            out.append(dict(animal=a,seed=s,method=m,old=old,new=recent))
    return out

