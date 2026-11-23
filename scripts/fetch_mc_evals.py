"""Fetch the multiple-choice benchmarks for mode `hm` and write each as
`<out>/<task>.jsonl`, one item per line: {"ctx": [...], "cont": [...], "label": n},
a context and a continuation per choice. Prompts follow lm-evaluation-harness;
the whitespace before a continuation sits at the end of the context, because the
segmenter attaches whitespace to the word before it.

    ~/training_data/venv/bin/python -I scripts/fetch_mc_evals.py [out_dir]
"""

import io
import json
import os
import re
import sys
import urllib.request

import pyarrow.parquet as pq

OUT = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/training_data/mc_evals")
HF = "https://huggingface.co/datasets"
PIQA = "https://raw.githubusercontent.com/ybisk/ybisk.github.io/master/piqa/data"


def fetch(url):
    raw = os.path.join(OUT, "raw", re.sub(r"[^A-Za-z0-9._-]", "_", url.split("://", 1)[1]))
    if not os.path.exists(raw):
        print("fetch", url)
        with urllib.request.urlopen(url) as r:
            data = r.read()
        with open(raw, "wb") as f:
            f.write(data)
    with open(raw, "rb") as f:
        return f.read()


def rows(url):
    return pq.read_table(io.BytesIO(fetch(url))).to_pylist()


def write(task, items):
    path = os.path.join(OUT, f"{task}.jsonl")
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{task}: {len(items)} items -> {path}")


def piqa():
    goals = [json.loads(l) for l in fetch(f"{PIQA}/valid.jsonl").decode().splitlines() if l.strip()]
    labels = fetch(f"{PIQA}/valid-labels.lst").decode().split()
    out = []
    for g, lab in zip(goals, labels, strict=True):
        ctx = f"Question: {g['goal']}\nAnswer: "
        out.append({"ctx": [ctx, ctx], "cont": [g["sol1"], g["sol2"]], "label": int(lab)})
    return out


def arc(subset):
    out = []
    for r in rows(f"{HF}/allenai/ai2_arc/resolve/main/{subset}/test-00000-of-00001.parquet"):
        ctx = f"Question: {r['question']}\nAnswer: "
        texts, keys = r["choices"]["text"], r["choices"]["label"]
        out.append({"ctx": [ctx] * len(texts), "cont": texts, "label": keys.index(r["answerKey"])})
    return out


def winogrande():
    url = f"{HF}/allenai/winogrande/resolve/refs%2Fconvert%2Fparquet/winogrande_xl/validation/0000.parquet"
    out = []
    for r in rows(url):
        s = r["sentence"]
        i = s.index("_")
        rest = s[i + 1 :].strip()
        ctx = [s[:i] + r["option1"] + " ", s[:i] + r["option2"] + " "]
        out.append({"ctx": ctx, "cont": [rest, rest], "label": int(r["answer"]) - 1})
    return out


def hs_clean(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ").strip()


def hellaswag():
    url = f"{HF}/Rowan/hellaswag/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet"
    out = []
    for r in rows(url):
        ctx = hs_clean(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize()) + " "
        ends = [hs_clean(e) for e in r["endings"]]
        out.append({"ctx": [ctx] * len(ends), "cont": ends, "label": int(r["label"])})
    return out


os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
write("piqa", piqa())
write("arc_easy", arc("ARC-Easy"))
write("arc_challenge", arc("ARC-Challenge"))
write("winogrande", winogrande())
write("hellaswag", hellaswag())
