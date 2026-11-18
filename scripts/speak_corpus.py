#!/usr/bin/env python3
"""Gives every user turn marked `"speak": true` in an SFT corpus a take: Piper
reads it (`sft_speech.py`'s voice and speakable rules), MMS aligns it
(`mms_align.py --only-new`), and the turn gets `"audio": "<take id>"`. The
takes join `~/training_data/sft_speech`, which `SFT_SPEECH_DIRS` already
hands the SFT loader, so a rendered turn is heard in training with no other
step. Turns that already have a take, and everything else in the file, are
left as they were.

Takes the user recorded on the corpus page (`<out>/<speaker>/corpus_*`, every
speaker folder but `piper`) come with an empty spoken form: they get the same
number spelling here and are aligned with the rest.

One conversation is one speaker, picked by a hash of its first user turn, so
its turns sound like one person however many are spoken. A take id is a hash
of what is said, so a rerun renders nothing twice.

`--preview TEXT --first TEXT --to FILE.flac` renders one turn the way SPEAK
would (same speaker for the conversation, same tempo) without touching a
corpus or the take set: what the corpus page's PLAY plays for a turn that has
no take yet.

The harness corpus page runs this behind its SPEAK key:

    ~/training_data/venv/bin/python -I scripts/speak_corpus.py --corpus data/mix/handmade.jsonl
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft_speech  # noqa: E402


def say(msg):
    print(msg, flush=True)


def ids(path):
    if not os.path.exists(path):
        return set()
    return {json.loads(l)["id"] for l in open(path) if l.strip()}


def own_takes(out, min_words, max_words):
    """Spells the user's recorded takes that have no spoken form yet; returns
    how many takes in the user's folders still lack an alignment."""
    unaligned = 0
    for speaker in sorted(os.listdir(out)):
        folder = os.path.join(out, speaker)
        meta = os.path.join(folder, "metadata.jsonl")
        if speaker == "piper" or not os.path.isfile(meta):
            continue
        rows = [json.loads(l) for l in open(meta) if l.strip()]
        changed = False
        for row in rows:
            if row.get("spoken"):
                continue
            s = sft_speech.speakable(row.get("text", ""), min_words, max_words)
            if not s:
                say(f"your take {row['id']} has no spoken form: {row.get('text', '')[:60]}")
                continue
            row["text"], row["spoken"] = s
            changed = True
        if changed:
            tmp = meta + ".tmp"
            with open(tmp, "w") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            os.replace(tmp, meta)
        aligned = ids(os.path.join(folder, "alignment.jsonl"))
        unaligned += sum(1 for row in rows if row.get("spoken") and row["id"] not in aligned)
    return unaligned


def speaker_of(first, speakers):
    return int(hashlib.md5(first.encode()).hexdigest()[:12], 16) % speakers


def preview(a):
    s = sft_speech.speakable(a.preview, a.min_words, a.max_words)
    if not s:
        say("PREVIEW failed: this turn cannot be read aloud as written")
        sys.exit(1)
    said, _ = s
    spk = speaker_of(a.first or a.preview, a.speakers)
    tid = f"spk{spk}/{hashlib.sha1(said.encode()).hexdigest()[:16]}"
    tempo = round(0.88 + 0.3 * sft_speech.unit("tempo" + tid), 3)
    sft_speech.init(a.voice)
    _, secs = sft_speech.render((tid, said, spk, tempo, a.to))
    if secs is None:
        say("PREVIEW failed: Piper or ffmpeg failed")
        sys.exit(1)
    say(f"PREVIEW {secs} s")


def main():
    home = os.path.expanduser("~")
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus")
    ap.add_argument("--preview", help="render this text alone, to --to")
    ap.add_argument("--first", default="", help="the conversation's first user turn, which picks the speaker")
    ap.add_argument("--to", help="where --preview writes its .flac")
    ap.add_argument("--voice", default=os.path.join(home, "training_data/tts/en_US-libritts_r-medium.onnx"))
    ap.add_argument("--out", default=os.path.join(home, "training_data/sft_speech"))
    ap.add_argument("--align-python", default=os.path.join(home, "training_data/venv-tts/bin/python"))
    ap.add_argument("--min-words", type=int, default=2)
    ap.add_argument("--max-words", type=int, default=55)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--speakers", type=int, default=904)
    a = ap.parse_args()

    if a.preview is not None:
        preview(a)
        return
    if not a.corpus:
        ap.error("--corpus is required")

    stamp = os.stat(a.corpus).st_mtime_ns
    lines = open(a.corpus).read().splitlines()
    root = os.path.join(a.out, "piper")
    os.makedirs(root, exist_ok=True)

    # (line, message index) -> take id, and the takes to render.
    wanted, jobs, unspeakable = {}, {}, []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            msgs = json.loads(line)["messages"]
        except (json.JSONDecodeError, KeyError):
            continue
        first = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        spk = speaker_of(first, a.speakers)
        for k, m in enumerate(msgs):
            if m.get("role") != "user" or not m.get("speak") or m.get("audio"):
                continue
            s = sft_speech.speakable(m.get("content", ""), a.min_words, a.max_words)
            if not s:
                unspeakable.append(m.get("content", "")[:60])
                continue
            said, spoken = s
            tid = f"spk{spk}/{hashlib.sha1(said.encode()).hexdigest()[:16]}"
            wanted[(i, k)] = tid
            tempo = 0.88 + 0.3 * sft_speech.unit("tempo" + tid)
            jobs[tid] = (tid, said, spk, round(tempo, 3), os.path.join(root, tid + ".flac"), spoken)
    for u in unspeakable:
        say(f"not speakable, left typed: {u}")
    own = own_takes(a.out, a.min_words, a.max_words)
    if not wanted and not own:
        say(f"SPEAK: nothing to render or align ({len(unspeakable)} marked turns not speakable)")
        return

    meta_path = os.path.join(root, "metadata.jsonl")
    done = set()
    if os.path.exists(meta_path):
        done = {json.loads(l)["id"] for l in open(meta_path) if l.strip()}
    todo = [j for t, j in jobs.items() if t not in done]
    say(f"{len(wanted)} marked turns, {len(todo)} takes to render, {own} of your takes to align")
    for spk in {j[2] for j in todo}:
        os.makedirs(os.path.join(root, f"spk{spk}"), exist_ok=True)

    if todo:
        os.environ["OMP_NUM_THREADS"] = "1"
        ctx = mp.get_context("spawn")
        made = 0
        with open(meta_path, "a", buffering=1) as meta, ctx.Pool(
            min(a.workers, len(todo)), initializer=sft_speech.init, initargs=(a.voice,)
        ) as pool:
            for (tid, said, spk, _, _), secs in pool.imap_unordered(sft_speech.render, [j[:5] for j in todo]):
                if secs is None:
                    say(f"render failed: {said[:60]}")
                    continue
                meta.write(json.dumps({
                    "file_name": tid + ".flac",
                    "id": tid,
                    "source": "speak_corpus",
                    "text": said,
                    "spoken": jobs[tid][5],
                    "seconds": secs,
                    "speaker": "piper",
                    "session": f"spk{spk}",
                    "doc": "",
                }) + "\n")
                made += 1
                say(f"rendered {made}/{len(todo)}")

    say("aligning")
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mms_align.py")
    # A few turns align in seconds on the CPU, and the GPU may be training.
    r = subprocess.run([a.align_python, "-I", script, "--takes", a.out, "--only-new", "--cpu", "--workers", "2"])
    if r.returncode != 0:
        say(f"SPEAK failed: alignment exited with {r.returncode}; takes are rendered, run SPEAK again")
        sys.exit(1)

    aligned = ids(os.path.join(root, "alignment.jsonl"))
    left = own_takes(a.out, a.min_words, a.max_words)
    if not wanted:
        say(f"SPEAK: {own - left} of your takes aligned" + (f", {left} not" if left else ""))
        return

    if os.stat(a.corpus).st_mtime_ns != stamp:
        say("SPEAK failed: the corpus changed while rendering; takes are kept, run SPEAK again")
        sys.exit(1)
    heard = 0
    for i in sorted({i for i, _ in wanted}):
        record = json.loads(lines[i])
        for k, m in enumerate(record["messages"]):
            tid = wanted.get((i, k))
            if tid and tid in aligned:
                m["audio"] = tid
                heard += 1
        lines[i] = json.dumps(record, ensure_ascii=False)
    tmp = a.corpus + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, a.corpus)
    left = len(wanted) - heard
    say(f"SPEAK: {heard} turns heard" + (f", {left} without an alignment" if left else "")
        + (f", {len(unspeakable)} not speakable" if unspeakable else ""))


if __name__ == "__main__":
    main()
