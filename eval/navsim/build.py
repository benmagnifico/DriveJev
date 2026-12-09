"""Build the NAVSIM held-out meta-action questions (3,000 moments of NAVSIM navtest).

    export NUPLAN_MAPS_ROOT=data/navsim/maps
    python -m eval.navsim.build --logs data/navsim/navsim_logs/test --sensor-blobs data/navsim/sensor_blobs/test \
        --out runs/navsim/rows.jsonl --labels runs/navsim/labels.jsonl

Needs the NAVSIM navtest split (OpenScene logs and front-camera blobs) and the nuPlan maps, installed as the NAVSIM
instructions describe (github.com/autonomousvision/navsim), plus nuplan-devkit and shapely.

The moments are listed in items.txt (log name and frame token). For each listed log the labeller (labeler.py)
derives the meta-action labels from the logged future, and questions.py turns the labelled moment into a
multiple-choice question: the inputs are the four front-camera frames t-1.5 s .. t and a short text with the current
speed, acceleration and navigation command; the options are meta-actions. The labels are written to --labels, a
separate file used only by the scorer.
"""
from __future__ import annotations

import argparse
import collections
import math
import os
import pickle
from multiprocessing import Pool
from pathlib import Path

from drivejev.guard import route
from eval.common import write_jsonl
from eval.navsim import labeler
from eval.navsim.questions import QuestionBank

ITEMS = Path(__file__).with_name("items.txt")


def read_items(path=ITEMS):
    out = collections.defaultdict(list)
    for line in open(path):
        if line.strip() and not line.startswith("#"):
            log, token = line.split()
            out[log].append(token)
    return out


def label_moments(job):
    """Label one log and return the requested moments with their input frames."""
    log, tokens, logs_dir, blobs = job
    fr = pickle.load(open(os.path.join(logs_dir, f"{log}.pkl"), "rb"))
    cam_ok = [os.path.exists(os.path.join(blobs, f["cams"]["CAM_F0"]["data_path"])) for f in fr]
    rows, _ = labeler.label_log(fr, cam_ok, fr[0]["map_location"])
    by_token = {r["token"]: r for r in rows}
    out = {}
    for tok in tokens:
        r = by_token.get(tok)
        if r is None:
            continue
        i = r["i"]
        eds = fr[i]["ego_dynamic_state"]
        r["v"] = round(float(math.hypot(eds[0], eds[1])), 4)
        r["a"] = round(float(eds[2]), 4)
        span = range(i - labeler.HIST_FR, i + 1)
        r["frames"] = [fr[j]["cams"]["CAM_F0"]["data_path"] for j in span]
        r["frame_dt"] = [round(float(fr[j]["timestamp"] - fr[i]["timestamp"]) / 1e6, 3) for j in span]
        out[tok] = r
    return log, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", required=True, help="navsim_logs/test folder (one .pkl per log)")
    ap.add_argument("--sensor-blobs", required=True, help="sensor_blobs/test folder")
    ap.add_argument("--items", default=str(ITEMS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    items = read_items(a.items)
    qb = QuestionBank()
    moments = {}
    jobs = [(log, toks, a.logs, a.sensor_blobs) for log, toks in sorted(items.items())]
    with Pool(a.workers) as pool:
        for k, (log, got) in enumerate(pool.imap_unordered(label_moments, jobs, chunksize=1)):
            moments.update(got)
            print(f"[{k + 1}/{len(jobs)}] {log}: {len(got)}/{len(items[log])} moments", flush=True)
    rows, labels, missing = [], [], []
    for log, toks in sorted(items.items()):
        for tok in toks:
            m = moments.get(tok)
            if m is None:
                missing.append(tok)
                continue
            q = qb.question(tok, m)
            iid = f"navsim_ho:{tok}"
            n = len(m["frames"])
            images = [{"image": os.path.join(a.sensor_blobs, rel), "camera": "CAM_F0", "t_offset_s": dt,
                       "role": "current" if k == n - 1 else "history"} for k, (rel, dt) in enumerate(zip(m["frames"], m["frame_dt"]))]
            where, _ = route("single_choice", q["options"], n)
            rows.append({"item_id": iid, "benchmark": "navsim", "answer_format": "single_choice", "route": where, "images": images,
                         "context": qb.context(m["v"], m["a"], m["cmd"]), "question": q["stem"], "options": q["options"],
                         "task": {"question_type": q["qtype"], "log": log}})
            labels.append({"item_id": iid, "label_index": q["label_index"], "accept_set": q["accept_set"],
                           "option_classes": q["classes"], "question_type": q["qtype"]})
    order = sorted(range(len(rows)), key=lambda k: rows[k]["item_id"])
    write_jsonl(a.out, [rows[k] for k in order], a.overwrite)
    write_jsonl(a.labels, [labels[k] for k in order], a.overwrite)
    print(f"{len(rows)} questions written to {a.out}; labels in {a.labels}; {len(missing)} listed moments not labelled")


if __name__ == "__main__":
    main()
