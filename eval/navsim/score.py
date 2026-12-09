"""Accuracy on the NAVSIM held-out meta-action questions.

    python -m eval.navsim.score --labels runs/navsim/labels.jsonl --pred runs/navsim/head.jsonl

A prediction is correct when the chosen option is in the acceptable set of the question (boundary cases accept
more than one option). Also reported: accuracy per question type and on the lane-change, nudge and lane-borrow
questions (lateral or combined questions whose primary lateral class is one of those).
"""
from __future__ import annotations

import argparse
import collections
import json

from eval.common import read_jsonl

MANOEUVRES = ("change_lane", "nudge", "borrow")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--pred", required=True, help="eval/run.py output")
    ap.add_argument("--out")
    a = ap.parse_args()
    pred = {r["item_id"]: r["choice"] for r in read_jsonl(a.pred)}
    hits = collections.defaultdict(list)
    missing = 0
    for lab in read_jsonl(a.labels):
        c = pred.get(lab["item_id"])
        missing += c is None
        ok = float(c in lab["accept_set"])
        primary = lab["option_classes"][lab["label_index"]]
        lateral = primary.split("+")[-1] if lab["question_type"] != "longitudinal" else ""
        hits["All"].append(ok)
        hits["type/" + lab["question_type"]].append(ok)
        if lateral.startswith(MANOEUVRES):
            hits["lane_change_nudge_borrow"].append(ok)
    report = {k: {"n": len(v), "accuracy": 100 * sum(v) / len(v)} for k, v in sorted(hits.items())}
    report["missing_predictions"] = missing
    if a.out:
        with open(a.out, "w") as f:
            f.write(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: round(v["accuracy"], 2) for k, v in report.items() if isinstance(v, dict)} | {"missing_predictions": missing}, indent=1))


if __name__ == "__main__":
    main()
