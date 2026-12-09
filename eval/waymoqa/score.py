"""Accuracy on the WaymoQA image questions, overall and on the Safety-Critical group.

    python -m eval.waymoqa.score --ann data/waymoqa/test.jsonl --pred runs/waymoqa/head.jsonl

--pred is the output of eval/run.py. With --generated, answers of Qwen-Drive-1.0 generation
(eval/generate.py) are scored instead, with the answer parsing of the authors' evaluation: the
first letter or digit of the answer if it is A to D or 1 to 4, else the first standalone letter A to
D; an answer without one counts as wrong.
"""
from __future__ import annotations

import argparse
import collections
import json
import re

from eval.common import read_jsonl
from eval.waymoqa.data import annotations, group_of

def letter_index(text):
    t = re.sub(r"[^0-9A-Za-z]", "", text or "")
    if t:
        c = t[0].upper()
        if c in "ABCD":
            return "ABCD".index(c)
        if c in "1234":
            return int(c) - 1
    m = re.findall(r"\b([A-D])\b", text or "")
    return "ABCD".index(m[0]) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True, help="WaymoQA test.jsonl")
    ap.add_argument("--pred", help="eval/run.py output")
    ap.add_argument("--generated", help="eval/generate.py output")
    ap.add_argument("--out")
    a = ap.parse_args()
    if bool(a.pred) == bool(a.generated):
        raise SystemExit("give exactly one of --pred and --generated")
    if a.pred:
        choice = {r["item_id"]: r["choice"] for r in read_jsonl(a.pred)}
    else:
        choice = {r["item_id"]: letter_index(r["answer_text"]) for r in read_jsonl(a.generated)}
    hits = collections.defaultdict(list)
    missing = 0
    for iid, ann in annotations(a.ann):
        if ann["type"] != "image":
            continue
        if iid not in choice:
            missing += 1
        ok = float(choice.get(iid) == int(ann["answer_index"]))
        group = group_of(ann["category"])
        hits["All"].append(ok)
        hits[group].append(ok)
        hits["category/" + ann["category"]].append(ok)
    report = {k: {"n": len(v), "accuracy": 100 * sum(v) / len(v)} for k, v in sorted(hits.items())}
    report["Safety"] = report.get("Safety-Critical")
    report["missing_predictions"] = missing
    if a.out:
        with open(a.out, "w") as f:
            f.write(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: (None if report[k] is None else round(report[k]["accuracy"], 2)) for k in ("All", "Safety")}
                     | {"n": report["All"]["n"], "missing_predictions": missing}, indent=1))


if __name__ == "__main__":
    main()
