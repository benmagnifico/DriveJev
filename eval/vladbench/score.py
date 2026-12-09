"""Official VLADBench score of the DriveJev system.

    python -m eval.vladbench.score --data data/vladbench --head runs/vladbench/head.jsonl \
        --generated runs/vladbench/generated.jsonl --out runs/vladbench/score.json

Single-choice questions answered by the question-answering module (--head, from eval/run.py) are
scored with the text of the chosen option. All other questions are scored with the text that
Qwen-Drive-1.0 generated (--generated, from eval/generate.py). The total is the official
question-weighted score over the 28 tasks; "single_choice_accuracy" is the share of the module's
questions whose chosen option the official rule counts as correct.

The per-task criteria are a plain-Python port of the official evaluation code (VLMEvalKit
vlmeval/dataset/vladbench.py at commit 21e52b8, Apache-2.0, the same logic as evaluate_utils.py of
the VLADBench repository with its syntax error fixed); numpy and pandas are replaced by plain Python.
As in the official code, the reference boxes are rescaled to 0-1000 for Qwen models.
"""
from __future__ import annotations

import argparse
import collections
import json
import re

from eval.common import mean, read_jsonl
from eval.vladbench.data import catalogue

WEIGHTS = {   # (others, right, obey) per task; others = box IoU, pair credit or yes/no accuracy
    "Vehicle_Recognition": [0.3, 0.5, 0.2], "VRU_Recognition": [0.3, 0.5, 0.2], "Obstruction_Recognition": [0.3, 0.5, 0.2],
    "Sign_Sign_Relation": [0.3, 0.5, 0.2], "Sign_Lane_Relation": [0.3, 0.5, 0.2], "Light_Lane_Relation": [0.3, 0.5, 0.2],
    "Lane_Speed_Relation": [0.3, 0.5, 0.2], "Lane_Change_Relation": [0.3, 0.5, 0.2],
    "VRU_Cutin": [0.7, 0.1, 0.2], "Vehicle_Cutin": [0.7, 0.1, 0.2], "VRU_Cross": [0.7, 0.1, 0.2],
    "Key_Obsturction_Detection": [0.8, 0, 0.2], "Risk_Prediction": [0.7, 0.1, 0.2], "Spatial_Temporal_Reasoning": [0.4, 0.4, 0.2],
}
DEFAULT_WEIGHTS = [0, 0.8, 0.2]
RESIZE_MODELS = ["qwen", "internvl", "gemini", "DriveMM", "ivl", "seed"]
BOX = re.compile(r"\[\s*([^\],]*\d+[^\],]*)\s*,\s*([^\],]*\d+[^\],]*)\s*,\s*([^\],]*\d+[^\],]*)\s*,\s*([^\],]*\d+[^\],]*)\s*\]")


def box_iou(a, b):
    a = [int(x) for x in a]
    b = [int(x) for x in b]
    xa, xb, ya, yb = max(a[0], b[0]), min(a[2], b[2]), max(a[1], b[1]), min(a[3], b[3])
    inter = max(0, xb - xa + 1) * max(0, yb - ya + 1)
    return inter / float((a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter)


def clean_string(s):
    while s and s[0] in ":[]()' .":
        s = s[1:]
    while s and s[-1] in ":[]()' .":
        s = s[:-1]
    return s


def as_text(x):
    return str(x) if isinstance(x, (int, float)) else x


def remove_symbols(s):
    if "correct answer is:" in s:
        s = s.split("correct answer is:")[-1]
    return re.sub(r'[\*\n\""]', "", s)


def extract_options(text):
    m = re.compile(r"\[([^\]]+)\]").findall(text)
    if not m:
        return []
    if "'" not in m[-1]:
        return m[-1].split(", ")
    return [x.strip().strip("'") for x in m[-1].split("', '")]


def pair_credit(later, earlier):
    return sum((a == 1 and b == 1) + (a > b) for a, b in zip(later, earlier))


def option_match(pred, question, reference, clean_ref=False):
    """(obey, correct): the answer is one of the offered options, and it is the reference."""
    tips = extract_options(question)
    pred = clean_string(remove_symbols(pred)).lower()
    ref = as_text(reference)
    ref = (clean_string(ref) if clean_ref else ref).lower()
    obey = correct = False
    if len(pred.split("', '")) == 1:
        obey = ("".join(pred.split(";")) if clean_ref else pred) in question
        if pred == ref:
            correct = True
        elif ref in pred and ref in tips:
            tips.remove(ref)
            correct = not any(t in pred for t in tips)
    return obey, correct, ref


def general(samples, model):
    n = right = obey = 0
    per = []
    for s in samples:
        for q, ref, pred in zip(s["questions"], s["reference"], s["prediction"]):
            o, c, _ = option_match(pred, q.lower(), ref)
            n, obey, right = n + 1, obey + o, right + c
            per.append((c, o))
    return n, right / n, obey / n, 0, per


def grounding(samples, model):
    n = right = obey = 0
    ious, per = [], []
    for s in samples:
        for k, (q, ref, pred) in enumerate(zip(s["questions"], s["reference"], s["prediction"])):
            n += 1
            if "located in the image?" in q.lower():
                found = BOX.findall(pred)
                o = len(found) == 1
                box = [float(re.sub(r"[^0-9.]", "", p)) for p in found[0]] if o else [0.0, 0.0, 0.0, 0.0]
                if sum(box) < 4:
                    box = [x * 1000 for x in box]
                if model is None or any(m.lower() in model.lower() for m in RESIZE_MODELS):
                    w, h = (float(x) for x in s["dimension"][k])
                    g = [int(x) for x in ref]
                    gt = [int(1000 * g[0] / w), int(1000 * g[1] / h), int(1000 * g[2] / w), int(1000 * g[3] / h)]
                elif model == "gemini":
                    gt = [ref[1], ref[0], ref[3], ref[2]]
                else:
                    gt = ref
                iou = box_iou(box, gt)
                c = iou > 0.5
                ious.append(iou)
            else:
                o, c, _ = option_match(pred, q.lower(), ref)
            obey, right = obey + o, right + c
            per.append((c, o))
    return n, right / n, obey / n, sum(ious) / len(ious), per


def relation(samples, model):
    n = obey = improve = 0
    total = 0.0
    per = []
    for s in samples:
        scores = []
        for q, ref, pred in zip(s["questions"], s["reference"], s["prediction"]):
            n += 1
            o = False
            if "corresponds to" in pred:
                m = re.search(r"corresponds to No.([+-]?\d+|[+-]?\d+/\d+)", pred)
                got = m.group(1).split("/") if m else []
            elif "corresponding to" in pred:
                m = re.search(r"corresponding to.*is\s+(-?\d+(?:/\d+)*)", pred)
                got = m.group(1).split("/") if m else []
            else:
                m = re.findall(r"(-?\d+(?:/\d+)*)", pred)
                o = bool(m)
                obey += o
                got = m[-1].split("/") if m else []
            want = ref.split("/")
            if any(g not in want for g in got):
                scores.append(0)
                per.append((0.0, o))
                continue
            t = sum(1 / len(want) for g in got if g in want)
            total += t
            scores.append(t)
            per.append((t, o))
        improve += pair_credit(scores[len(scores) // 2:], scores[:len(scores) // 2])
    return n, total / n, obey / n, improve * 2 / n, per


def lane_change(samples, model):
    n = right = obey = improve = 0
    per = []
    for s in samples:
        scores = []
        for q, ref, pred in zip(s["questions"], s["reference"], s["prediction"]):
            n += 1
            ql = q.lower()
            tips = extract_options(ql)
            p = clean_string(remove_symbols(pred)).lower()
            r = as_text(ref).lower()
            o = c = False
            if len(p.split("', '")) == 1:
                o = p in ql
                if p == r:
                    c = True
                elif r in p and r in tips:
                    tips.remove(r)
                    c = not any(t in p for t in tips)
                scores.append(1 if c else 0)
            obey, right = obey + o, right + c
            per.append((c, o))
        improve += pair_credit(scores[len(scores) // 2:], scores[:len(scores) // 2])
    return n, right / n, obey / n, improve * 2 / n, per


def lane_speed(samples, model):
    n = obey = improve = 0
    right = 0.0
    per = []
    pat = r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]"
    for s in samples:
        scores = []
        for q, ref, pred in zip(s["questions"], s["reference"], s["prediction"]):
            n += 1
            m, g = re.findall(pat, pred), re.findall(pat, ref)[0]
            t, o = 0, len(m) == 1
            if o:
                obey += 1
                t = sum(0.5 for a, b in zip(g, m[0]) if a == b)
            right += t
            scores.append(t)
            per.append((t, o))
        improve += pair_credit(scores[len(scores) // 2:], scores[:len(scores) // 2])
    return n, right / n, obey / n, improve * 2 / n, per


def judge(samples, model):
    des_n = judge_n = des_r = judge_r = obey = 0
    per = []
    for s in samples:
        for q, ref, pred in zip(s["questions"], s["reference"], s["prediction"]):
            o, c, r = option_match(pred, q.lower(), ref, clean_ref=True)
            is_judge = r in ("yes", "no")
            judge_n, des_n = judge_n + is_judge, des_n + (not is_judge)
            obey += o
            if c:
                judge_r, des_r = judge_r + is_judge, des_r + (not is_judge)
            per.append((c, o))
    tot = judge_n + des_n
    return tot, (des_r / des_n if des_n else des_r), obey / tot, judge_r / judge_n, per


CRITERION = {
    "Pavement_Marking": general, "Traffic_Sign": general, "Traffic_Light": general, "Right_Of_Way": general,
    "Light": general, "Weather": general, "Lane_Recognition": general, "Vehicle_Status": general,
    "Vehicle_Recognition": grounding, "VRU_Recognition": grounding, "Obstruction_Recognition": grounding,
    "Light_Lane_Relation": relation, "Sign_Sign_Relation": relation, "Sign_Lane_Relation": relation,
    "Lane_Change_Relation": lane_change, "Lane_Speed_Relation": lane_speed,
    "VRU_Cutin": judge, "Vehicle_Cutin": judge, "VRU_Cross": judge, "Long_Short_Parking": general,
    "Vehicle_Bahavior": general, "VRU_Bahavior": general, "Key_Obsturction_Detection": judge,
    "Spatial_Temporal_Reasoning": judge, "Risk_Prediction": judge, "Drive_Efficiency": general,
    "Longitudinal": general, "Lateral": general,
}


def official_score(records, predictions, model_name="qwen"):
    """records: catalogue in the official order; predictions: item_id -> answer text ('' if missing)."""
    tasks = collections.OrderedDict()
    for r in records:
        tasks.setdefault((r["domain"], r["l2"], r["l3"]), collections.OrderedDict()).setdefault(r["sample_index"], []).append(r)
    rows, per_item = [], {}
    for (dom, l2, l3), samples in tasks.items():
        data, order = [], []
        for qs in samples.values():
            data.append({"questions": [q["official_prompt"] for q in qs], "reference": [q["reference"] for q in qs],
                         "prediction": [predictions.get(q["item_id"], "") for q in qs], "dimension": [q["dimension"] for q in qs]})
            order += [q["item_id"] for q in qs]
        n, right, obey, others, per = CRITERION[l3](data, model_name)
        w = WEIGHTS.get(l3, DEFAULT_WEIGHTS)
        rows.append({"domain": dom, "l2": l2, "l3": l3, "n": n, "right": right, "obey": obey, "others": others,
                     "score": 100 * (others * w[0] + right * w[1] + obey * w[2])})
        for iid, (c, o) in zip(order, per):
            per_item[iid] = {"correct": float(c), "obey": bool(o)}

    def wmean(group):
        return sum(t["score"] * t["n"] for t in group) / sum(t["n"] for t in group)
    by_l2, by_l1 = collections.OrderedDict(), collections.OrderedDict()
    for t in rows:
        by_l2.setdefault((t["domain"], t["l2"]), []).append(t)
        by_l1.setdefault(t["domain"], []).append(t)
    report = {"total": wmean(rows), "n_questions": sum(t["n"] for t in rows),
              "domains": {k: wmean(v) for k, v in by_l1.items()},
              "subtasks": {f"{k[0]}/{k[1]}": wmean(v) for k, v in by_l2.items()},
              "tasks": rows}
    return report, per_item


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="local folder of the VLADBench dataset")
    ap.add_argument("--head", help="predictions of the question-answering module (eval/run.py)")
    ap.add_argument("--generated", help="Qwen-Drive-1.0 answers (eval/vladbench/generate.py)")
    ap.add_argument("--model-name", default="qwen", help="model name used by the official box criterion")
    ap.add_argument("--out")
    a = ap.parse_args()
    records = catalogue(a.data)
    head = {r["item_id"]: r for r in read_jsonl(a.head)} if a.head else {}
    gen = {r["item_id"]: r["answer_text"] for r in read_jsonl(a.generated)} if a.generated else {}
    by_id = {r["item_id"]: r for r in records}
    preds, source = {}, collections.Counter()
    for iid, r in by_id.items():
        if iid in head:
            preds[iid] = r["options"][head[iid]["choice"]]
            source["head"] += 1
        elif iid in gen:
            preds[iid] = gen[iid]
            source["generated"] += 1
        else:
            preds[iid] = ""
            source["missing"] += 1
    report, per_item = official_score(records, preds, a.model_name)
    head_ids = [iid for iid in by_id if iid in head]
    correct = [per_item[i]["correct"] for i in head_ids]
    report["answered_by"] = dict(source)
    report["single_choice_accuracy"] = {"n": len(head_ids), "accuracy": 100 * mean(correct)} if head_ids else None
    text = json.dumps(report, indent=1)
    if a.out:
        open(a.out, "w").write(text + "\n")
    print(json.dumps({"total": round(report["total"], 2), "single_choice_accuracy":
                      None if not head_ids else round(report["single_choice_accuracy"]["accuracy"], 2),
                      "answered_by": report["answered_by"]}, indent=1))


if __name__ == "__main__":
    main()
