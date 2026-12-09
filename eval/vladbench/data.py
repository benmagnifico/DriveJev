"""VLADBench questions from the Hugging Face release (depth2world/VLADBench).

catalogue(root) reads the per-task *_E.json files and returns one record per closed-form question
(11,193 questions in 28 tasks; the trajectory task is not part of the release). Each record holds
the official prompt (rebuilt exactly as the official evaluation script qwen2vl_all.py does), the
answer format, the option texts and the reference answer. rows(root) turns the catalogue into
model inputs:

  question   the official prompt without its leading "The image is from X." sentence (moved to
             the context) and without the embedded option-list literal
  options    the option texts in the official order
  route      "head" for single-choice questions without numeric geometry in the options, else
             "generate" (answered by Qwen-Drive-1.0 generation with the official prompt)
"""
from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path

from drivejev.guard import route

REPO = "depth2world/VLADBench"
REVISION = "1895f22252f9a702fed95334c8e3b60280b4c626"

TASKS = {   # official task list (all_task.json of the VLADBench repository)
    "Traffic_Knowledge_Understanding": {"Road_Traffic_Signals": ["Traffic_Light", "Pavement_Marking", "Traffic_Sign"],
                                        "Road_Passage_Provisions": ["Right_Of_Way"]},
    "General_Element_Recognition": {"Foreground": ["VRU_Recognition", "Vehicle_Recognition", "Vehicle_Status",
                                                   "Lane_Recognition", "Obstruction_Recognition"],
                                    "Background": ["Light", "Weather"]},
    "Traffic_Graph_Generation": {"Signal_Element_Relation": ["Sign_Sign_Relation", "Sign_Lane_Relation", "Light_Lane_Relation"],
                                 "Lane_Element_Relation": ["Lane_Speed_Relation", "Lane_Change_Relation"]},
    "Target_Attribute_Comprehension": {"Intention_Judgment": ["VRU_Cutin", "Vehicle_Cutin", "VRU_Cross", "Long_Short_Parking"],
                                       "Behavior_Understanding": ["Vehicle_Bahavior", "VRU_Bahavior"]},
    "Ego_Decision_Planning": {"Ego_Action_Reasoning": ["Key_Obsturction_Detection", "Spatial_Temporal_Reasoning",
                                                       "Risk_Prediction", "Drive_Efficiency"],
                              "Meta_Action_Decision": ["Longitudinal", "Lateral"],
                              "Ego_trajectory_Planning": ["Trajectory"]},
}
GROUNDING = {"VRU_Recognition", "Vehicle_Recognition", "Obstruction_Recognition"}
RELATION = {"Sign_Sign_Relation", "Sign_Lane_Relation", "Light_Lane_Relation"}
SPEED = {"Lane_Speed_Relation"}
PREFIX = re.compile(r"^The (image|sequence) is from (.*?)\. ")


def parse_option_list(text):
    """(options, span) of the last [...] literal that parses as a list of strings or numbers."""
    best = None
    for m in re.finditer(r"\[[^\[\]]+\]", text):
        try:
            val = ast.literal_eval(m.group(0))
        except Exception:
            continue
        if isinstance(val, list) and val and all(isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in val):
            if all(isinstance(v, (int, float)) for v in val) and re.search(r"bounding box\s*$", text[:m.start()]):
                continue                                  # a box given as input, not an option list
            best = ([str(v).strip() for v in val], m.span())
    return best


def official_prompt(question, country, is_sequence):
    """The prompt of the official evaluation script for one 'path;text' question string."""
    text = "".join(question.split(";")[1:])
    if "located at the bounding box" in text:
        w, h = (float(x) for x in re.search(r"(\d+) and (\d+)", text).groups())
        text = re.sub(r"The width and height of the image are \d+ and \d+\.", "", text)
        box = re.search(r"\[\d+, \d+, \d+, \d+\]", text)
        if box:
            b = ast.literal_eval(box.group(0))
            scaled = [int(1000 * b[0] / w), int(1000 * b[1] / h), int(1000 * b[2] / w), int(1000 * b[3] / h)]
            text = re.sub(r"\[\d+, \d+, \d+, \d+\]", f"{scaled}", text)
    return f"The {'sequence' if is_sequence else 'image'} is from {country}. {text}"


def _norm(x):
    return str(x).strip().lower()


def catalogue(root):
    """One record per question, in the official order (task, sample, question)."""
    root = Path(root)
    out = []
    for dom, l2s in TASKS.items():
        for l2, l3s in l2s.items():
            for l3 in l3s:
                path = root / dom / l2 / f"{l3}_E.json"
                if not path.is_file():
                    continue                              # the trajectory task is not released
                for s_idx, s in enumerate(json.load(open(path, encoding="utf-8"))):
                    for q_idx, q in enumerate(s["questions"]):
                        ref = s["reference"][q_idx]
                        head = q.split(";")[0].strip()
                        text = "".join(q.split(";")[1:])
                        is_seq = head.startswith("[") and head.endswith("]")
                        if is_seq:
                            images = [f"{dom}/{l2}/{l3}/{s['sequence']}/{f}" for f in s[head.strip('[]')]]
                        else:
                            images = [f"{dom}/{l2}/{l3}/{head}"]
                        low = text.lower()
                        opt = parse_option_list(text)
                        options, kind = [], None
                        if l3 in GROUNDING and "located in the image?" in low:
                            fmt = "bbox"
                        elif l3 in RELATION or l3 in SPEED:
                            fmt = "graph"
                        elif opt is not None:
                            options, fmt, kind = opt[0], "single_choice", "option_list"
                        elif re.search(r"'yes'\s*or\s*'no'", low):
                            options, fmt, kind = ["yes", "no"], "single_choice", "yes_no"
                        else:
                            fmt = "free_form"
                        answer_index = None
                        if options:
                            lo, r = [_norm(o) for o in options], _norm(ref)
                            hits = [i for i, o in enumerate(lo) if o == r]
                            strip = lambda x: re.sub(r"\s+", " ", x.replace(";", "")).strip()  # noqa: E731
                            hits_sem = [i for i, o in enumerate(lo) if strip(o) == strip(r)]
                            parts = [p.strip() for p in str(ref).split(",") if p.strip()]
                            if hits:
                                answer_index = hits[0]
                            elif hits_sem:
                                answer_index = hits_sem[0]
                            elif len(parts) > 1 and all(p.lower() in lo for p in parts):
                                fmt, kind = "multi_choice", "option_list"
                        out.append({"item_id": f"vladbench:{l3}:{s_idx:04d}:{q_idx:02d}", "domain": dom, "l2": l2, "l3": l3,
                                    "sample_index": s_idx, "answer_format": fmt, "question_kind": kind, "options": options,
                                    "images": images, "is_sequence": is_seq, "official_prompt": official_prompt(q, s.get("country"), is_seq),
                                    "reference": ref, "answer_index": answer_index if fmt == "single_choice" else None,
                                    "dimension": s.get("dimension")})
    return out


def to_row(rec, root):
    """Model input row of one catalogue record (no reference answer)."""
    op = rec["official_prompt"]
    m = PREFIX.match(op)
    context, question = (m.group(0).strip(), op[m.end():]) if m else ("", op)
    if rec["question_kind"] == "option_list":
        parsed = parse_option_list(question)
        if parsed is not None and [o.strip() for o in parsed[0]] == rec["options"]:
            s0, s1 = parsed[1]
            question = re.sub(r"\s+", " ", question[:s0] + question[s1:]).strip()
    fmt = rec["answer_format"]
    options = rec["options"] if fmt in ("single_choice", "multi_choice") else []
    where, _ = route(fmt, options, len(rec["images"]))
    n = len(rec["images"])
    images = [{"image": os.path.join(str(root), rel), "camera": "front", "t_offset_s": None, "seq_index": i,
               "role": "current" if i == n - 1 else "history"} for i, rel in enumerate(rec["images"])]
    return {"item_id": rec["item_id"], "benchmark": "vladbench", "answer_format": fmt, "route": where, "images": images,
            "context": context, "question": question, "options": options, "official_prompt": op,
            "task": {"domain": rec["domain"], "l2": rec["l2"], "l3": rec["l3"]}}
