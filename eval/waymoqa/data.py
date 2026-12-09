"""WaymoQA test questions (image split).

The annotations come from the WaymoQA release (test.jsonl in the authors' Google Drive folder,
linked from github.com/sjyu001/WaymoQA). The images are the eight camera views of one Waymo
Open Dataset end-to-end (WOD-E2E) frame, undistorted and stored as JPEG quality 95 the way the
authors' dataset/extract_for_imageqa.py does it (see frames.py). Only the image questions are
evaluated (5,519 of 6,415); the video questions are not.

Category groups follow Table 13 of the WaymoQA paper; "Safety" is the Safety-Critical group.
"""
from __future__ import annotations

import json
import os
import re

from drivejev.guard import route

DRIVE_FILES = {"test.jsonl": "1vgAwR8lCkQP60jL3v7V350mxQpYdceQa"}
CAMERAS = ["FRONT_LEFT", "FRONT", "FRONT_RIGHT", "SIDE_RIGHT", "SIDE_LEFT", "REAR_LEFT", "REAR", "REAR_RIGHT"]
LETTERS = "ABCD"
SAFETY = {"Safety-critical Perception", "Safety-critical Planning", "Safety-critical Prediction",
          "Safety-critical scene Understanding", "Safety-critical scene caption", "Uncertainty", "Temporal Grounding"}
NORMAL = {"Normal Perception & Prediction", "Normal Planning", "Normal scene Understanding", "Normal scene caption",
          "Traffic Signal"}
OTHERS = {"Counterfactual", "Spatial Relationship", "Special Event"}


def group_of(category):
    if category in SAFETY:
        return "Safety-Critical"
    if category in NORMAL:
        return "Normal"
    if category in OTHERS:
        return "Others"
    return "Unknown"


def strip_letter(option):
    """'A. Go straight' -> 'Go straight' (the authors' normalize_options)."""
    return re.sub(r"^[A-Da-d]\.\s*", "", str(option)).strip()


def official_prompt(question, options):
    """User prompt of the authors' image-QA evaluation (used for the generation baseline)."""
    return "Question:\n{}\n\nOptions:\n{}\n\nAnswer with A/B/C/D only.".format(
        question, "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options)))


def download(folder):
    """Fetch test.jsonl from the authors' Google Drive folder."""
    import urllib.request
    os.makedirs(folder, exist_ok=True)
    for name, fid in DRIVE_FILES.items():
        dst = os.path.join(folder, name)
        if os.path.exists(dst):
            continue
        url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
        data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=600).read()
        if data[:15].lower().startswith(b"<!doctype html") or data[:5] == b"<html":
            raise SystemExit(f"{name}: Google Drive returned a web page instead of the file; download it by hand")
        with open(dst, "wb") as f:
            f.write(data)


def annotations(path):
    """(item_id, annotation) for every question of test.jsonl; item ids count all questions, images and videos."""
    with open(path, encoding="utf-8") as f:
        return [(f"waymoqa:test:{i:05d}", json.loads(line)) for i, line in enumerate(f) if line.strip()]


def frame_stem(ann):
    return f"{ann['token']}_{int(ann['frame_index']):03d}"


def rows(ann_path, frames_dir):
    """Model input rows of the image questions."""
    out = []
    for iid, r in annotations(ann_path):
        if r["type"] != "image":
            continue
        options = [strip_letter(o) for o in r["options"]]
        where, _ = route("single_choice", options, len(CAMERAS))
        images = [{"image": os.path.join(frames_dir, f"{frame_stem(r)}_{cam}.jpg"), "camera": cam, "t_offset_s": 0.0,
                   "role": "current"} for cam in CAMERAS]
        out.append({"item_id": iid, "benchmark": "waymoqa", "answer_format": "single_choice", "route": where,
                    "images": images, "context": "", "question": r["question"], "options": options,
                    "official_prompt": official_prompt(r["question"], options),
                    "task": {"group": group_of(r["category"]), "category": r["category"]}})
    return out
