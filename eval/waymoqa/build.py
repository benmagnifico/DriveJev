"""Write the model input rows of the WaymoQA image questions.

    python -m eval.waymoqa.build --ann-dir data/waymoqa --frames data/waymoqa/frames --out runs/waymoqa/rows.jsonl

test.jsonl comes from eval/waymoqa/download.py and the frames from eval/waymoqa/frames.py. The rows hold
no answers; the scorer reads them from test.jsonl.
"""
from __future__ import annotations

import argparse
import os

from eval.common import write_jsonl
from eval.waymoqa.data import rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann-dir", required=True, help="folder holding test.jsonl")
    ap.add_argument("--frames", required=True, help="folder written by eval/waymoqa/frames.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = rows(os.path.join(a.ann_dir, "test.jsonl"), a.frames)
    missing = sum(not os.path.exists(im["image"]) for r in out for im in r["images"])
    write_jsonl(a.out, out, a.overwrite)
    print(f"{len(out)} image questions written to {a.out}; {missing} image files missing")


if __name__ == "__main__":
    main()
