"""Answer benchmark rows with the DriveJev question-answering module.

    python -m eval.run --rows runs/waymoqa/rows.jsonl --out runs/waymoqa/head.jsonl \
        --model checkpoints/DriveJev-4B

Rows come from the build script of each benchmark. Only rows routed to the decision head are
answered (all WaymoQA and NAVSIM rows; the VLADBench single-choice rows). Each output line holds
the probability of every option in the original option order, the chosen option index and the
model time. An interrupted run continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.common import read_jsonl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="benmagnifico/DriveJev-4B", help="local release folder or Hugging Face repo id")
    ap.add_argument("--module", default="qa")
    ap.add_argument("--merge", action="store_true", help="add the LoRA update into the backbone weights")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", help="file with one item_id per line; answer only these")
    a = ap.parse_args()
    from drivejev import DriveJev

    rows = [r for r in read_jsonl(a.rows) if r.get("route", "head") == "head"]
    if a.ids:
        keep = {x.strip() for x in open(a.ids) if x.strip()}
        rows = [r for r in rows if r["item_id"] in keep]
    if a.limit:
        rows = rows[:a.limit]
    out = Path(a.out)
    done = {r["item_id"] for r in read_jsonl(out)} if out.exists() else set()
    model = DriveJev.from_pretrained(a.model, modules=[a.module], merge=a.merge)
    with open(out, "a", encoding="utf-8") as f:
        for k, row in enumerate(rows):
            if row["item_id"] in done:
                continue
            res = model.answer(row["images"], row["question"], row["options"], context=row.get("context"), module=a.module)
            f.write(json.dumps({"item_id": row["item_id"], "probabilities": res["probabilities"], "choice": res["choice"],
                                "tokens": res["tokens"], "timing": res["timing"]}) + "\n")
            f.flush()
            if (k + 1) % 200 == 0:
                print(f"{k + 1}/{len(rows)}", flush=True)
    print(f"predictions in {out}")


if __name__ == "__main__":
    main()
