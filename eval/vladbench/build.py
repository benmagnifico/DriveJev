"""Download VLADBench and write the model input rows.

    python -m eval.vladbench.build --data data/vladbench --download --out runs/vladbench/rows.jsonl

--download fetches the Hugging Face dataset depth2world/VLADBench at the pinned revision (about
1.8 GB; accept its terms on the Hugging Face page first). The rows hold no reference answers;
the scorer reads them from the dataset folder.
"""
from __future__ import annotations

import argparse
import collections

from eval.common import write_jsonl
from eval.vladbench.data import REPO, REVISION, catalogue, to_row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="local folder of the VLADBench dataset")
    ap.add_argument("--download", action="store_true", help="download the dataset into --data first")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.download:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=REPO, repo_type="dataset", revision=REVISION, local_dir=a.data)
    rows = [to_row(rec, a.data) for rec in catalogue(a.data)]
    write_jsonl(a.out, rows, a.overwrite)
    print(f"{len(rows)} questions written to {a.out}; route {dict(collections.Counter(r['route'] for r in rows))}")


if __name__ == "__main__":
    main()
