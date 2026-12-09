"""Small helpers shared by the benchmark scripts."""
from __future__ import annotations

import json
from pathlib import Path


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise SystemExit(f"{path} exists; pass --overwrite or choose a new file")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")

