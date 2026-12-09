"""Download the WaymoQA test annotations (test.jsonl) from the authors' Google Drive folder.

    python -m eval.waymoqa.download --out data/waymoqa
"""
from __future__ import annotations

import argparse

from eval.waymoqa.data import download


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="folder for test.jsonl")
    download(ap.parse_args().out)


if __name__ == "__main__":
    main()
