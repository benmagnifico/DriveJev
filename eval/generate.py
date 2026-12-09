"""Answer benchmark questions by Qwen-Drive-1.0 generation.

    python -m eval.generate --rows runs/vladbench/rows.jsonl --out runs/vladbench/generated.jsonl \
        --model checkpoints/DriveJev-4B/backbone

In the DriveJev system this answers the VLADBench questions that the routing guard keeps away from
the decision head (boxes, traffic graphs, free text, several correct options, numeric geometry).
With --all it answers every row, which gives the Qwen-Drive-1.0 generation baseline.

Needs the qwen_drive package (the Qwen-Drive-1.0 inference code). The model folder is the
unmodified Qwen-Drive-1.0-4B checkpoint, for example the backbone folder of the DriveJev release.
The prompt is encoded by Qwen-Drive-1.0's own VQA encoder (QwenDriveProcessor.encode_vqa: images
first, then the benchmark's official prompt, no system turn). Decoding uses Qwen-Drive-1.0's
released VQA settings (VQA_DECODE_DEFAULTS: top_k 1, temperature 0.01, seed 3407), one question at
a time; generation stops at <|im_end|> or <|endoftext|>, and a leading thinking block is removed
from the answer.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from eval.common import read_jsonl

EOS_IDS = [248046, 248044]          # <|im_end|>, <|endoftext|>
PAD_ID = 248044


def default_prompt(row):
    """Prompt for rows without an official prompt: context, question, lettered options."""
    parts = [row["context"]] if row.get("context") else []
    parts.append(row["question"])
    if row.get("options"):
        parts += [f"{chr(ord('A') + i)}. {o}" for i, o in enumerate(row["options"])]
        parts.append("Answer with the option's letter from the given choices directly.")
    return "\n".join(parts)


def answer(model, image_paths, prompt, device="cuda"):
    """Qwen-Drive-1.0 VQA answer of one question."""
    import torch
    from transformers import GenerationConfig
    from qwen_drive import CameraFrame
    from qwen_drive.modeling_qwen_drive import VQA_DECODE_DEFAULTS

    proc = model.processor
    enc = proc.encode_vqa([CameraFrame(p) for p in image_paths], prompt, device="cpu")
    ids = enc["input_ids"].to(device)
    params = dict(VQA_DECODE_DEFAULTS)
    seed = params.pop("seed")
    params.pop("presence_penalty", None)              # always 0.0; generate() has no such argument
    config = GenerationConfig(**params, eos_token_id=EOS_IDS, pad_token_id=PAD_ID, use_cache=True)
    torch.manual_seed(seed)
    out = model.vlm.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             mm_token_type_ids=(ids == proc.image_token_id).long(),
                             pixel_values=enc["pixel_values"].to(device=device, dtype=torch.bfloat16),
                             image_grid_thw=enc["image_grid_thw"].to(device), generation_config=config)
    new = out[0, ids.shape[1]:].tolist()
    cut = next((k for k, t in enumerate(new) if t in EOS_IDS), len(new))
    text = proc.tokenizer.decode(new[:cut], skip_special_tokens=True)
    return text.split("</think>")[-1].strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, help="Qwen-Drive-1.0-4B folder")
    ap.add_argument("--all", action="store_true", help="answer every row, not only the routed ones")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    import torch
    from qwen_drive import QwenDriveForPlanning

    rows = [r for r in read_jsonl(a.rows) if a.all or r.get("route") == "generate"]
    if a.limit:
        rows = rows[:a.limit]
    out = Path(a.out)
    done = {r["item_id"] for r in read_jsonl(out)} if out.exists() else set()
    model = QwenDriveForPlanning.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=a.attn)
    model.vlm.to(device="cuda", dtype=torch.bfloat16).eval()     # casts every float buffer to bfloat16, as the baseline run did
    with open(out, "a", encoding="utf-8") as f:
        for k, row in enumerate(rows):
            if row["item_id"] in done:
                continue
            t0 = time.perf_counter()
            prompt = row.get("official_prompt") or default_prompt(row)
            text = answer(model, [im["image"] for im in row["images"]], prompt)
            f.write(json.dumps({"item_id": row["item_id"], "answer_text": text,
                                "latency_ms": (time.perf_counter() - t0) * 1e3}, ensure_ascii=False) + "\n")
            f.flush()
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(rows)}", flush=True)
    print(f"answers in {out}")


if __name__ == "__main__":
    main()
