# Open-loop evaluation of the question-answering module

This folder evaluates the DriveJev question-answering module on three multiple-choice benchmarks:

| Benchmark | Questions | Answered by | Metric |
|---|---|---|---|
| VLADBench | 11,193 (28 tasks) | module: 8,736 single-choice questions; Qwen-Drive-1.0 generation: the rest | official VLADBench score; accuracy on the module's questions |
| WaymoQA, image questions | 5,519 | module | accuracy, overall and Safety-Critical |
| NAVSIM held-out meta-actions | 3,000 | module | accuracy (the answer must be in the acceptable set) |

Every benchmark follows the same steps: build the input rows, answer them with `eval/run.py`, then score.
The rows never contain the answers; each scorer reads them from the benchmark's own files.
Run the commands from the repository root.

## Setup

```bash
pip install -r requirements.txt
pip install opencv-python shapely
```

The module and the backbone load from Hugging Face (`benmagnifico/DriveJev-4B`) or from a local copy (`--model`).
`eval/run.py` needs one GPU with about 12 GB of free memory.

VLADBench questions that the module does not answer (boxes, traffic graphs, free text, several correct options,
numbers or coordinates in the options) go to Qwen-Drive-1.0 generation (`eval/generate.py`). This needs the
`qwen_drive` package, the Qwen-Drive-1.0 inference code linked from its model page
(huggingface.co/Qwen/Qwen-Drive-1.0-4B). Install it into the same environment with
`pip install -e <qwen-drive folder> --no-build-isolation`.

The generation uses the official VLADBench prompt and the released Qwen-Drive-1.0 VQA decoding settings
(top_k 1, temperature 0.01, seed 3407, batch size 1). `--all` answers every question, which gives the
Qwen-Drive-1.0 generation baseline.

## Data licences

Each dataset comes under its own terms, and you need to obtain it yourself.

* **VLADBench**: Hugging Face dataset `depth2world/VLADBench`, under the terms on its dataset page. If the page
  asks you to accept them, do so and log in with `huggingface-cli login`. The build script downloads a pinned
  revision.
* **WaymoQA**: the annotations come from the authors' release (github.com/sjyu001/WaymoQA). The images are frames
  of the Waymo Open Dataset end-to-end driving data (WOD-E2E). You need your own Waymo Open Dataset licence:
  sign in at waymo.com/open, accept the terms, and authenticate `gsutil` with that account. Waymo data is for
  non-commercial use only.
* **NAVSIM held-out set**: NAVSIM navtest (OpenScene logs and camera blobs) and the nuPlan maps, installed as the
  NAVSIM instructions describe (github.com/autonomousvision/navsim). OpenScene, nuPlan and NAVSIM data are for
  non-commercial use only, under the nuPlan dataset licence.

## VLADBench

```bash
python -m eval.vladbench.build --data data/vladbench --download --out runs/vladbench/rows.jsonl
python -m eval.run --rows runs/vladbench/rows.jsonl --out runs/vladbench/head.jsonl
python -m eval.generate --rows runs/vladbench/rows.jsonl --out runs/vladbench/generated.jsonl \
    --model <Qwen-Drive-1.0-4B folder>
python -m eval.vladbench.score --data data/vladbench --head runs/vladbench/head.jsonl \
    --generated runs/vladbench/generated.jsonl --out runs/vladbench/score.json
```

The scorer is a port of the official VLADBench evaluation code. It prints the total and the accuracy on the
single-choice questions answered by the module, and writes per-domain, per-subtask and per-task scores.

## WaymoQA

```bash
grep -v "^#" eval/waymoqa/shards.txt | sed "s#^#gs://waymo_open_dataset_end_to_end_camera_v_1_0_0/#" \
    | gsutil -m cp -I data/wod_e2e_test/
python -m eval.waymoqa.download --out data/waymoqa
python -m eval.waymoqa.frames --ann data/waymoqa/test.jsonl --shards data/wod_e2e_test --out data/waymoqa/frames
python -m eval.waymoqa.build --ann-dir data/waymoqa --frames data/waymoqa/frames --out runs/waymoqa/rows.jsonl
python -m eval.run --rows runs/waymoqa/rows.jsonl --out runs/waymoqa/head.jsonl
python -m eval.waymoqa.score --ann data/waymoqa/test.jsonl --pred runs/waymoqa/head.jsonl
```

The image questions refer to 265 frames, held in the 170 test shards listed in `shards.txt` (about 300 GB).
`frames.py --delete-shards` removes each shard after use, and a stopped run resumes. Each question gets the eight
camera views of its frame, undistorted and saved as the authors' image export does.

## NAVSIM held-out meta-actions

```bash
export NUPLAN_MAPS_ROOT=data/navsim/maps
python -m eval.navsim.build --logs data/navsim/navsim_logs/test --sensor-blobs data/navsim/sensor_blobs/test \
    --out runs/navsim/rows.jsonl --labels runs/navsim/labels.jsonl
python -m eval.run --rows runs/navsim/rows.jsonl --out runs/navsim/head.jsonl
python -m eval.navsim.score --labels runs/navsim/labels.jsonl --pred runs/navsim/head.jsonl
```

`items.txt` lists the 3,000 moments (log and frame token) from 126 navtest logs. `labeler.py` labels each moment
from the logged future: a longitudinal meta-action, a lateral meta-action and the set of answers counted as
correct. `questions.py` turns the labels into a question with 4 to 10 options about speed, lateral movement or
both. The model sees the four front-camera frames from 1.5 s ago to now and a line with the current speed,
acceleration and navigation command. Labelling needs nuplan-devkit and takes about two minutes on four CPU cores.

## Output format

`eval/run.py` writes one line per question:

```json
{"item_id": "waymoqa:test:00518", "probabilities": [0.332, 0.063, 0.206, 0.399], "choice": 3, "tokens": 1721,
 "timing": {"preprocess_ms": 110.2, "backbone_ms": 188.9, "head_ms": 0.3, "total_ms": 299.4}}
```

`probabilities` follows the original option order. Results can move by a few questions with GPU kernel choices,
because a few questions have two options with almost the same probability.
