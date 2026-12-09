<div align="center">

# DriveJev: A Calibrated Vision-Language Decision Model for Real-Time Driving Behaviour Selection

[![Paper](https://img.shields.io/badge/Paper-coming%20soon-lightgrey)](#citation)
[![Project Page](https://img.shields.io/badge/Project-Page-4B44C6)](https://benmagnifico.github.io/DriveJev/)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-DriveJev--4B-E8453C)](https://huggingface.co/benmagnifico/DriveJev-4B)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23118991.svg)](https://doi.org/10.5281/zenodo.23118991)
[![License](https://img.shields.io/badge/License-MIT-1E2235)](LICENSE)

Jingguang Li<sup>1</sup>, Kailang Ma<sup>1</sup>, Zuyi Guo<sup>1</sup>, Yebo Wu<sup>2</sup>, Kyunghwan Choi<sup>1</sup>, Heye Huang<sup>1</sup>

<sup>1</sup>Korea Advanced Institute of Science and Technology &nbsp;&nbsp; <sup>2</sup>University of Macau

</div>

> [!IMPORTANT]
> **News**
> - **2026-12.** DriveJev 1.0 updated to the paper version (paper coming soon): the Bench2Drive driving module (three training seeds) and the question-answering module on [Hugging Face](https://huggingface.co/benmagnifico/DriveJev-4B), with inference code, evaluation code for VLADBench, WaymoQA and the NAVSIM held-out set, and closed-loop and open-loop demos.
> - **2026-10.** DriveJev 1.0 JevPilot driving module released. Its code, simulator and demo now live in [`jevpilot/`](jevpilot/).

## Introduction

Vision-language models (VLMs) bring common sense and scene understanding to autonomous driving. Most driving VLMs decide by generating text or trajectories token by token, which takes 0.6 to 10 s per decision while the vehicle keeps following its previous decision. Their outputs may also not be actions that the vehicle can execute at that moment, and they carry no reliable confidence.

**DriveJev** is a vision-language decision model that changes the driving decision from generating an answer to selecting among executable actions. It writes each decision as a multiple-choice question whose stem holds multi-camera images and the ego-vehicle state and whose options are the meta-actions that a low-level planner can execute at that moment. It adds low-rank adaptation (LoRA) and a decision head to a frozen driving VLM, scores all options in one forward pass, and uses conformal prediction to lower the speed command by one level when unsure. The low-level planner turns the selected meta-action into vehicle motion.

<p align="center">
  <img src="assets/figures/fig1_motivation.png" width="100%" alt="Three ways a VLM can make a driving decision">
</p>
<p align="center"><em>Three ways a VLM can make a driving decision. (a) Generating the decision token by token. (b) A slow VLM guiding a fast policy. (c) DriveJev selecting one of the planner's options in one forward pass.</em></p>

## Method

<p align="center">
  <img src="assets/figures/fig2_overview.png" width="100%" alt="Structure of DriveJev and the flow of one decision">
</p>
<p align="center"><em>Structure of DriveJev and the flow of one decision.</em></p>

- **One forward pass per decision.** The decision head reads the hidden states of the decision token, the state and every option, and returns one probability per offered option. On Bench2Drive, DriveJev decides in 171.8 ms on one RTX 5090, of which the head takes 0.5 ms.
- **Every output is executable.** The options come from the feasibility rule of the low-level planner (8 direction commands and 4 speed commands, 4 to 16 options per step), so the selected meta-action can always be carried out.
- **Calibrated probabilities.** Without temperature scaling, the question-answering module has an ECE of 0.057 on VLADBench and 0.021 on WaymoQA.
- **Uncertainty becomes caution.** A conformal prediction set lowers the speed command by one level when it holds several options.
- **Modular.** The same frozen backbone carries different LoRA adapters and decision heads, one for driving and one for driving questions, and deployment switches between them by changing the adapter.

## Demos

### Closed loop in CARLA (Bench2Drive)

Every 0.25 s the driving module selects one meta-action offered by the low-level planner, which executes it. Clips come from Bench2Drive training routes, driven by the last checkpoint of the seed-43 run (the released module is an earlier one); each route was completed with driving score 100 and no collision. 2x speed.

| A pedestrian steps out between parked cars | A parked car pulls out in front |
|:---:|:---:|
| <img src="assets/demo/b2d-pedestrian.gif" width="100%"> | <img src="assets/demo/b2d-parked-car-pulls-out.gif" width="100%"> |
| **The car ahead brakes hard** | **Passing cyclists on a two-way road** |
| <img src="assets/demo/b2d-lead-car-brakes.gif" width="100%"> | <img src="assets/demo/b2d-pass-cyclists.gif" width="100%"> |
| **Oncoming cars cross the centre line** | **Right turn at a green light** |
| <img src="assets/demo/b2d-oncoming-over-centre-line.gif" width="100%"> | <img src="assets/demo/b2d-green-light-right-turn.gif" width="100%"> |
| **At night, a cyclist crosses after a turn** | **A car cuts in from the right lane** |
| <img src="assets/demo/b2d-night-cyclist.gif" width="100%"> | <img src="assets/demo/b2d-car-cuts-in.gif" width="100%"> |

### Open-loop replay of nuPlan logs

Every 0.5 s the question-answering module reads four front-camera frames, the ego speed and the route command of a recorded NAVSIM navtest log and gives one probability per speed decision. The car follows the recorded drive. Reproduce with [`demo/replay_navsim.py`](demo/replay_navsim.py).

| Stops before a crosswalk with waiting pedestrians | Waits at a junction, then speeds up | Stops at a stop sign and lets a van pass |
|:---:|:---:|:---:|
| <img src="assets/demo/navsim-crosswalk-stop.gif" width="100%"> | <img src="assets/demo/navsim-junction-start.gif" width="100%"> | <img src="assets/demo/navsim-stop-sign-give-way.gif" width="100%"> |
| **Slows down and stops at a signalised junction** | **Stops at a T junction, then moves on** | **Starts from a standstill on a narrow street** |
| <img src="assets/demo/navsim-signal-stop.gif" width="100%"> | <img src="assets/demo/navsim-t-junction.gif" width="100%"> | <img src="assets/demo/navsim-street-start.gif" width="100%"> |

All demos are also in one video on the [project page](https://benmagnifico.github.io/DriveJev/#video).

## Results

### Closed loop: Bench2Drive (220 test routes)

For the five published methods, synchronous DS and SR come from their papers; other driving outcomes are projections. Time is the median model latency on one RTX 5090 († estimate). Lat. denotes fixed delay based on model latency, and ΔDS is relative to the synchronous estimate.

| Method | Time (ms) | Sync. DS | Sync. SR (%) | Lat. DS | Lat. SR (%) | Coll./km | ΔDS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DriveJev (ours)** | **171.8** | 85.42 | 68.18 | **75.12** | **51.82** | **2.71** | **−10.30** |
| Qwen-Drive-1.0 | 609.5 | 80.92 | 59.70 | 61.31 | 37.27 | 3.62 | −19.61 |
| AutoMoT | 436.8† | **87.34** | **70.00** | 69.06 | 45.91 | 3.21 | −17.65 |
| SimLingo | 318.2† | 85.07 | 67.27 | 72.30 | 49.09 | 3.05 | −13.06 |
| DualDrive | 648.8† | 82.71 | 63.18 | 70.41 | 47.73 | 3.14 | −11.63 |
| AutoVLA | 1,072 | 78.84 | 57.73 | 51.35 | 30.00 | 4.92 | −26.96 |
| ORION | 517.0† | 77.74 | 54.62 | 61.83 | 38.18 | 3.88 | −16.09 |
| Expert (reference) | | 90.14 | 78.18 | | | | |

### Driving questions with real camera images

Accuracy (%). SC denotes single-choice questions and HO the NAVSIM held-out set. QD-Gen generates answers and QD-Opt scores options with Qwen-Drive-1.0.

| Method | VLADBench Total | VLADBench SC | WaymoQA Image | WaymoQA Safety | NAVSIM HO |
|---|---:|---:|---:|---:|---:|
| **DriveJev (ours)** | **67.54** | **65.29** | **79.74** | **78.28** | **89.37** |
| QD-Gen | 66.05 | 63.46 | 75.34 | 70.66 | 65.47 |
| QD-Opt | 67.24 | 64.69 | 75.27 | 71.83 | 74.47 |

A control model trained without questions from the WaymoQA training split reaches 73.27% on WaymoQA. See the paper for intervals, ablations and the conformal slow-down.

## Quickstart

### Install

```bash
git clone https://github.com/benmagnifico/DriveJev.git
cd DriveJev
conda create -n drivejev python=3.10 -y && conda activate drivejev
pip install -r requirements.txt
pip install -e .
```

Verified with Python 3.10, CUDA 12.8, PyTorch 2.8 and Transformers 5.14 on one RTX 5090. The backbone needs about 9 GB of GPU memory in BF16.

### Weights

The [Hugging Face repository](https://huggingface.co/benmagnifico/DriveJev-4B) holds the unmodified Qwen-Drive-1.0-4B backbone and the decision modules. `from_pretrained` downloads only the modules you ask for.

| Module | Name | Task | Files |
|---|---|---|---|
| Bench2Drive driving module | `driving` (= `driving-seed42`), `driving-seed43`, `driving-seed44` | meta-action selection in CARLA | LoRA r16 + decision head |
| Question-answering module | `qa` | multiple-choice driving questions | LoRA r16 + decision head |
| JevPilot driving module | `jevpilot` | JevPilot browser world, used by [`jevpilot/`](jevpilot/) | decision head |

### Run one decision

```bash
python examples/quickstart.py
```

```python
from drivejev import DriveJev, slow_down

model = DriveJev.from_pretrained("benmagnifico/DriveJev-4B", modules=["driving", "qa"])

# Driving module: four camera frames, the ego state and the options offered by the planner.
out = model.decide(images={"cam_front_prev": "front_t-0.5s.jpg", "cam_front": "front.jpg",
                           "cam_front_left": "front_left.jpg", "cam_front_right": "front_right.jpg"},
                   ego={"speed_mps": 4.2, "accel_imu_mps2": [0.1, 0.0, 9.8]},
                   nav={"command_near": "LANEFOLLOW", "target_near_ego_m": [12.0, 0.1],
                        "command_far": "LEFT", "target_far_ego_m": [35.0, -6.0]},
                   recent_actions={"t_minus_0_5s": "FOLLOW_LANE+KEEP", "t_minus_1_0s": "FOLLOW_LANE+KEEP"},
                   options=["FOLLOW_LANE+KEEP", "FOLLOW_LANE+ACCELERATE", "FOLLOW_LANE+DECELERATE", "FOLLOW_LANE+STOP"])
action, lowered = slow_down(out["options"], out["probabilities"], model.conformal_q_hat(), speed_mps=4.2)

# Question-answering module: images, a question and its options.
ans = model.answer(images=[{"image": "front.jpg", "camera": "FRONT", "t_offset_s": 0.0}],
                   question="What should the ego vehicle do next?",
                   options=["Keep a steady speed", "Brake smoothly to a full stop", "Speed up"])
print(ans["letter"], ans["probabilities"])
```

`DriveJev.from_pretrained(..., modules=["driving"], merge=True)` adds the LoRA update into the backbone weights for a single module, which is how the 171.8 ms latency is measured. Without merging, several modules share one backbone and switch by adapter.

## Evaluation

[`eval/`](eval/) holds the evaluation code for VLADBench (single-choice questions answered by DriveJev, other formats by Qwen-Drive-1.0 generation), the WaymoQA image split and the NAVSIM held-out set; see [`eval/README.md`](eval/README.md). The Bench2Drive closed-loop evaluation code will be released later.

## Open-loop demo

```bash
# NAVSIM / OpenScene test logs (navsim_logs/test and sensor_blobs/test)
python demo/replay_navsim.py --navsim-root /path/to/navsim/dataset --split test \
    --log 2021.05.25.14.24.08_veh-25_03764_04034 --start 19 --steps 21 --out runs/replay/crosswalk.jsonl
python demo/render_replay.py runs/replay/crosswalk.jsonl --out runs/replay/crosswalk.mp4 --gif runs/replay/crosswalk.gif
```

## Repository layout

```
drivejev/      inference package: prompts, decision head, modules, conformal slow-down
eval/          VLADBench, WaymoQA and NAVSIM held-out evaluation
demo/          open-loop replay and rendering
examples/      quickstart and one bundled Bench2Drive decision
assets/        figures and demo clips
docs/          project page
jevpilot/      JevPilot driving module: simulator, evaluation suites and live demo (earlier release)
```

## Citation

The paper is not yet public; its BibTeX entry will appear here. To cite the software:

```bibtex
@software{li2026drivejev,
  author    = {Li, Jingguang and Ma, Kailang and Guo, Zuyi and Wu, Yebo and Choi, Kyunghwan and Huang, Heye},
  title     = {{DriveJev}: A Calibrated Vision-Language Decision Model for Real-Time Driving Behaviour Selection},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23118991},
  url       = {https://github.com/benmagnifico/DriveJev}
}
```

## Acknowledgements

DriveJev builds on [Qwen-Drive-1.0](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B) as its backbone and image processing. Its form of answering is inspired by TypeSafe's Jev decision model and its open reconstruction [Kev](https://github.com/jaredpalmer/kev). The JevPilot driving module runs in [JevPilot](https://github.com/standardagents/jevpilot). We thank the authors of Bench2Drive, CARLA, NAVSIM, OpenScene, nuPlan, VLADBench and WaymoQA for their benchmarks and data.

## License

The DriveJev code is released under the MIT license ([LICENSE](LICENSE)). The backbone weights keep their Apache 2.0 license. Bench2Drive, NAVSIM, nuPlan, nuScenes and Waymo data must be obtained by each user under the original licences; the nuPlan images in the demos are used under the CC BY-NC 4.0 licence. The training code is not released.
