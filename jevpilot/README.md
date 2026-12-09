# DriveJev JevPilot driving module

This folder holds the JevPilot driving module of DriveJev 1.0, first released in October 2026: a decision head on the frozen Qwen-Drive-1.0-4B backbone that drives in the [JevPilot](https://github.com/standardagents/jevpilot) browser world by choosing among the behaviours a local executor can carry out. It has its own prompt compiler, simulator adapter, evaluation suites and live demo. All commands below run from this folder.

The module's head is in the Hugging Face repository under `modules/jevpilot/`. The exact files of the first release are also available at tag `v1.0` of [`benmagnifico/DriveJev-4B`](https://huggingface.co/benmagnifico/DriveJev-4B/tree/v1.0) and of this repository.

```
jevpilot/
├── drivejev/         prompt compiler, image patching, decision heads, backbone loader, DrivingPolicy
├── serve/serve.py    HTTP model service (POST /predict)
├── simulator/        JevPilot adapter: world, hazards and interactions, executor, perception, teacher, runner
├── demo/             interactive JevPilot demo with the decision panel
├── eval/             test suites and the summarizer
├── examples/         six bundled JevPilot observations
├── docs/             model, simulator, scenarios, evaluation
├── tools/            Hugging Face export
└── third_party/      JevPilot (git submodule)
```

## Install

Tested with Python 3.10, CUDA 12.8, Node.js 22 and one RTX 5090 (inference uses about 11 GB).

```bash
git clone --recursive https://github.com/benmagnifico/DriveJev.git
cd DriveJev/jevpilot                 # cloned without --recursive?  git submodule update --init
(cd third_party/jevpilot && npm ci)  # three.js for the driving world
conda create -n drivejev python=3.10 -y && conda activate drivejev
pip install -r requirements.txt
npm install playwright && npx playwright install chromium      # headless Chrome for closed-loop runs
hf download benmagnifico/DriveJev-4B --include "drivejev_config.json" "backbone/*" "modules/jevpilot/*" \
    --local-dir checkpoints/DriveJev-4B
```

If Triton cannot find `ptxas` when the linear-attention kernels compile, point `TRITON_PTXAS_PATH` at the one from your CUDA toolkit.

## Quick start

```bash
python examples/predict.py --model checkpoints/DriveJev-4B
python serve/serve.py --model checkpoints/DriveJev-4B --port 9031     # HTTP service used by the simulator and demo
```

## Closed-loop evaluation

Episodes run in headless Chrome: JevPilot physics at 20 Hz, cameras and decisions at 4 Hz.

```bash
python serve/serve.py --model checkpoints/DriveJev-4B --port 9031 &
node simulator/run.mjs --jobs eval/suites/interaction_test.json --out runs/itest --workers 4 --model-url http://127.0.0.1:9031/predict
node simulator/run.mjs --jobs eval/suites/interaction_test.json --out runs/itest-teacher --set policy=teacher
node simulator/run.mjs --jobs eval/suites/test.json --out runs/test --workers 4
python eval/summarize.py runs/itest runs/itest-teacher
```

`--set realtime=true` runs in real time (use one worker) and `--set aeb=true` turns on the collision-mitigation brake. Metric definitions are in [docs/evaluation.md](docs/evaluation.md) and the suites in [docs/scenarios.md](docs/scenarios.md).

## Live demo

```bash
DRIVEJEV_MODEL=checkpoints/DriveJev-4B bash demo/start.sh      # model service :9031 + web app :9030
```

Open <http://127.0.0.1:9030> and press **J** to engage. The panel shows what the model saw, the state it read and the probability of every offered behaviour. Details: [demo/README.md](demo/README.md).

## Documentation

| Doc | Contents |
| --- | --- |
| [docs/model.md](docs/model.md) | prompt, encoder, decision head, training |
| [docs/simulator.md](docs/simulator.md) | clock, cameras, behaviours, executor, perception, teacher |
| [docs/scenarios.md](docs/scenarios.md) | worlds, routes, hazard and interaction scenarios, test suites |
| [docs/evaluation.md](docs/evaluation.md) | metrics, protocols, result tables |
| [demo/README.md](demo/README.md) | the interactive demo |
