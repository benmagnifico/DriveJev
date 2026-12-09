"""Open-loop replay of a NAVSIM (OpenScene / nuPlan) log with the DriveJev question-answering module.

Every 0.5 s the module reads the last four front-camera frames (1.5 s of history), the ego speed,
the longitudinal acceleration and the route command, and returns one probability for each option
of a speed question. The car follows the recorded drive: the model output is not fed back.

    python demo/replay_navsim.py --navsim-root /path/to/navsim/dataset --split test \\
        --log 2021.06.28.18.03.27_veh-14_00620_01581 --start 20 --steps 24 --out runs/replay/scene.jsonl

Then render a video with demo/render_replay.py.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

QUESTION = "What should the ego vehicle do with its speed over the next few seconds?"
OPTIONS = [
    "Speed up",
    "Keep a steady speed",
    "Reduce speed",
    "Brake smoothly to a full stop",
    "Remain at a standstill",
    "Creep forward slowly",
    "Give way to the other road user",
]
SHORT = ["Speed up", "Keep speed", "Slow down", "Stop", "Stay stopped", "Creep", "Give way"]
NAV_TEXT = ["the route continues to the left", "the route continues straight ahead", "the route continues to the right",
            "no route information"]
CONTEXT = ("Front camera images are given at 0.5 second spacing, oldest first; the last image is the current moment. "
           "Current ego speed: {v:.1f} m/s. Current longitudinal acceleration: {a:+.1f} m/s^2. Navigation: {nav}.")
HISTORY = 3          # frames before the current one, 0.5 s apart


def command_index(frame):
    c = np.asarray(frame["driving_command"])
    return int(np.argmax(c)) if c.sum() > 0 else 3


def step_input(frames, i, blobs):
    """Images, context and display fields of decision step i (the frame index in the log)."""
    t0 = frames[i]["timestamp"]
    images = []
    for j in range(i - HISTORY, i + 1):
        path = blobs / frames[j]["cams"]["CAM_F0"]["data_path"]
        images.append({"image": str(path), "camera": "CAM_F0", "t_offset_s": round((frames[j]["timestamp"] - t0) / 1e6, 3)})
    state = np.asarray(frames[i]["ego_dynamic_state"], dtype=float)
    speed, accel, cmd = float(np.hypot(state[0], state[1])), float(state[2]), command_index(frames[i])
    context = CONTEXT.format(v=speed, a=accel, nav=NAV_TEXT[cmd])
    return images, context, {"speed_mps": speed, "accel_mps2": accel, "navigation": ["left", "straight", "right", "none"][cmd]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--navsim-root", required=True, help="folder with navsim_logs/ and sensor_blobs/")
    ap.add_argument("--split", default="test")
    ap.add_argument("--log", required=True, help="log name, i.e. navsim_logs/<split>/<log>.pkl")
    ap.add_argument("--start", type=int, default=HISTORY, help="first decision frame (at least 3)")
    ap.add_argument("--steps", type=int, default=24, help="number of decisions, 0.5 s apart")
    ap.add_argument("--model", default="benmagnifico/DriveJev-4B", help="Hugging Face repo id or local copy")
    ap.add_argument("--out", required=True, help="output JSONL, one line per decision")
    a = ap.parse_args()

    from drivejev import DriveJev
    root = Path(a.navsim_root)
    frames = pickle.load(open(root / "navsim_logs" / a.split / f"{a.log}.pkl", "rb"))
    blobs = root / "sensor_blobs" / a.split
    start = max(a.start, HISTORY)
    stop = min(len(frames), start + a.steps)
    model = DriveJev.from_pretrained(a.model, modules=["qa"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for i in range(start, stop):
            images, context, shown = step_input(frames, i, blobs)
            r = model.answer(images, QUESTION, OPTIONS, context=context)
            rec = {"log": a.log, "frame": i, "token": frames[i]["token"], "time_s": round((frames[i]["timestamp"] -
                   frames[start]["timestamp"]) / 1e6, 2), "image": images[-1]["image"], **shown, "question": QUESTION,
                   "options": OPTIONS, "short": SHORT, "probabilities": r["probabilities"], "choice": r["choice"],
                   "latency_ms": r["timing"]["total_ms"]}
            f.write(json.dumps(rec) + "\n")
            print(f"t={rec['time_s']:5.1f}s v={shown['speed_mps']:4.1f} m/s  {SHORT[r['choice']]:<12} "
                  f"p={r['confidence']:.2f}  {r['timing']['total_ms']:.0f} ms", flush=True)


if __name__ == "__main__":
    main()
