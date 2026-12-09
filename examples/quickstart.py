"""DriveJev quickstart: one driving decision and one driving question on a bundled Bench2Drive frame.

    python examples/quickstart.py                       # weights from Hugging Face (benmagnifico/DriveJev-4B)
    python examples/quickstart.py --model /path/to/DriveJev-4B
"""
import argparse
import json
from pathlib import Path

from drivejev import DriveJev, slow_down

HERE = Path(__file__).parent / "bench2drive_t_junction"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="benmagnifico/DriveJev-4B")
    a = ap.parse_args()
    step = json.loads((HERE / "decision.json").read_text())
    images = {cam: str(HERE / name) for cam, name in step["images"].items()}

    model = DriveJev.from_pretrained(a.model, modules=["driving", "qa"])

    # 1. Driving module: one probability per meta-action offered by the low-level planner.
    out = model.decide(images, step["ego"], step["nav"], step["recent_actions"], step["options"])
    print(f"Driving module ({out['tokens']} tokens, {out['timing']['total_ms']:.0f} ms)")
    for option, p in sorted(zip(out["options"], out["probabilities"]), key=lambda x: -x[1])[:5]:
        print(f"  {option:<28s} {p:.3f}")

    # 2. Conformal slow-down: lower the speed command by one level when the prediction set holds several options.
    action, lowered = slow_down(out["options"], out["probabilities"], model.conformal_q_hat("driving"),
                                speed_mps=step["ego"]["speed_mps"])
    print(f"  executed: {action}{'  (one level slower)' if lowered else ''}")

    # 3. Question-answering module: a multiple-choice question about the same scene.
    answer = model.answer(
        images=[{"image": images["cam_front"], "camera": "FRONT", "t_offset_s": 0.0}],
        question="What should the ego vehicle do at this junction right now?",
        options=["Drive through the junction", "Stay stopped behind the stop line", "Reverse away from the junction",
                 "Change to the left lane"])
    print(f"Question-answering module ({answer['timing']['total_ms']:.0f} ms): option {answer['letter']}, "
          f"probabilities {[round(p, 3) for p in answer['probabilities']]}")


if __name__ == "__main__":
    main()
