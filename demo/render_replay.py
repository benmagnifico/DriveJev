"""Render a replay JSONL from demo/replay_navsim.py into an MP4 (and optionally a GIF).

Each decision is shown for 0.5 s: the current front frame with the ego speed and route command,
and a bar per option with the module's probability. The chosen option is drawn in coral.

    python demo/render_replay.py runs/replay/scene.jsonl --out runs/replay/scene.mp4 --gif runs/replay/scene.gif
Needs ffmpeg on PATH (or --ffmpeg /path/to/ffmpeg) for the MP4.
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK, MUTED, GRID = (30, 34, 53), (110, 115, 135), (226, 228, 236)
CORAL, INDIGO, BAR = (232, 69, 60), (75, 68, 198), (176, 172, 232)
FONT_DIRS = ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/Library/Fonts", "C:/Windows/Fonts")


def font(size, bold=False):
    names = ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf") if bold else ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf")
    for d in FONT_DIRS:
        for n in names:
            p = Path(d) / n
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def frame(rec, width=1280):
    cam = Image.open(rec["image"]).convert("RGB")
    cam_w = int(width * 0.64)
    cam = cam.resize((cam_w, round(cam.height * cam_w / cam.width)), Image.BICUBIC)
    height = cam.height + 2 * (cam.height // 2 % 2)
    canvas = Image.new("RGB", (width, height + height % 2), "white")
    canvas.paste(cam, (0, 0))
    d = ImageDraw.Draw(canvas)
    f_small, f_mid, f_big = font(18), font(21), font(24, bold=True)
    # overlay on the camera image
    d.rectangle((0, 0, cam_w, 40), fill=(20, 22, 34))
    d.text((14, 9), f"t = {rec['time_s']:.1f} s    speed {rec['speed_mps']:.1f} m/s    route: {rec['navigation']}",
           font=f_mid, fill="white")
    # option bars
    x0, x1 = cam_w + 24, width - 24
    d.text((x0, 18), "DriveJev option probabilities", font=f_big, fill=INK)
    d.text((x0, 50), "Q: speed over the next few seconds?", font=f_small, fill=MUTED)
    top, row = 96, (canvas.height - 120) / len(rec["short"])
    label_w = 142
    for k, (name, p) in enumerate(zip(rec["short"], rec["probabilities"])):
        y = top + k * row
        chosen = k == rec["choice"]
        d.text((x0, y + 4), name, font=font(19, bold=chosen), fill=CORAL if chosen else INK)
        bx0, bx1 = x0 + label_w, x1 - 58
        d.rectangle((bx0, y + 6, bx1, y + row - 12), fill=GRID)
        d.rectangle((bx0, y + 6, bx0 + (bx1 - bx0) * p, y + row - 12), fill=CORAL if chosen else BAR)
        d.text((bx1 + 8, y + 4), f"{p:.2f}", font=f_small, fill=CORAL if chosen else INK)
    d.text((x0, canvas.height - 26), "open-loop replay of a recorded NAVSIM log", font=font(15), fill=MUTED)
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replay", help="JSONL written by demo/replay_navsim.py")
    ap.add_argument("--out", required=True, help="output .mp4")
    ap.add_argument("--gif", help="optional .gif (half resolution)")
    ap.add_argument("--poster", help="optional .png of the middle frame")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    a = ap.parse_args()
    recs = [json.loads(line) for line in open(a.replay)]
    frames = [frame(r, a.width) for r in recs]
    with tempfile.TemporaryDirectory() as tmp:
        for i, im in enumerate(frames):
            im.save(f"{tmp}/{i:04d}.png")
        subprocess.run([a.ffmpeg, "-y", "-loglevel", "error", "-framerate", "2", "-i", f"{tmp}/%04d.png", "-r", "10",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", a.out], check=True)
    if a.gif:
        small = [im.resize((im.width // 2, im.height // 2), Image.LANCZOS) for im in frames]
        small[0].save(a.gif, save_all=True, append_images=small[1:], duration=500, loop=0, optimize=True)
    if a.poster:
        frames[len(frames) // 2].save(a.poster)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
