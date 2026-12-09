"""Prompt compilers of the two DriveJev decision modules.

Both write one decision as a multiple-choice question in plain ChatML (no system turn):

    <|im_start|>user\\n
    <CAMERA VIEW> relative_time=...s\\n <vision_start><image>...<vision_end>     one block per image
    \\nContext:\\n{state or context}            driving: ego state, route command, recent actions
    \\nQuestion:\\n{question}
    \\nChoose the best option.\\n
    Option ...: {option text}\\n                 one line per offered option
    <|im_end|>\\n<|im_start|>assistant\\nDecision:

Every text piece is tokenized separately, so the positions the decision head reads are exact:
  state position     last token of the state (driving) or of the question (question answering)
  option positions   last token of every option line
  decision position  the final "Decision:" token
The prompt is never truncated: a prompt longer than the module's limit raises PromptTooLong.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass

import torch

from .vision import ImagePatcher, to_pil


class PromptTooLong(ValueError):
    pass


@dataclass
class Compiled:
    model_inputs: dict          # input_ids, attention_mask, mm_token_type_ids, pixel_values, image_grid_thw (batch 1)
    decision_position: int
    option_positions: list
    state_position: int
    option_ids: list            # option identifier at each encoded position
    tokens: int

    def to(self, device, dtype=torch.bfloat16):
        inputs = {k: v.to(device=device, dtype=dtype if k == "pixel_values" else v.dtype) for k, v in self.model_inputs.items()}
        return Compiled(inputs, self.decision_position, self.option_positions, self.state_position, self.option_ids,
                        self.tokens)


class _Base:
    def __init__(self, backbone_dir, tokenizer):
        self.tokenizer = tokenizer
        self.patcher = ImagePatcher(backbone_dir, tokenizer)
        p = self.patcher
        self._user = [p.im_start_id] + self._encode("user") + p.newline_ids
        self._assistant = [p.im_end_id] + p.newline_ids + [p.im_start_id] + self._encode("assistant") + p.newline_ids

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _vision(self, label_ids, count):
        p = self.patcher
        return label_ids + [p.vision_start_id] + [p.image_token_id] * count + [p.vision_end_id]

    def _inputs(self, prompt, patches, grids):
        input_ids = torch.tensor([prompt], dtype=torch.long)
        inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids),
                  "mm_token_type_ids": (input_ids == self.patcher.image_token_id).long()}
        if patches:
            inputs.update(pixel_values=torch.cat(patches), image_grid_thw=torch.tensor(grids, dtype=torch.long))
        return inputs


# ================================================================================================ driving module
DIRECTIONS = ("FOLLOW_LANE", "GO_STRAIGHT", "TURN_LEFT", "TURN_RIGHT", "CHANGE_LANE_LEFT", "CHANGE_LANE_RIGHT",
              "DEVIATE_LEFT", "DEVIATE_RIGHT")
SPEEDS = ("KEEP", "ACCELERATE", "DECELERATE", "STOP")
DIRECTION_TEXT = {"FOLLOW_LANE": "follow the current lane", "GO_STRAIGHT": "go straight through the junction",
                  "TURN_LEFT": "turn left", "TURN_RIGHT": "turn right", "CHANGE_LANE_LEFT": "change to the left lane",
                  "CHANGE_LANE_RIGHT": "change to the right lane", "DEVIATE_LEFT": "shift slightly left inside the lane",
                  "DEVIATE_RIGHT": "shift slightly right inside the lane"}
SPEED_TEXT = {"KEEP": "keep the current speed", "ACCELERATE": "speed up", "DECELERATE": "slow down", "STOP": "stop"}
NAV_COMMANDS = {-1: "VOID", 1: "LEFT", 2: "RIGHT", 3: "STRAIGHT", 4: "LANEFOLLOW", 5: "CHANGELANELEFT", 6: "CHANGELANERIGHT"}
DRIVING_QUESTION = ("Which meta-action should the ego vehicle take next? Each option is a direction key plus a speed key; "
                    "a low-level planner executes the chosen one.")
# camera -> (prompt label, time relative to the decision in s, size the image is resized to)
DRIVING_CAMERAS = (("cam_front_prev", "<FRONT VIEW>", -0.5, (544, 288)),
                   ("cam_front", "<FRONT VIEW>", 0.0, (1280, 704)),
                   ("cam_front_left", "<FRONT LEFT VIEW>", 0.0, (544, 288)),
                   ("cam_front_right", "<FRONT RIGHT VIEW>", 0.0, (544, 288)))
DRIVING_MAX_TOKENS = 2048
JPEG_QUALITY = 20          # Bench2Drive camera frames were stored and sent as JPEG quality 20


def option_id(direction, speed):
    return f"{direction}+{speed}"


def parse_option(option):
    """'FOLLOW_LANE+KEEP', ('FOLLOW_LANE', 'KEEP') or {'direction': ..., 'speed': ...} -> (direction, speed)."""
    if isinstance(option, str):
        direction, speed = option.split("+")
    elif isinstance(option, dict):
        direction, speed = option["direction"], option["speed"]
    else:
        direction, speed = option
    if direction not in DIRECTIONS or speed not in SPEEDS:
        raise ValueError(f"unknown meta-action {option!r}; directions {DIRECTIONS}, speeds {SPEEDS}")
    return direction, speed


def canonical_order(options):
    """Options sorted the way the module was trained: direction first, then speed, in the order of DIRECTIONS / SPEEDS."""
    parsed = sorted({parse_option(o) for o in options}, key=lambda a: (DIRECTIONS.index(a[0]), SPEEDS.index(a[1])))
    if len(parsed) != len(options):
        raise ValueError("duplicate options")
    return parsed


def option_text(direction, speed):
    return f"{direction} + {speed} ({DIRECTION_TEXT[direction]}, {SPEED_TEXT[speed]})"


def _fixed(x, nd):
    s = f"{x:.{nd}f}"
    return "0." + "0" * nd if s.lstrip("-") == "0." + "0" * nd else s


def _clip(x, lo, hi):
    return min(hi, max(lo, float(x)))


def _command(c):
    if isinstance(c, dict):
        return c["name"]
    if isinstance(c, int):
        return NAV_COMMANDS[c]
    if c not in NAV_COMMANDS.values():
        raise ValueError(f"route command {c!r} not in {sorted(NAV_COMMANDS.values())}")
    return c


def _action_text(a):
    if a is None:
        return "none"
    d, s = parse_option(a)
    return f"{d} + {s}"


def driving_state_text(ego, nav, recent_actions):
    """Compact JSON of the vehicle-side state, with fixed decimals and clipped ranges."""
    sp = _fixed(_clip(ego["speed_mps"], -10.0, 60.0), 2)
    ax, ay = (_fixed(_clip(v, -8.0, 8.0), 2) for v in list(ego.get("accel_imu_mps2", [0.0, 0.0, 0.0]))[:2])
    tn = [_fixed(_clip(v, -150.0, 150.0), 1) for v in nav["target_near_ego_m"]]
    tf = [_fixed(_clip(v, -150.0, 150.0), 1) for v in nav["target_far_ego_m"]]
    ra = recent_actions or {}
    return ('{"speed_mps":%s,"accel_mps2_fwd_right":[%s,%s],'
            '"nav_near":{"command":"%s","target_m_fwd_right":[%s,%s]},'
            '"nav_far":{"command":"%s","target_m_fwd_right":[%s,%s]},'
            '"recent_actions":{"t-0.5s":"%s","t-1.0s":"%s"}}'
            % (sp, ax, ay, _command(nav["command_near"]), tn[0], tn[1], _command(nav["command_far"]), tf[0], tf[1],
               _action_text(ra.get("t_minus_0_5s")), _action_text(ra.get("t_minus_1_0s"))))


def as_q20_jpeg_image(image):
    """The image the driving module expects: decoded from JPEG quality 20, RGB.

    JPEG bytes are decoded as they are (Bench2Drive frames are already quality 20). Other images
    are first encoded at quality 20 with 4:2:0 chroma subsampling, as the training frames were."""
    from PIL import Image
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image)).convert("RGB")
    pil = to_pil(image)
    if pil.format == "JPEG" and not isinstance(image, Image.Image):
        return pil.convert("RGB")          # a JPEG file on disk, decoded as it is
    pil = pil.convert("RGB")
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=JPEG_QUALITY, subsampling=2)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


class DrivingPrompt(_Base):
    """Prompt of the driving module: four camera images, the ego state and the offered meta-actions."""

    def __init__(self, backbone_dir, tokenizer):
        super().__init__(backbone_dir, tokenizer)
        f = self.patcher.factor
        self._labels = {cam: self._encode(f"{label} relative_time={t:g}s\n") for cam, label, t, _ in DRIVING_CAMERAS}
        self._counts = {cam: (w // f) * (h // f) for cam, _, _, (w, h) in DRIVING_CAMERAS}

    def __call__(self, images, ego, nav, recent_actions, options):
        """images: {cam_front_prev, cam_front, cam_front_left, cam_front_right} -> JPEG bytes, path or PIL image.
        ego: {speed_mps, accel_imu_mps2 [x fwd, y right, z]}; nav: {command_near, target_near_ego_m [fwd, right],
        command_far, target_far_ego_m}; recent_actions: {t_minus_0_5s, t_minus_1_0s} executed meta-actions or None;
        options: the offered meta-actions (2 to 16)."""
        offered = canonical_order(options)
        if not 2 <= len(offered) <= 16:
            raise ValueError(f"{len(offered)} options offered; the driving module takes 2 to 16")
        ids, patches, grids = [], [], []
        for cam, _, _, size in DRIVING_CAMERAS:
            patch, (rows, cols) = self.patcher.patchify(as_q20_jpeg_image(images[cam]), target_size=size)
            patches.append(patch)
            grids.append((1, rows, cols))
            ids += self._vision(self._labels[cam], self._counts[cam])
        post = self._encode("\nContext:\n" + driving_state_text(ego, nav, recent_actions))
        state_rel = len(post) - 1
        post += self._encode("\nQuestion:\n" + DRIVING_QUESTION) + self._encode("\nChoose the best option.\n")
        rel = []
        for j, (d, s) in enumerate(offered):
            post += self._encode(f"Option {j + 1}: " + option_text(d, s))
            rel.append(len(post) - 1)
            post += self._encode("\n")
        post += self._assistant + self._encode("Decision:")
        off = len(self._user) + len(ids)
        prompt = self._user + ids + post
        if len(prompt) > DRIVING_MAX_TOKENS:
            raise PromptTooLong(f"prompt has {len(prompt)} tokens > {DRIVING_MAX_TOKENS}")
        return Compiled(self._inputs(prompt, patches, grids), len(prompt) - 1, [off + x for x in rel], off + state_rel,
                        [option_id(d, s) for d, s in offered], len(prompt))


# ================================================================================================ question answering
LETTERS = [chr(ord("A") + i) for i in range(26)]
QA_PROFILE = {"max_tokens": 4096, "single_pixels": 921600, "temporal_current_pixels": 921600,
              "temporal_history_pixels": 174080, "surround_front_pixels": 409600, "surround_frontside_pixels": 262144,
              "surround_other_pixels": 147456, "surround_history_pixels": 102400, "image_token_cap": 3072,
              "min_image_pixels": 50176, "fit_scale_step": 0.9}
_CAMERAS = [
    ("FRONT", "<FRONT VIEW>", {"FRONT", "CAM_FRONT", "CAM_F0", "FRONT_CAMERA", "CAMERA_FRONT", "FRONT_WIDE", "F0"}),
    ("FRONT_LEFT", "<FRONT LEFT VIEW>", {"FRONT_LEFT", "CAM_FRONT_LEFT", "CAM_L0", "L0"}),
    ("FRONT_RIGHT", "<FRONT RIGHT VIEW>", {"FRONT_RIGHT", "CAM_FRONT_RIGHT", "CAM_R0", "R0"}),
    ("SIDE_LEFT", "<SIDE LEFT VIEW>", {"SIDE_LEFT", "CAM_L1", "L1", "LEFT"}),
    ("SIDE_RIGHT", "<SIDE RIGHT VIEW>", {"SIDE_RIGHT", "CAM_R1", "R1", "RIGHT"}),
    ("REAR_LEFT", "<REAR LEFT VIEW>", {"REAR_LEFT", "CAM_BACK_LEFT", "BACK_LEFT", "CAM_L2", "L2"}),
    ("REAR_RIGHT", "<REAR RIGHT VIEW>", {"REAR_RIGHT", "CAM_BACK_RIGHT", "BACK_RIGHT", "CAM_R2", "R2"}),
    ("REAR", "<REAR VIEW>", {"REAR", "BACK", "CAM_BACK", "CAM_B0", "B0"}),
    ("FRONT_TELE", "<FRONT TELE VIEW>", {"FRONT_TELE", "TELE"}),
]
_CAMERA_CANON = {alias: (rank, canon, label) for rank, (canon, label, aliases) in enumerate(_CAMERAS) for alias in aliases}


def canon_camera(tag):
    t = str(tag).strip().upper().replace("-", "_").replace(" ", "_")
    return _CAMERA_CANON.get(t, (len(_CAMERAS), "OTHER", "<CAMERA VIEW>"))


def _time_key(im):
    t, q = im.get("t_offset_s"), im.get("seq_index")
    return (0.0 if t is None else float(t), -1 if q is None else int(q))


def image_plan(images, profile=QA_PROFILE):
    """Image order (camera rank, then oldest to newest) and the pixel budget of each image."""
    if not images:
        return [], []
    cams = {canon_camera(im["camera"])[1] for im in images}
    newest = {}
    for im in images:
        c = canon_camera(im["camera"])[1]
        newest[c] = max(newest.get(c, (-1e9, -1)), _time_key(im))
    order = sorted(range(len(images)), key=lambda i: (canon_camera(images[i]["camera"])[0], str(images[i]["camera"]),
                                                      _time_key(images[i])))
    budgets = []
    for i in order:
        c = canon_camera(images[i]["camera"])[1]
        current = _time_key(images[i]) == newest[c]
        if len(cams) == 1:
            if len(images) == 1:
                budgets.append(profile["single_pixels"])
            else:
                budgets.append(profile["temporal_current_pixels"] if current else profile["temporal_history_pixels"])
        elif not current:
            budgets.append(profile["surround_history_pixels"])
        elif c == "FRONT":
            budgets.append(profile["surround_front_pixels"])
        elif c in ("FRONT_LEFT", "FRONT_RIGHT"):
            budgets.append(profile["surround_frontside_pixels"])
        else:
            budgets.append(profile["surround_other_pixels"])
    return order, budgets


class QuestionPrompt(_Base):
    """Prompt of the question-answering module: images, optional context, a question and its options (A, B, ...)."""

    def __init__(self, backbone_dir, tokenizer, profile=QA_PROFILE):
        super().__init__(backbone_dir, tokenizer)
        self.profile = dict(profile)

    def __call__(self, images, question, options, context=None, order=None):
        """images: list of {"image": path / bytes / PIL, "camera": "FRONT" etc., "t_offset_s": seconds before now
        (0 for the current frame, None if unknown), "seq_index": frame order when t_offset_s is None}.
        options: option texts in their original order; `order` optionally permutes how they are shown."""
        options = [" ".join(str(o).split()) for o in options]
        k = len(options)
        if not 2 <= k <= len(LETTERS):
            raise ValueError(f"{k} options; the question-answering module takes 2 to {len(LETTERS)}")
        order = list(range(k)) if order is None else list(order)
        if sorted(order) != list(range(k)):
            raise ValueError("order must be a permutation of the option indices")
        post = []
        if context and context.strip():
            post += self._encode("\nContext:\n" + context.strip())
        post += self._encode("\nQuestion:\n" + question.strip())
        state_rel = len(post) - 1
        post += self._encode("\nChoose the best option.\n")
        rel = []
        for j, c in enumerate(order):
            post += self._encode(f"Option {LETTERS[j]}: " + options[c])
            rel.append(len(post) - 1)
            post += self._encode("\n")
        post += self._assistant + self._encode("Decision:")
        dec_rel = len(post) - 1
        img_ids, patches, grids = self._images(images or [], len(self._user) + len(post))
        off = len(self._user) + len(img_ids)
        prompt = self._user + img_ids + post
        if len(prompt) > self.profile["max_tokens"]:
            raise PromptTooLong(f"prompt has {len(prompt)} tokens > {self.profile['max_tokens']}")
        return Compiled(self._inputs(prompt, patches, grids), off + dec_rel, [off + x for x in rel], off + state_rel,
                        [str(c) for c in order], len(prompt))

    def _images(self, images, text_tokens):
        """Image blocks. If the images do not fit, every budget is scaled by 0.9^k (floor 224x224 pixels)."""
        prof, p = self.profile, self.patcher
        order, budgets = image_plan(images, prof)
        pils, labels, seen = [], [], {}
        for i in order:
            im = images[i]
            _, canon, label = canon_camera(im["camera"])
            pils.append(to_pil(im["image"]).convert("RGB"))
            k = seen.get(canon, 0)
            seen[canon] = k + 1
            t = im.get("t_offset_s")
            labels.append(self._encode(f"{label} relative_time={float(t):g}s\n" if t is not None else f"{label} frame={k}\n"))
        fixed = sum(len(x) + 2 for x in labels)
        available = min(int(prof["image_token_cap"]), prof["max_tokens"] - text_tokens - fixed)
        step, floor = float(prof["fit_scale_step"]), int(prof["min_image_pixels"])
        k = 0
        while True:
            bud = [b if k == 0 else max(floor, int(b * step ** k)) for b in budgets]
            grid = [p.grid(*pil.size, b) for pil, b in zip(pils, bud)]
            if sum(g[2] for g in grid) <= available:
                break
            if all(b <= floor for b in bud) or k >= 80:
                raise PromptTooLong(f"images do not fit into {prof['max_tokens']} tokens")
            k += 1
        ids, patches, grids = [], [], []
        for pil, b, label, (rows, cols, count) in zip(pils, bud, labels, grid):
            patch, rc = p.patchify(pil, budget=b)
            if rc != (rows, cols):
                raise RuntimeError("patch grid differs from the planned grid")
            patches.append(patch)
            grids.append((1, rows, cols))
            ids += self._vision(label, count)
        return ids, patches, grids


def entropy(probabilities):
    return -sum(p * math.log(p) for p in probabilities if p > 0)
