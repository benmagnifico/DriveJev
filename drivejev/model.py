"""DriveJev: one frozen driving VLM backbone plus decision modules.

    from drivejev import DriveJev
    model = DriveJev.from_pretrained("benmagnifico/DriveJev-4B", modules=["driving", "qa"])
    out = model.decide(images, ego, nav, recent_actions, options)        # driving module
    out = model.answer(images, question, options)                         # question-answering module

Each module is a LoRA adapter on the language layers of the backbone plus a decision head. All
modules share one backbone instance; a call switches to the adapter of its module. One forward
pass gives the probability of every offered option, with no token generation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from .heads import build_head
from .prompts import DrivingPrompt, QuestionPrompt, entropy

DEFAULT_REPO = "benmagnifico/DriveJev-4B"
LORA_TARGETS = (r"language_model\.layers\.\d+\.(self_attn|linear_attn|mlp)\."
                r"(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj|gate_proj|up_proj|down_proj)")


def _local_root(path, modules, revision=None):
    if Path(path).is_dir():
        return Path(path)
    from huggingface_hub import hf_hub_download, snapshot_download
    config = json.loads(Path(hf_hub_download(str(path), "drivejev_config.json", revision=revision)).read_text())
    dirs = [config["modules"][config.get("aliases", {}).get(m, m)] for m in modules]
    patterns = ["drivejev_config.json", f"{config['backbone']}/*"] + [f"{d}/*" for d in dirs]
    return Path(snapshot_download(str(path), revision=revision, allow_patterns=patterns))


def load_backbone(backbone_dir, device="cuda:0", dtype=torch.bfloat16):
    """The VLM body (vision encoder + language model, no LM head) of the released backbone folder.

    The folder holds the unmodified Qwen-Drive-1.0-4B checkpoint; its VLM weights carry the prefix
    `vlm.model.` and its VLM configuration sits under `vlm_config`."""
    from transformers import AutoConfig, AutoModel
    from transformers.utils import logging
    backbone_dir = Path(backbone_dir)
    vlm_config = AutoConfig.for_model(**json.loads((backbone_dir / "config.json").read_text())["vlm_config"])
    verbosity = logging.get_verbosity()
    logging.set_verbosity_error()   # the checkpoint also holds the trajectory planner, which is not loaded
    try:
        backbone = AutoModel.from_pretrained(backbone_dir, config=vlm_config, dtype=dtype, device_map={"": "cpu"},
                                             attn_implementation="eager", key_mapping={r"^vlm\.model\.": ""})
    finally:
        logging.set_verbosity(verbosity)
    backbone.config.text_config.use_cache = False
    backbone.requires_grad_(False)
    return backbone.to(device=device, dtype=dtype).eval()


class Module:
    def __init__(self, name, root, spec, device):
        from safetensors.torch import load_file
        self.name, self.dir = name, root
        self.kind = spec["kind"]                               # "driving" or "question_answering"
        self.spec = spec
        self.temperature = float(spec.get("temperature", 1.0))
        self.vision_attn = spec.get("vision_attn", "eager")
        self.adapter_dir = root / spec["adapter"] if spec.get("adapter") else None
        self.head = build_head(spec["head_config"])
        self.head.load_state_dict(load_file(str(root / spec["head"])), strict=True)
        self.head = self.head.to(device).eval()


class DriveJev:
    def __init__(self, backbone, tokenizer, backbone_dir, modules, merged=False):
        self.peft = backbone
        self.raw = backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone
        self.device = next(self.raw.parameters()).device
        self.modules = modules
        self.merged = merged
        self.driving_prompt = DrivingPrompt(backbone_dir, tokenizer)
        self.question_prompt = QuestionPrompt(backbone_dir, tokenizer)
        self.active = None

    @classmethod
    def from_pretrained(cls, path=DEFAULT_REPO, modules=("driving", "qa"), device="cuda:0", merge=False, revision=None):
        """path: a local copy of the release or a Hugging Face repo id. modules: names from drivejev_config.json
        ("driving" = the default driving module, "driving-seed42/43/44", "qa"). merge=True adds the LoRA update
        into the backbone weights (one module only); unmerged modules share one backbone and switch by adapter."""
        from transformers import AutoTokenizer
        modules = [modules] if isinstance(modules, str) else list(modules)
        root = _local_root(path, modules, revision)
        config = json.loads((root / "drivejev_config.json").read_text())
        aliases = config.get("aliases", {})
        backbone_dir = root / config["backbone"]
        tokenizer = AutoTokenizer.from_pretrained(backbone_dir)
        backbone = load_backbone(backbone_dir, device=device)
        loaded = {}
        for name in modules:
            key = aliases.get(name, name)
            mdir = root / config["modules"][key]
            spec = json.loads((mdir / "module.json").read_text())
            loaded[name] = Module(key, mdir, spec, backbone.device if hasattr(backbone, "device") else device)
        adapters = [m for m in loaded.values() if m.adapter_dir is not None]
        if merge and len(adapters) != 1:
            raise ValueError("merge=True needs exactly one module with an adapter")
        if adapters:
            from peft import PeftModel
            first = adapters[0]
            backbone = PeftModel.from_pretrained(backbone, first.adapter_dir, adapter_name=first.name)
            for m in adapters[1:]:
                backbone.load_adapter(m.adapter_dir, adapter_name=m.name)
            backbone.eval()
            if merge:
                backbone = backbone.merge_and_unload()
        return cls(backbone, tokenizer, backbone_dir, loaded, merged=merge)

    # ------------------------------------------------------------------------------------------ internals
    def _activate(self, module):
        if self.active is module:
            return
        if not self.merged and module.adapter_dir is not None:
            self.peft.set_adapter(module.name)
        self.raw.visual.config._attn_implementation = module.vision_attn
        self.active = module

    @torch.no_grad()
    def _hidden(self, compiled, module):
        self._activate(module)
        c = compiled.to(self.device)
        inp = c.model_inputs
        pos, _ = self.raw.get_rope_index(input_ids=inp["input_ids"], mm_token_type_ids=inp["mm_token_type_ids"],
                                         image_grid_thw=inp.get("image_grid_thw"), attention_mask=inp["attention_mask"])
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            h = self.peft(**inp, position_ids=pos, use_cache=False, return_dict=True).last_hidden_state[0]
        return h[c.decision_position], h[c.option_positions], h[c.state_position]

    def _score(self, compiled, module, started):
        compiled_at = time.perf_counter()
        decision, options, state = self._hidden(compiled, module)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        encoded_at = time.perf_counter()
        logits = module.head(decision[None], options[None], state[None])[0]
        probabilities = (logits / module.temperature).softmax(-1).cpu().tolist()
        done = time.perf_counter()
        timing = {"preprocess_ms": (compiled_at - started) * 1e3, "backbone_ms": (encoded_at - compiled_at) * 1e3,
                  "head_ms": (done - encoded_at) * 1e3, "total_ms": (done - started) * 1e3}
        return probabilities, timing

    def _module(self, name, kind):
        module = self.modules[name]
        if module.kind != kind:
            raise ValueError(f"module {name!r} is a {module.kind} module")
        return module

    # ------------------------------------------------------------------------------------------ public API
    def decide(self, images, ego, nav, recent_actions, options, module="driving"):
        """Probabilities of the offered meta-actions. Returns {"options", "probabilities", "choice", "confidence",
        "entropy", "tokens", "timing"}; options are in the canonical order the module reads them."""
        started = time.perf_counter()
        m = self._module(module, "driving")
        compiled = self.driving_prompt(images, ego, nav, recent_actions, options)
        probabilities, timing = self._score(compiled, m, started)
        best = max(range(len(probabilities)), key=probabilities.__getitem__)
        return {"options": compiled.option_ids, "probabilities": probabilities, "choice": compiled.option_ids[best],
                "confidence": probabilities[best], "entropy": entropy(probabilities), "tokens": compiled.tokens,
                "timing": timing}

    def answer(self, images, question, options, context=None, order=None, module="qa"):
        """Probabilities of the options of a multiple-choice driving question, in the original option order.
        Returns {"probabilities", "choice" (index), "letter", "confidence", "tokens", "timing"}."""
        started = time.perf_counter()
        m = self._module(module, "question_answering")
        compiled = self.question_prompt(images, question, options, context=context, order=order)
        shown, timing = self._score(compiled, m, started)
        probabilities = [0.0] * len(shown)
        for j, c in enumerate(compiled.option_ids):
            probabilities[int(c)] = shown[j]
        best = max(range(len(probabilities)), key=probabilities.__getitem__)
        return {"probabilities": probabilities, "choice": best, "letter": chr(ord("A") + best),
                "confidence": probabilities[best], "tokens": compiled.tokens, "timing": timing}

    def conformal_q_hat(self, module="driving"):
        """The q_hat fitted for the module's slow-down rule (target coverage 90%), if the module has one."""
        return (self.modules[module].spec.get("conformal") or {}).get("q_hat")
