"""The DriveJev decision head.

The head reads three kinds of last-layer hidden states of the backbone: the decision token at the
end of the prompt (h_d), the end of the state or question text (h_s) and the last token of every
option (h_k). It forms one query and one key per option and normalises the scores over the offered
options only:

    q   = MLP_q([LN(h_d); LN(h_s)])
    k_k = MLP_k(LN(h_k))
    z_k = q . k_k / sqrt(d_h),    p_k = softmax_k(z_k / T)
"""
import math

import torch
from torch import nn


class PointerMLPHead(nn.Module):
    kind = "pointer_mlp"

    def __init__(self, hidden_size=2560, projection_dim=256, width=512, dropout=0.1, **unused):
        super().__init__()
        self.norm_d = nn.LayerNorm(hidden_size)
        self.norm_s = nn.LayerNorm(hidden_size)
        self.norm_c = nn.LayerNorm(hidden_size)
        self.q = nn.Sequential(nn.Linear(2 * hidden_size, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, projection_dim))
        self.k = nn.Sequential(nn.Linear(hidden_size, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, projection_dim))
        self.scale = 1 / math.sqrt(projection_dim)
        self.config = {"kind": self.kind, "hidden_size": hidden_size, "projection_dim": projection_dim, "width": width,
                       "dropout": dropout}

    def forward(self, decision, options, state):
        """decision [B, H], options [B, K, H], state [B, H] -> logits [B, K] (FP32)."""
        with torch.autocast(device_type=decision.device.type, enabled=False):
            q = self.q(torch.cat([self.norm_d(decision.float()), self.norm_s(state.float())], -1))
            return (self.k(self.norm_c(options.float())) * q.unsqueeze(-2)).sum(-1) * self.scale


class PointerHead(nn.Module):
    """Linear variant (used by the "linear head" ablation and by early JevPilot modules)."""
    kind = "pointer"

    def __init__(self, hidden_size=2560, projection_dim=256, **unused):
        super().__init__()
        self.q = nn.Linear(hidden_size, projection_dim)
        self.k = nn.Linear(hidden_size, projection_dim)
        self.scale = 1 / math.sqrt(projection_dim)
        self.config = {"kind": self.kind, "hidden_size": hidden_size, "projection_dim": projection_dim}

    def forward(self, decision, options, state=None):
        with torch.autocast(device_type=decision.device.type, enabled=False):
            return (self.k(options.float()) * self.q(decision.float()).unsqueeze(-2)).sum(-1) * self.scale


HEADS = {cls.kind: cls for cls in (PointerMLPHead, PointerHead)}


def build_head(config):
    return HEADS[config["kind"]](**{k: v for k, v in config.items() if k != "kind"})
