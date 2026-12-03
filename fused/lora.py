# LoRA linear layer.
import math
import torch, torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scaling = alpha / r
        self.enabled = True

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            out = out + self.scaling * (x @ self.A.T) @ self.B.T
        return out


def inject_lora(encoder, r=8, alpha=16, targets=("q_proj", "v_proj")):


    n = 0
    for module in list(encoder.modules()):
        for name in targets:
            layer = getattr(module, name, None)
            if isinstance(layer, nn.Linear):
                setattr(module, name, LoRALinear(layer, r, alpha)); n += 1
    return n


def lora_parameters(model):

    return [p for m in model.modules() if isinstance(m, LoRALinear) for p in (m.A, m.B) if p.requires_grad]


def set_lora_enabled(model, flag):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = flag


def lora_state_dict(model):
    return {k: v for k, v in model.state_dict().items() if k.endswith((".A", ".B"))}
