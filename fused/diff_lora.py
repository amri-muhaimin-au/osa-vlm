# Differential LoRA attention.
import math
import torch, torch.nn as nn

from lora import LoRALinear


class DiffLoRAAttention(nn.Module):
    def __init__(self, attn, r=8, alpha=16, causal=False, lambda_init=0.2, lambda_max=0.8):
        super().__init__()
        self.embed_dim = attn.q_proj.in_features
        self.num_heads = attn.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.causal = causal
        self.lambda_max = lambda_max

        self.q = LoRALinear(attn.q_proj, r, alpha)
        self.k_pos = LoRALinear(attn.k_proj, r, alpha)
        self.k_neg = LoRALinear(attn.k_proj, r, alpha)
        self.v = LoRALinear(attn.v_proj, r, alpha)
        self.out_proj = attn.out_proj.requires_grad_(False)
        ratio = lambda_init / lambda_max
        self.raw_lambda = nn.Parameter(torch.tensor(math.log(ratio / (1 - ratio))))

    @property
    def lam(self):
        return self.lambda_max * torch.sigmoid(self.raw_lambda)

    def _heads(self, x):
        b, l, _ = x.shape
        return x.view(b, l, self.num_heads, self.head_dim).transpose(1, 2)

    def _attn_map(self, q, k, masks):
        s = (q @ k.transpose(-1, -2)) * self.scale
        for m in masks:
            if m is None:
                continue
            s = s.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else s + m
        if self.causal:
            l = s.shape[-1]
            future = torch.ones(l, l, dtype=torch.bool, device=s.device).triu(1)
            s = s.masked_fill(future, float("-inf"))
        return torch.softmax(s.float(), dim=-1).to(q.dtype)

    def forward(self, hidden_states, attention_mask=None, causal_attention_mask=None, output_attentions=False, **kwargs):
        b, l, _ = hidden_states.shape
        q = self._heads(self.q(hidden_states))
        k_pos, k_neg = self._heads(self.k_pos(hidden_states)), self._heads(self.k_neg(hidden_states))
        v = self._heads(self.v(hidden_states))
        masks = (attention_mask, causal_attention_mask)
        lam = self.lam
        attn = (self._attn_map(q, k_pos, masks) - lam * self._attn_map(q, k_neg, masks)) / (1 - lam)
        out = (attn @ v).transpose(1, 2).reshape(b, l, self.embed_dim)
        return self.out_proj(out), (attn if output_attentions else None)


def inject_diff_lora(encoder, r=8, alpha=16, causal=False, lambda_init=0.2, lambda_max=0.8):

    layers = encoder.encoder.layers
    for layer in layers:
        layer.self_attn = DiffLoRAAttention(layer.self_attn, r, alpha, causal, lambda_init, lambda_max)
    return len(layers)


def diff_lambda_parameters(model):
    return [m.raw_lambda for m in model.modules() if isinstance(m, DiffLoRAAttention)]


def diff_lambda_values(model):
    return [m.lam.item() for m in model.modules() if isinstance(m, DiffLoRAAttention)]


def diff_lambda_state_dict(model):
    return {k: v for k, v in model.state_dict().items() if k.endswith(".raw_lambda")}
