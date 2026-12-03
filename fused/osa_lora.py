# Differential LoRA attention with orthogonal down-projection.
import torch, torch.nn as nn

from lora import LoRALinear
from diff_lora import DiffLoRAAttention


class OrthogonalLoRALinear(LoRALinear):

    def __init__(self, base: nn.Linear, r=8):
        super().__init__(base, r, alpha=r)
        self.A = nn.Parameter(torch.zeros(base.out_features, r))
        self.B = nn.Parameter(torch.empty(r, base.in_features), requires_grad=False)
        nn.init.orthogonal_(self.B)

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            out = out + (x @ self.B.T) @ self.A.T
        return out


class OSADiffAttention(DiffLoRAAttention):


    def __init__(self, attn, r=8, causal=False, lambda_init=0.0):
        nn.Module.__init__(self)
        self.embed_dim = attn.q_proj.in_features
        self.num_heads = attn.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.causal = causal
        self.q1 = OrthogonalLoRALinear(attn.q_proj, r)
        self.q2 = OrthogonalLoRALinear(attn.q_proj, r)
        self.k = attn.k_proj.requires_grad_(False)
        self.v = OrthogonalLoRALinear(attn.v_proj, r)
        self.out_proj = attn.out_proj.requires_grad_(False)
        self.raw_lambda = nn.Parameter(torch.tensor(float(lambda_init)))

    @property
    def lam(self):
        return self.raw_lambda

    def forward(self, hidden_states, attention_mask=None, causal_attention_mask=None, output_attentions=False, **kwargs):
        b, l, _ = hidden_states.shape
        q1, k = self._heads(self.q1(hidden_states)), self._heads(self.k(hidden_states))
        v = self._heads(self.v(hidden_states))
        masks = (attention_mask, causal_attention_mask)
        attn = self._attn_map(q1, k, masks)
        if self.q1.enabled:
            q2 = self._heads(self.q2(hidden_states))
            attn = attn - self.lam * self._attn_map(q2, k, masks)
        out = (attn @ v).transpose(1, 2).reshape(b, l, self.embed_dim)
        return self.out_proj(out), (attn if output_attentions else None)


def inject_osa_lora(encoder, r=8, causal=False, lambda_init=0.0):

    layers = encoder.encoder.layers
    for layer in layers:
        layer.self_attn = OSADiffAttention(layer.self_attn, r, causal, lambda_init)
    return len(layers)


@torch.no_grad()
def clamp_osa_lambdas(model):
    for m in model.modules():
        if isinstance(m, OSADiffAttention):
            m.raw_lambda.clamp_(0.0, 1.0)
