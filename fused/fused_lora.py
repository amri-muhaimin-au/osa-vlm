# Fused LoRA: H = sum_j mu_j A_j B_j (old tasks in a buffer, the new task in a slot), and GOR subspaces.
import torch, torch.nn as nn
import torch.nn.functional as F

from lora import LoRALinear
from osa_lora import OSADiffAttention
from dataloader import dev


class FusedLoRALinear(LoRALinear):

    def __init__(self, base: nn.Linear, r=8):
        nn.Module.__init__(self)
        self.base = base.requires_grad_(False)
        self.r = r
        w = base.weight
        self.register_buffer("history", torch.zeros_like(w))
        self.register_buffer("B", torch.zeros(r, base.in_features, device=w.device, dtype=w.dtype))
        self.A = nn.Parameter(torch.zeros(base.out_features, r, device=w.device, dtype=w.dtype))
        self.enabled = True
        self.active = False
        self.M = None

    def forward(self, x, scale=None):
        if not self.enabled:
            return self.base(x)
        out = F.linear(x, self.base.weight + self.history, self.base.bias)
        if self.active:
            out = out + scale * ((x @ self.B.T) @ self.A.T)
        return out

    @torch.no_grad()
    def start(self, A, B):
        self.A.copy_(A)
        self.B.copy_(B)
        self.active = True

    @torch.no_grad()
    def commit(self, scale):
        self.history.add_(scale * (self.A @ self.B))
        self.A.zero_()
        self.B.zero_()
        self.active = False
        self.M = None


class FusedDiffAttention(OSADiffAttention):


    def __init__(self, attn, r=8, causal=False):
        nn.Module.__init__(self)
        self.embed_dim = attn.q_proj.in_features
        self.num_heads = attn.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.causal = causal
        self.q1 = FusedLoRALinear(attn.q_proj, r)
        self.q2 = FusedLoRALinear(attn.q_proj, r)
        self.k = attn.k_proj.requires_grad_(False)
        self.v = FusedLoRALinear(attn.v_proj, r)
        self.out_proj = attn.out_proj.requires_grad_(False)
        dev_ = attn.q_proj.weight.device
        self.raw_lambda = nn.Parameter(torch.tensor(0.0, device=dev_))
        self.mu = nn.Parameter(torch.tensor(1.0, device=dev_))

    def projections(self):
        return (self.q1, self.q2, self.v)

    def forward(self, hidden_states, attention_mask=None, causal_attention_mask=None, output_attentions=False, **kwargs):
        b, l, _ = hidden_states.shape
        masks = (attention_mask, causal_attention_mask)
        k = self._heads(self.k(hidden_states))
        v = self._heads(self.v(hidden_states, self.mu))
        attn = self._attn_map(self._heads(self.q1(hidden_states, self.mu)), k, masks)
        if self.q1.enabled:
            attn = attn - self.lam * self._attn_map(self._heads(self.q2(hidden_states, self.mu)), k, masks)
        out = (attn @ v).transpose(1, 2).reshape(b, l, self.embed_dim)
        return self.out_proj(out), (attn if output_attentions else None)


def inject_fused_lora(encoder, r=8, causal=False):

    layers = encoder.encoder.layers
    for layer in layers:
        layer.self_attn = FusedDiffAttention(layer.self_attn, r, causal)
    return len(layers)


def fused_blocks(model):
    return [m for m in model.modules() if isinstance(m, FusedDiffAttention)]


def fused_projections(model):

    return [m for m in model.modules() if isinstance(m, FusedLoRALinear)]


def mu_vector(model):

    return torch.stack([b.mu for b in fused_blocks(model)])


def trainable(model):

    return ([p.A for p in fused_projections(model)] + [b.mu for b in fused_blocks(model) if b.mu.requires_grad]
            + [b.raw_lambda for b in fused_blocks(model)])


def random_bases(model, seed):


    g = torch.Generator().manual_seed(seed)
    out = []
    for p in fused_projections(model):
        u, _, vh = torch.linalg.svd(torch.randn(p.B.shape, generator=g), full_matrices=False)
        out.append(u @ vh)
    return out


def lora_state(model):

    return {"A": [p.A.detach().cpu() for p in fused_projections(model)],
            "B": [p.B.detach().cpu() for p in fused_projections(model)],
            "lam": [b.raw_lambda.detach().cpu() for b in fused_blocks(model)]}


@torch.no_grad()
def start_task(model, B, A=None, lam=None, learn_mu=True, mu_init="one"):


    projs, blocks = fused_projections(model), fused_blocks(model)
    assert len(projs) == len(B) and (A is None or len(A) == len(projs)), "Different architecture"
    for i, p in enumerate(projs):
        assert p.B.shape == B[i].shape, f"Shape {tuple(B[i].shape)} vs {tuple(p.B.shape)}"
        p.start(torch.zeros_like(p.A) if A is None else A[i].to(p.A), B[i].to(p.B))
    if lam is not None:
        assert len(lam) == len(blocks), "Different architecture"
        for b, l in zip(blocks, lam):
            b.raw_lambda.copy_(l)
    for b in blocks:
        if learn_mu and mu_init == "uniform":
            b.mu.uniform_(0.5, 1.5)
        else:
            b.mu.fill_(1.0)
        b.mu.requires_grad_(learn_mu)


@torch.no_grad()
def commit_task(model):

    for b in fused_blocks(model):
        for p in b.projections():
            p.commit(b.mu.detach())
        b.mu.fill_(1.0)


@torch.no_grad()
def build_subspaces(model, tasks, idx, classes, bases, eps=0.95, workers=0):


    projs = fused_projections(model)
    assert len(projs) == len(bases)
    assert not any(p.active for p in projs), "build_subspaces() must run before start_task()"
    energy = {p: torch.zeros(p.r, p.r, device=dev) for p in projs}
    B_of = {p: B.to(dev) for p, B in zip(projs, bases)}

    def collect(m, inputs):
        c = inputs[0].reshape(-1, inputs[0].shape[-1]) @ B_of[m].T
        energy[m] += c.T @ c

    hooks = [p.register_forward_pre_hook(collect) for p in projs]
    model.eval()
    try:
        for x, _ in tasks.loader(idx, workers=workers):
            model.image_features(x.to(dev))
        model.text_features(classes)
    finally:
        for h in hooks:
            h.remove()

    ks = []
    for p in projs:
        vals, vecs = torch.linalg.eigh(energy[p])
        vals, vecs = vals.flip(0).clamp_min(0), vecs.flip(1)
        if vals.sum() <= 0:
            p.M = vecs[:, :0]
        else:
            k = min(int((vals.cumsum(0) / vals.sum() < eps).sum()) + 1, p.r)
            p.M = vecs[:, :k]
        ks.append(p.M.shape[1])
    return sum(ks) / len(ks), projs[0].r
