# CLIP ViT-B/16 with one differential LoRA expert per task (Section 4.1 of the paper).
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer

dev = "cuda" if torch.cuda.is_available() else "cpu"
CLIP_NAME = "openai/clip-vit-base-patch16"
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


class CLIPAdapt(nn.Module):
    # Classifier of Eq. 1: logits = scale * cos(image feature, text feature of the class prompt), no linear head.
    def __init__(self, classnames, prompt):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(CLIP_NAME).eval().requires_grad_(False)
        tok = CLIPTokenizer.from_pretrained(CLIP_NAME)
        t = tok([prompt.format(c.replace("_", " ")) for c in classnames], padding=True, return_tensors="pt")
        self.register_buffer("input_ids", t["input_ids"])
        self.register_buffer("attention_mask", t["attention_mask"])
        self.scale = self.clip.logit_scale.exp().item()            # 1/tau_c of CLIP (about 100), kept fixed
        for n, v in [("im_mean", IMNET_MEAN), ("im_std", IMNET_STD), ("clip_mean", CLIP_MEAN), ("clip_std", CLIP_STD)]:
            self.register_buffer(n, v)

    def image_features(self, x):
        x = (x * self.im_std + self.im_mean - self.clip_mean) / self.clip_std   # ImageNet -> CLIP normalization
        return F.normalize(self.clip.visual_projection(self.clip.vision_model(pixel_values=x).pooler_output), dim=1)

    def text_features(self, classes=None):
        ids, mask = (self.input_ids, self.attention_mask) if classes is None else \
            (self.input_ids[classes], self.attention_mask[classes])
        out = self.clip.text_model(input_ids=ids, attention_mask=mask)
        return F.normalize(self.clip.text_projection(out.pooler_output), dim=1)

    def logits_from_features(self, z, t):
        return self.scale * z @ t.T


class TaskLoRALinear(nn.Module):
    # Frozen projection W0 plus one LoRA (A_k, B_k) per task (Eq. 2): W0 h + A_k B_k h, without alpha/r scaling.
    # Only the LoRA of the active task is used; enabled = False gives the frozen CLIP projection.
    def __init__(self, base, r=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.r = r
        self.As = nn.ParameterList()
        self.Bs = nn.ParameterList()
        self.enabled = True
        self.active = None

    @property
    def A(self):
        return self.As[-1]

    @property
    def B(self):
        return self.Bs[-1]

    def add_task(self):
        for a in self.As:
            a.requires_grad_(False)                                # experts of earlier tasks are frozen
        w = self.base.weight
        self.As.append(nn.Parameter(torch.zeros(self.base.out_features, self.r, device=w.device, dtype=w.dtype)))
        # B_k: fixed random orthogonal matrix from the SVD of a Gaussian matrix (Eq. 6); only A_k is trained
        m = torch.randn(self.r, self.base.in_features, device=w.device, dtype=w.dtype)
        u, _, vh = torch.linalg.svd(m, full_matrices=False)
        self.Bs.append(nn.Parameter(u @ vh, requires_grad=False))
        self.active = len(self.As) - 1

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            out = out + (x @ self.Bs[self.active].T) @ self.As[self.active].T
        return out


class TaskDiffAttention(nn.Module):
    # Differential LoRA attention (Eq. 3): (softmax(Q1 K^T / sqrt(d_h)) - lambda_k softmax(Q2 K^T / sqrt(d_h))) V,
    # with LoRA on Q1, Q2 and V, a frozen key, and one lambda per layer and task (shared by the heads).
    def __init__(self, attn, r=8, causal=False):
        super().__init__()
        self.embed_dim = attn.q_proj.in_features
        self.num_heads = attn.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.causal = causal
        self.q1 = TaskLoRALinear(attn.q_proj, r)
        self.q2 = TaskLoRALinear(attn.q_proj, r)
        self.k = attn.k_proj.requires_grad_(False)
        self.v = TaskLoRALinear(attn.v_proj, r)
        self.out_proj = attn.out_proj.requires_grad_(False)
        self.lambdas = nn.ParameterList()
        self.active = None

    @property
    def raw_lambda(self):
        return self.lambdas[-1]

    @property
    def lam(self):
        return self.lambdas[self.active]

    def add_task(self):
        self.q1.add_task(); self.q2.add_task(); self.v.add_task()
        for l in self.lambdas:
            l.requires_grad_(False)
        self.lambdas.append(nn.Parameter(torch.tensor(0.0, device=self.q1.base.weight.device)))   # lambda_k = 0
        self.active = len(self.lambdas) - 1

    def set_task(self, task_id):
        self.active = self.q1.active = self.q2.active = self.v.active = task_id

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
            s = s.masked_fill(torch.ones(l, l, dtype=torch.bool, device=s.device).triu(1), float("-inf"))
        return torch.softmax(s.float(), dim=-1).to(q.dtype)

    def forward(self, hidden_states, attention_mask=None, causal_attention_mask=None, output_attentions=False, **kwargs):
        b, l, _ = hidden_states.shape
        q1, k = self._heads(self.q1(hidden_states)), self._heads(self.k(hidden_states))
        v = self._heads(self.v(hidden_states))
        masks = (attention_mask, causal_attention_mask)
        attn = self._attn_map(q1, k, masks)
        if self.q1.enabled:                                        # LoRA off: original CLIP attention
            attn = attn - self.lam * self._attn_map(self._heads(self.q2(hidden_states)), k, masks)
        out = (attn @ v).transpose(1, 2).reshape(b, l, self.embed_dim)
        return self.out_proj(out), (attn if output_attentions else None)


def build_model(classnames, prompt, r):
    model = CLIPAdapt(classnames, prompt)
    for enc, causal in ((model.clip.vision_model, False), (model.clip.text_model, True)):
        for layer in enc.encoder.layers:
            layer.self_attn = TaskDiffAttention(layer.self_attn, r, causal)
    return model.to(dev)


def _attns(model):
    return [m for m in model.modules() if isinstance(m, TaskDiffAttention)]


def _loras(model):
    return [m for m in model.modules() if isinstance(m, TaskLoRALinear)]


def add_task_all(model):
    for m in _attns(model):
        m.add_task()


def set_active_task(model, task_id):
    for m in _attns(model):
        m.set_task(task_id)


def set_lora_enabled(model, flag):
    for m in _loras(model):
        m.enabled = flag


def lora_parameters(model):                                        # trainable A of the newest expert
    return [m.A for m in _loras(model) if m.A.requires_grad]


def lambda_parameters(model):
    return [m.raw_lambda for m in _attns(model)]


@torch.no_grad()
def clamp_lambdas(model):                                          # lambda in [0, 1] after every update
    for m in _attns(model):
        m.raw_lambda.clamp_(0.0, 1.0)


def newest_lora_state(model):
    return {"A": [m.A.detach().cpu() for m in _loras(model)], "B": [m.B.detach().cpu() for m in _loras(model)],
            "lam": [m.raw_lambda.detach().cpu() for m in _attns(model)]}


@torch.no_grad()
def load_newest_lora(model, state):
    loras, attns = _loras(model), _attns(model)
    assert len(loras) == len(state["A"]) and len(attns) == len(state["lam"]), "Different architecture"
    for m, a, b in zip(loras, state["A"], state["B"]):
        m.A.copy_(a)
        m.B.copy_(b)
    for m, lam in zip(attns, state["lam"]):
        m.raw_lambda.copy_(lam)


@torch.no_grad()
def make_newest_plain(model):
    # Ablation --plain_lora: lambda = 0 and the Q2 LoRA frozen, i.e. LoRA on Q and V only.
    for m in _attns(model):
        m.raw_lambda.zero_()
        m.raw_lambda.requires_grad_(False)
        m.q2.A.requires_grad_(False)
