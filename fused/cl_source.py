# Fused source: one slot per task trained with cross-entropy, then the anchors of the task.
import random
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from sklearn.cluster import KMeans

from cl_data import head_tf
from dataloader import dev
from diff_lora import diff_lambda_values
from fused_lora import start_task, commit_task, lora_state, trainable
from osa_lora import clamp_osa_lambdas

MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def train_source_task(teacher, tasks, task_id, classes, seen, epochs, lr, workers=4, ce_classes="task"):


    params = trainable(teacher)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    loader = tasks.loader(tasks.train_idx[task_id], tf=head_tf, shuffle=True, workers=workers)
    assert seen == list(range(len(seen))), "The classes must be numbered 0, 1, ... in task order"
    cols = classes if ce_classes == "task" else seen
    cols_t = torch.tensor(cols, device=dev)
    teacher.train()
    for ep in range(1, epochs + 1):
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            logits = teacher.logits_from_features(teacher.image_features(x), teacher.text_features(cols_t))
            loss = F.cross_entropy(logits, y - cols[0])
            opt.zero_grad(); loss.backward(); opt.step()
            clamp_osa_lambdas(teacher)
            total += loss.item() * len(x); n += len(x)
        if ep == 1 or ep == epochs:
            print(f"[Source] task {task_id}: epoch {ep}/{epochs} | CE {total / n:.4f} | "
                  f"lambda_mean {np.mean(diff_lambda_values(teacher)):.4f}", flush=True)
    for p in params:
        p.requires_grad_(False)
    teacher.eval()


def recover_class(teacher, c, b, seen, iters=2000, lr=0.25):


    syn = torch.randn(len(b), 3, 224, 224, device=dev).requires_grad_(True)
    opt = torch.optim.Adam([syn], lr=lr, betas=(0.5, 0.9))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)
    aug = T.Compose([T.RandomResizedCrop(224, scale=(0.08, 1.0)), T.RandomHorizontalFlip()])
    with torch.no_grad():
        text = teacher.text_features(torch.tensor(seen, device=dev))
    y = torch.full((len(b),), seen.index(c), device=dev)
    for it in range(iters):
        opt.zero_grad()
        x = torch.roll(aug(syn), shifts=(random.randint(0, 32), random.randint(0, 32)), dims=(2, 3))
        f = teacher.image_features(x)
        l_w, l_ce = torch.norm(f - b, 2), F.cross_entropy(teacher.logits_from_features(f, text), y)
        (l_w + l_ce).backward()
        opt.step(); sched.step()
        with torch.no_grad():
            syn.clamp_(min=-MEAN / STD, max=(1 - MEAN) / STD)
        if (it + 1) % 500 == 0:
            print(f"  class {c} iter {it + 1}/{iters}: l_w {l_w.item():.4f} | l_ce {l_ce.item():.4f}", flush=True)
    return syn.detach()


@torch.no_grad()
def task_features(teacher, tasks, idx, workers=0):

    F_all, Y_all = [], []
    for x, y in tasks.loader(idx, workers=workers):
        F_all.append(teacher.image_features(x.to(dev))); Y_all.append(y.to(dev))
    return torch.cat(F_all), torch.cat(Y_all)


def distill_task(teacher, tasks, task_id, classes, seen, ipc=10, iters=2000):
    X, Y = [], []
    all_feats, all_y = task_features(teacher, tasks, tasks.train_idx[task_id])
    for c in classes:
        feats = all_feats[all_y == c]

        km = KMeans(min(ipc, len(feats)), n_init=10).fit(feats.cpu().numpy())
        b = torch.tensor(km.cluster_centers_, device=dev, dtype=torch.float)
        X.append(recover_class(teacher, c, b, seen, iters=iters).cpu())
        Y.append(torch.full((len(b),), c))
        print(f"[Source] task {task_id}: class {c} distilled ({len(b)} images)", flush=True)
    return torch.cat(X), torch.cat(Y)


@torch.no_grad()
def build_anchors(teacher, X, bs=64):

    text = teacher.text_features()
    Z = torch.cat([teacher.image_features(xb.to(dev)).cpu() for xb in X.split(bs)])
    S = teacher.logits_from_features(Z.to(dev), text).cpu()
    return Z, S


def anchor_report(A, seen, temperature, task_id):


    s, y = A["s"][:, seen], A["y"]
    top2 = s.topk(2, dim=1).values
    agree = (s.argmax(1) == y).float().mean().item()
    conf = F.softmax(s / temperature, dim=1).max(1).values.mean().item()
    print(f"[Source] task {task_id}: {len(y)} anchors | source model agrees with the class {agree:.3f} | "
          f"mean_conf at τ={temperature} {conf:.3f} (uniform {1 / len(seen):.3f}) | "
          f"mean top1-top2 logit {(top2[:, 0] - top2[:, 1]).mean().item():.3f}", flush=True)


def source_phase(teacher, tasks, task_id, classes, seen, bases, cache_path, args):


    if cache_path.exists():
        A = torch.load(cache_path, map_location="cpu")
        lo = A["lora"]
        start_task(teacher, lo["B"], A=lo["A"], lam=lo["lam"], learn_mu=False)
        A["x"] = A["x"].float()
        print(f"[Source] task {task_id}: loaded anchors and fused Diff-LoRA slot from {cache_path}", flush=True)
    else:
        start_task(teacher, bases, A=None, lam=None, learn_mu=False)
        train_source_task(teacher, tasks, task_id, classes, seen, args.source_epochs, args.source_lr, args.workers,
                          ce_classes=args.source_ce)
        X, Y = distill_task(teacher, tasks, task_id, classes, seen, ipc=args.ipc, iters=args.recover_iters)
        Z, S = build_anchors(teacher, X)
        A = {"x": X, "s": S, "z": Z, "y": Y, "classes": classes, "lora": lora_state(teacher)}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**A, "x": X.half()}, cache_path)
        print(f"[Source] task {task_id}: saved anchors and fused Diff-LoRA slot to {cache_path}", flush=True)
    teacher.eval()
    anchor_report(A, seen, args.temperature, task_id)
    return A
