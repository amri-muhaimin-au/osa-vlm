# Source side of task k (Sections 4.2-4.3 of the paper): source LoRA, dataset distillation and anchors.
# The result is cached per (dataset, source domain, seed, task) and reused by every pair with the same source.
import random
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from sklearn.cluster import KMeans

from data import source_tf
from model import dev, add_task_all, lora_parameters, lambda_parameters, clamp_lambdas, newest_lora_state, \
    load_newest_lora

MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def train_source_task(teacher, tasks, task_id, classes, epochs, lr, workers=4):
    # Eq. 7: cross-entropy over the classes of task k; A_k and lambda_k of both encoders are trained (no SAM)
    opt = torch.optim.AdamW(lora_parameters(teacher) + lambda_parameters(teacher), lr=lr, weight_decay=1e-4)
    loader = tasks.loader(tasks.train_idx[task_id], tf=source_tf, shuffle=True, workers=workers)
    idx = torch.tensor(classes, device=dev)
    teacher.train()
    for ep in range(1, epochs + 1):
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            logits = teacher.logits_from_features(teacher.image_features(x), teacher.text_features(idx))
            loss = F.cross_entropy(logits, y - classes[0])
            opt.zero_grad(); loss.backward(); opt.step()
            clamp_lambdas(teacher)
            total += loss.item() * len(x); n += len(x)
        if ep == 1 or ep == epochs:
            print(f"[Source] task {task_id}: epoch {ep}/{epochs} | CE {total / n:.4f}", flush=True)


def recover_class(teacher, c, b, seen, iters=2000, lr=0.25):
    # WMDD: synthetic images start from noise; their features are pulled to the K-means barycenters b of class c,
    # plus a cross-entropy term over the classes seen so far, under random crops, flips and shifts.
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
        loss = torch.norm(f - b, 2) + F.cross_entropy(teacher.logits_from_features(f, text), y)
        loss.backward()
        opt.step(); sched.step()
        with torch.no_grad():                                      # keep pixels in the valid image range
            syn.clamp_(min=-MEAN / STD, max=(1 - MEAN) / STD)
    return syn.detach()


@torch.no_grad()
def task_features(teacher, tasks, idx):
    F_all, Y_all = [], []
    for x, y in tasks.loader(idx, workers=0):
        F_all.append(teacher.image_features(x.to(dev))); Y_all.append(y.to(dev))
    return torch.cat(F_all), torch.cat(Y_all)


def distill_task(teacher, tasks, task_id, classes, seen, ipc=10, iters=2000):
    X, Y = [], []
    feats_all, y_all = task_features(teacher, tasks, tasks.train_idx[task_id])
    for c in classes:
        feats = feats_all[y_all == c]
        km = KMeans(min(ipc, len(feats)), n_init=10).fit(feats.cpu().numpy())
        b = torch.tensor(km.cluster_centers_, device=dev, dtype=torch.float)
        X.append(recover_class(teacher, c, b, seen, iters=iters).cpu())
        Y.append(torch.full((len(b),), c))
        print(f"[Source] task {task_id}: class {c} distilled ({len(b)} images)", flush=True)
    return torch.cat(X), torch.cat(Y)


@torch.no_grad()
def build_anchors(teacher, X, bs=64):
    # Eq. 8: anchor features z~ = g(x~) and source logits s~ over all classes (losses use only the task classes)
    text = teacher.text_features()
    Z = torch.cat([teacher.image_features(xb.to(dev)).cpu() for xb in X.split(bs)])
    S = teacher.logits_from_features(Z.to(dev), text).cpu()
    return Z, S


def source_phase(teacher, tasks, task_id, classes, seen, cache_path, args):
    # Only the anchors and the source LoRA (A_k, lambda_k, B_k) are returned; the source images are not used later.
    add_task_all(teacher)                                          # new source LoRA: A_k = 0, lambda_k = 0, new B_k
    if cache_path.exists():
        A = torch.load(cache_path, map_location="cpu")
        load_newest_lora(teacher, A["lora"])
        teacher.eval().requires_grad_(False)
        print(f"[Source] task {task_id}: loaded anchors and source LoRA from {cache_path}", flush=True)
    else:
        train_source_task(teacher, tasks, task_id, classes, args.source_epochs, args.source_lr, args.workers)
        teacher.eval().requires_grad_(False)
        X, Y = distill_task(teacher, tasks, task_id, classes, seen, ipc=args.ipc, iters=args.recover_iters)
        Z, S = build_anchors(teacher, X)
        A = {"x": X, "s": S, "z": Z, "y": Y, "classes": classes, "lora": newest_lora_state(teacher)}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**A, "x": X.half()}, cache_path)
        print(f"[Source] task {task_id}: saved anchors and source LoRA to {cache_path}", flush=True)
    return A
