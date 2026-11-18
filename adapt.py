# Target adaptation of expert k (Sections 4.3-4.5 of the paper): anchor pairing, L_task + beta L_ZS, SAM update.
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import AdaptTaskSet
from model import dev, lora_parameters, lambda_parameters, clamp_lambdas, set_lora_enabled


def kl(logits, ref_logits, temperature):                           # KL(softmax(logits/T) || softmax(ref/T))
    log_p = F.log_softmax(logits / temperature, dim=1)
    log_q = F.log_softmax(ref_logits / temperature, dim=1)
    return (log_p.exp() * (log_p - log_q)).sum(1).mean()


def losses(model, x, s_a, frozen_logits, classes, hp):
    t = model.text_features(classes)
    logits = model.logits_from_features(model.image_features(x), t)
    l_task = kl(logits, s_a[:, classes], hp["temperature"])        # Eq. 15, soft label of the paired anchor
    l_zs = kl(logits, frozen_logits, 1.0)                          # Eq. 16
    return l_task + hp["lam_zs"] * l_zs, l_task, l_zs              # Eq. 14


def sam_step(model, x, s_a, optimizer, classes, hp, sam=True):
    with torch.no_grad():                                          # frozen CLIP = same network with all LoRA off
        set_lora_enabled(model, False)
        frozen_logits = model.logits_from_features(model.image_features(x), model.text_features(classes))
        set_lora_enabled(model, True)

    if not sam:                                                    # ablation --no_osam: one plain AdamW step
        optimizer.zero_grad(set_to_none=True)
        loss, l_task, l_zs = losses(model, x, s_a, frozen_logits, classes, hp)
        loss.backward()
        optimizer.step()
        return loss.item(), l_task.item(), l_zs.item()

    # SAM (Eqs. 12-13): perturb A only (not lambda), take the gradient of A and lambda at A + eps,
    # restore A, then update with AdamW.
    A = lora_parameters(model)
    optimizer.zero_grad(set_to_none=True)
    probe, _, _ = losses(model, x, s_a, frozen_logits, classes, hp)
    grads = torch.autograd.grad(probe, A, allow_unused=True)
    grads = [torch.zeros_like(p) if g is None else g for p, g in zip(A, grads)]
    norm = torch.sqrt(sum(g.pow(2).sum() for g in grads))
    originals = [p.detach().clone() for p in A]
    with torch.no_grad():
        if norm > 1e-12:
            for p, g in zip(A, grads):
                p.add_(hp["rho"] * g / norm)
    try:
        optimizer.zero_grad(set_to_none=True)
        loss, l_task, l_zs = losses(model, x, s_a, frozen_logits, classes, hp)
        loss.backward()
    finally:
        with torch.no_grad():
            for p, o in zip(A, originals):
                p.copy_(o)
    optimizer.step()
    return loss.item(), l_task.item(), l_zs.item()


@torch.no_grad()
def pair_anchors(teacher, x, Z_a):
    # Eqs. 9-10: nearest anchor of task k by cosine similarity, in the feature space of the source model
    return (teacher.image_features(x) @ Z_a.T).argmax(1).cpu()


def adapt_task(model, teacher, tasks, idx, anchors, classes, args, log):
    opt = torch.optim.AdamW(lora_parameters(model) + lambda_parameters(model), lr=args.lr, weight_decay=0.0)
    loader = DataLoader(AdaptTaskSet(tasks, idx), batch_size=min(args.batch, len(idx)), shuffle=True,
                        num_workers=args.workers, drop_last=True)
    classes_t = torch.tensor(classes, device=dev)
    Z_a = F.normalize(anchors["z"].to(dev), dim=1)
    hp = {"temperature": args.temperature, "lam_zs": args.lam_zs, "rho": args.rho}
    for ep in range(1, args.epochs + 1):
        model.train()
        sums, n = np.zeros(3), 0
        for x in loader:
            x = x.to(dev)
            j = pair_anchors(teacher, x, Z_a)
            vals = sam_step(model, x, anchors["s"][j].to(dev), opt, classes_t, hp, sam=not args.no_osam)
            clamp_lambdas(model)                                   # lambda in [0, 1]
            sums += np.array(vals) * len(x); n += len(x)
        if ep == 1 or ep == args.epochs or ep % 10 == 0:
            log(f"  adapt epoch {ep}/{args.epochs} | loss {sums[0] / n:.4f} | L_task {sums[1] / n:.4f} | "
                f"L_zs {sums[2] / n:.4f}")
