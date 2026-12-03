# One adaptation step: L_task + beta L_ZS (+ L_orth on mu), SAM, optional GOR projection.
import torch
import torch.nn.functional as F

from lora import set_lora_enabled
from doall_loss import image_features_with_layers, mmd_rbf, parse_layers
from fused_lora import fused_projections, mu_vector


def orthogonality_loss(prev_mus, current, eps=1e-8):


    if not prev_mus:
        return current.new_zeros(())
    cur = current.flatten() / (current.norm() + eps)
    total = sum(torch.abs(torch.sum((p.flatten() / (p.norm() + eps)) * cur)) for p in prev_mus)
    return total / len(prev_mus)


def add_visual_noise(x, mu, var, delta=0.1):


    noise = mu + var.sqrt() * torch.randn_like(x)
    return delta * noise + (1 - delta) * x


def task_loss(logits, s_a, temperature):

    log_p = F.log_softmax(logits / temperature, dim=1)
    log_q = F.log_softmax(s_a / temperature, dim=1)
    return (log_p.exp() * (log_p - log_q)).sum(1).mean()


def osa_vlm_losses(model, x, x_a, s_a, frozen_logits, noisy, classes, hp):


    t = model.text_features(classes)
    s = s_a[:, classes]
    if hp["lam_mmd"] > 0:
        layers = parse_layers("all", model)
        f_t, hs_t = image_features_with_layers(model, x, layers)
        _, hs_a = image_features_with_layers(model, x_a, layers)
        logits_t = model.logits_from_features(F.normalize(f_t, dim=1), t)
    else:
        logits_t = model.logits_from_features(model.image_features(x), t)

    l_task = task_loss(logits_t, s, hp["temperature"])
    l_zs = task_loss(logits_t, frozen_logits, 1.0)
    total = l_task + hp["lam_zs"] * l_zs
    losses = {"task": l_task, "zs": l_zs}
    if hp["lam_mmd"] > 0:
        losses["mmd"] = sum(mmd_rbf(h_t, h_a) for h_t, h_a in zip(hs_t, hs_a))
        total = total + hp["lam_mmd"] * losses["mmd"]
    if hp["lam_nv"] > 0:
        logits_n = model.logits_from_features(model.image_features(noisy), t)
        losses["nv"] = task_loss(logits_n, s, hp["temperature"])
        total = total + hp["lam_nv"] * losses["nv"]
    if hp["lam_orth"] > 0 and hp["prev_mus"]:
        losses["orth"] = orthogonality_loss(hp["prev_mus"], mu_vector(model))
        total = total + hp["lam_orth"] * losses["orth"]
    return total, losses


def _project(g, M):

    return g if M is None else g - (g @ M) @ M.T


def osa_vlm_step(model, x, x_a, s_a, optimizer, mu, var, classes, hp, gor=False, osam=True):
    projs = fused_projections(model)
    A = [p.A for p in projs]

    with torch.no_grad():
        set_lora_enabled(model, False)
        frozen_logits = model.logits_from_features(model.image_features(x), model.text_features(classes))
        set_lora_enabled(model, True)
        noisy = add_visual_noise(x, mu, var, hp["delta"])

    if not osam:


        optimizer.zero_grad(set_to_none=True)
        loss, losses = osa_vlm_losses(model, x, x_a, s_a, frozen_logits, noisy, classes, hp)
        loss.backward()
        if gor:
            with torch.no_grad():
                before = torch.sqrt(sum(p.A.grad.pow(2).sum() for p in projs if p.A.grad is not None))
                for p in projs:
                    if p.A.grad is not None:
                        p.A.grad = _project(p.A.grad, p.M)
                after = torch.sqrt(sum(p.A.grad.pow(2).sum() for p in projs if p.A.grad is not None))
        optimizer.step()
        out = {k: v.item() for k, v in losses.items()}
        out["probe"] = out["outer"] = loss.item()
        if gor:
            out["gor_kept"] = (after / before.clamp_min(1e-12)).item()
        return out


    optimizer.zero_grad(set_to_none=True)
    probe, _ = osa_vlm_losses(model, x, x_a, s_a, frozen_logits, noisy, classes, hp)
    grads = torch.autograd.grad(probe, A, allow_unused=True)
    grads = [torch.zeros_like(a) if g is None else g for a, g in zip(A, grads)]


    before = torch.sqrt(sum(g.pow(2).sum() for g in grads))
    if gor:
        grads = [_project(g, p.M) for g, p in zip(grads, projs)]
    norm = torch.sqrt(sum(g.pow(2).sum() for g in grads))
    kept = (norm / before.clamp_min(1e-12)).item()
    originals = [a.detach().clone() for a in A]
    with torch.no_grad():
        if norm > 1e-12:
            for a, g in zip(A, grads):
                a.add_(hp["rho"] * g / norm)

    try:

        optimizer.zero_grad(set_to_none=True)
        outer, losses = osa_vlm_losses(model, x, x_a, s_a, frozen_logits, noisy, classes, hp)
        outer.backward()
    finally:
        with torch.no_grad():
            for a, o in zip(A, originals):
                a.copy_(o)

    if gor:
        with torch.no_grad():
            for p in projs:
                if p.A.grad is not None:
                    p.A.grad = _project(p.A.grad, p.M)
    optimizer.step()

    out = {k: v.item() for k, v in losses.items()}
    out["probe"], out["outer"] = probe.item(), outer.item()
    if gor:
        out["gor_kept"] = kept
    return out
