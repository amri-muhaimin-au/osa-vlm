# Expert routing without task identifier (Section 4.6 of the paper).
import numpy as np
import torch
from sklearn.covariance import LedoitWolf

from model import dev, set_active_task, set_lora_enabled


@torch.no_grad()
def task_statistics(model, loader):
    # Eqs. 17-18: mean and Ledoit-Wolf covariance of the frozen CLIP features (LoRA off) of the target training
    # images of one task. The labels of the loader are not used.
    model.eval()
    Z = []
    for x, _ in loader:
        set_lora_enabled(model, False)
        Z.append(model.image_features(x.to(dev)).float().cpu())
        set_lora_enabled(model, True)
    Z = torch.cat(Z).numpy().astype(np.float64)
    lw = LedoitWolf().fit(Z)
    return {"mu": lw.location_, "cov": lw.covariance_, "n": len(Z), "shrinkage": float(lw.shrinkage_)}


def task_bank(stats):
    # Eq. 19: shared covariance = sum_k N_k Sigma_k / sum_k N_k
    n = np.array([s["n"] for s in stats], dtype=np.float64)
    shared = sum(w * s["cov"] for w, s in zip(n, stats)) / n.sum()
    return {"mu": torch.tensor(np.stack([s["mu"] for s in stats]), dtype=torch.float32, device=dev),
            "prec": torch.tensor(np.linalg.inv(shared), dtype=torch.float32, device=dev)}


def route(z, bank):
    # Eq. 20: task with the smallest Mahalanobis distance
    d = z[:, None, :] - bank["mu"][None]
    return torch.einsum("btd,de,bte->bt", d, bank["prec"], d).argmin(1)


@torch.no_grad()
def evaluate(model, loader, true_task, task_classes, seen, bank):
    # Test images of one task: accuracy (Eq. 21), share of images routed to the expert of their own task, and the
    # oracle accuracy (analysis only, Section "Expert Routing Policy"): the expert of the true task, given by the task
    # identifier, predicts among all classes seen so far. The routed prediction does not depend on the oracle.
    model.eval()
    n_exp = bank["mu"].shape[0]
    seen_t = torch.tensor(seen, device=dev)
    texts = []
    for e in range(n_exp):                                         # the text LoRA belongs to the expert too
        set_active_task(model, e)
        texts.append(model.text_features(seen_t))
    correct = routed = correct_oracle = total = 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        set_lora_enabled(model, False)
        k_hat = route(model.image_features(x).float(), bank)
        set_lora_enabled(model, True)
        pred = torch.empty_like(y)
        oracle_logits = None
        for e in k_hat.unique().tolist():                          # each routed expert predicts within its task
            set_active_task(model, e)
            logits = model.logits_from_features(model.image_features(x), texts[e])
            cls = torch.tensor(task_classes[e], device=dev)
            pick = k_hat == e
            pred[pick] = cls[logits[pick][:, cls].argmax(1)]
            if e == true_task:
                oracle_logits = logits
        if oracle_logits is None:                                  # true expert not routed in this batch
            set_active_task(model, true_task)
            oracle_logits = model.logits_from_features(model.image_features(x), texts[true_task])
        correct += (pred == y).sum().item()
        routed += (k_hat == true_task).sum().item()
        correct_oracle += (seen_t[oracle_logits.argmax(1)] == y).sum().item()
        total += len(y)
    return correct / total, routed / total, correct_oracle / total
