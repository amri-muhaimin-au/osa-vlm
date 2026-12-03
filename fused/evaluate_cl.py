# Fused variant of OSA-VLM: one fused LoRA for all tasks, no routing, test among all seen classes.
# Run:  python evaluate_cl.py --dataset Office31 --seed 0 --runs 1 --gor --out_dir experiments/run
import argparse, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataloader import dev
from vlm_model import CLIPAdapt
from lora import set_lora_enabled
from diff_lora import diff_lambda_values
from osa_lora import clamp_osa_lambdas
from osa_vlm_step import osa_vlm_step
from cl_data import DATASETS, DomainTasks, AdaptTaskSet, task_classes, prompt_template
from cl_source import source_phase
from fused_lora import (inject_fused_lora, mu_vector, start_task, commit_task, build_subspaces, random_bases,
                        trainable, fused_blocks)

MODEL_NAME = "osa_vlm"
CACHE_ROOT = Path(__file__).resolve().parent / "outputs" / "cl_fused"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True


@torch.no_grad()
def accuracy_parts(predict_logits, loader, seen, task_cls):


    seen_t, task_t = torch.tensor(seen, device=dev), torch.tensor(task_cls, device=dev)
    in_task = torch.zeros(int(seen_t.max()) + 1, dtype=torch.bool, device=dev)
    in_task[task_t] = True
    c_cil = c_in = n_other = total = 0
    for x, y in loader:
        logits = predict_logits(x.to(dev))
        pred = seen_t[logits[:, seen_t].argmax(1)]
        pred_in = task_t[logits[:, task_t].argmax(1)]
        y = y.to(dev)
        c_cil += (pred == y).sum().item(); c_in += (pred_in == y).sum().item()
        n_other += (~in_task[pred]).sum().item(); total += len(y)
    return c_cil / total, c_in / total, n_other / total


def model_predictor(model):

    model.eval()
    with torch.no_grad():
        t = model.text_features()
    return lambda x: model.logits_from_features(model.image_features(x), t)


def compute_forgetting(results):

    forgetting = [np.max(results[:, t]) - results[-1, t] for t in range(results.shape[0] - 1)]
    return (np.mean(forgetting) if forgetting else 0.0), forgetting


def save_results(out_dir, dataset_name, seed, accuracies, final_avg=None, forgetting=None, mode="task"):

    results_dir = Path(out_dir) / "results" / dataset_name
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / f"{MODEL_NAME}.txt", "a") as f:
        if mode == "task":
            f.write(f"Seed: {seed}, Accuracies: [{', '.join(f'{x:.4f}' for x in accuracies)}]\n")
        else:
            f.write(f"Final Average Accuracy: {final_avg * 100:.2f}%\n")
            f.write(f"Forgetting per task: {[float(x) for x in forgetting[1]]}\n")
            f.write(f"Average Forgetting: {forgetting[0]:.4f}\n")


@torch.no_grad()
def target_stats(tasks, idx, workers):

    total, total_sq, n = 0.0, 0.0, 0
    for x, _ in tasks.loader(idx, workers=workers):
        x = x.to(dev).double()
        total = total + x.sum(dim=(0, 2, 3))
        total_sq = total_sq + (x * x).sum(dim=(0, 2, 3))
        n += x.shape[0] * x.shape[2] * x.shape[3]
    mean = total / n
    var = (total_sq / n - mean * mean).clamp_min(0)
    return mean.float().view(1, 3, 1, 1), var.float().view(1, 3, 1, 1)


def adapt_task(model, tasks, idx, anchors, seen, args, prev_mus=()):


    params = trainable(model)
    mus = [p for p in params if any(p is b.mu for b in fused_blocks(model))]
    others = [p for p in params if not any(p is m for m in mus)]
    opt = torch.optim.AdamW([{"params": others, "lr": args.lr}, {"params": mus, "lr": args.lr_mu}],
                            weight_decay=args.weight_decay)
    hp = dict(temperature=args.temperature, lam_mmd=args.lam_mmd, lam_zs=args.lam_zs, lam_nv=args.lam_nv,
              lam_orth=args.lam_orth, prev_mus=list(prev_mus), delta=args.delta, rho=args.rho)
    loader = DataLoader(AdaptTaskSet(tasks, idx), batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, drop_last=True)
    seen_t = torch.tensor(seen, device=dev)
    mu, var = target_stats(tasks, idx, args.workers)
    Z_a = torch.nn.functional.normalize(anchors["z"].to(dev), dim=1)
    for ep in range(1, args.epochs + 1):
        model.train()
        sums, n = {}, 0
        for b, x in enumerate(loader):
            if args.smoke and b >= 3:
                break
            x = x.to(dev)
            with torch.no_grad():
                j = (model.image_features(x) @ Z_a.T).argmax(1).cpu()
            vals = osa_vlm_step(model, x, anchors["x"][j].to(dev), anchors["s"][j].to(dev), opt, mu, var,
                                seen_t, hp, gor=args.gor, osam=not args.no_osam)
            clamp_osa_lambdas(model)
            for k, v in vals.items():
                sums[k] = sums.get(k, 0.0) + v * len(x)
            n += len(x)
        if ep == args.epochs or ep == 1 or ep % 5 == 0:
            means = " | ".join(f"{k if k == 'gor_kept' else 'loss_' + k} {v / n:.4f}" for k, v in sums.items())
            u = mu_vector(model).detach()
            log(f"  adapt epoch {ep}/{args.epochs} | {means} | mu mean {u.mean():.4f} min {u.min():.4f} "
                f"max {u.max():.4f} | lambda_mean {float(np.mean(diff_lambda_values(model))):.4f}")


def build_model(names, prompt, r):
    model = CLIPAdapt(names, prompt)
    inject_fused_lora(model.clip.vision_model, r, causal=False)
    inject_fused_lora(model.clip.text_model, r, causal=True)
    return model.to(dev)


def run_pair(args, seed, s, t):
    seed_everything(seed)
    log(f"===== seed {seed} | {s} → {t} =====")

    src, tgt = DomainTasks(args.dataset, s, args.data_root), DomainTasks(args.dataset, t, args.data_root)
    assert src.classes == tgt.classes, "Class order differs between domains"
    TASK_CLASSES = task_classes(args.dataset)
    n_tasks = len(TASK_CLASSES) if args.max_tasks is None else min(args.max_tasks, len(TASK_CLASSES))

    ce_tag = "" if args.source_ce == "seen" else f"_ce{args.source_ce}"
    cache = (Path(args.cache_root).expanduser() / args.dataset / s / f"seed{seed}"
             / f"fused{ce_tag}_r{args.r}_ep{args.source_epochs}_lr{args.source_lr}_ipc{args.ipc}_it{args.recover_iters}")
    for i in range(n_tasks):
        print(f"[Task {i}] Source train samples: {len(src.train_idx[i])}, Target train samples: {len(tgt.train_idx[i])}, "
              f"Target test samples: {len(tgt.test_idx[i])}")

    teacher = build_model(src.names, prompt_template(args.dataset, s), args.r)
    model = build_model(src.names, prompt_template(args.dataset, t), args.r)
    results, results_zs = np.zeros((n_tasks, n_tasks)), np.zeros((n_tasks, n_tasks))
    results_within, results_other = np.zeros((n_tasks, n_tasks)), np.zeros((n_tasks, n_tasks))
    results_src = np.zeros((n_tasks, n_tasks))
    test_loaders = [tgt.loader(tgt.test_idx[j], workers=args.workers) for j in range(n_tasks)]
    src_test_loaders = [src.loader(src.test_idx[j], workers=args.workers) for j in range(n_tasks)]
    mus, ranks, seen = [], [], []
    prev_mus = []

    for i in range(n_tasks):
        log(f"--- seed {seed} | {s} → {t} | Training on Task {i} ---")
        classes = TASK_CLASSES[i]
        seen = seen + classes
        seen_t = torch.tensor(seen, device=dev)


        seed_everything(seed + 1000 * (i + 1))
        bases = random_bases(teacher, 1000 * seed + i)
        A = source_phase(teacher, src, i, classes, seen, bases, cache / f"task{i}.pt", args)
        predict_src = model_predictor(teacher)
        for j in range(i + 1):
            results_src[i, j] = accuracy_parts(predict_src, src_test_loaders[j], seen, TASK_CLASSES[j])[0]
        commit_task(teacher)
        print(f"[{s}] Source accuracy after task {i} (fused source model, no task ID): "
              f"{' '.join(f'{results_src[i, j] * 100:.2f}' for j in range(i + 1))}", flush=True)
        seed_everything(seed + 2000 * (i + 1))


        loss_cls = classes if args.loss_classes == "task" else seen
        loss_cls_t = torch.tensor(loss_cls, device=dev)


        lo = A["lora"]
        if args.gor and i > 0:
            k, r = build_subspaces(model, tgt, tgt.train_idx[i], loss_cls_t, lo["B"], args.gor_eps, args.workers)
            ranks.append(k)
            log(f"  GOR subspace M_k: mean p {k:.2f} of rank {r}")


        start_task(model, lo["B"], A=(None if args.slot_init == "zero" else lo["A"]), lam=lo["lam"], learn_mu=True,
                   mu_init=args.mu_init)
        n_params = sum(p.numel() for p in trainable(model))
        log(f"  trainable params {n_params:,} | target images {len(tgt.train_idx[i])} | seen classes {len(seen)} | "
            f"loss classes {len(loss_cls)}")
        adapt_task(model, tgt, tgt.train_idx[i], A, loss_cls, args, prev_mus)


        model.eval()
        with torch.no_grad():
            x_probe = next(iter(test_loaders[i]))[0][:8].to(dev)
            before = model.logits_from_features(model.image_features(x_probe), model.text_features(seen_t))
            mus.append(mu_vector(model).detach().cpu().tolist())
            prev_mus.append(mu_vector(model).detach().clone())
            commit_task(model)
            after = model.logits_from_features(model.image_features(x_probe), model.text_features(seen_t))
        log(f"  fused task {i} | max change of the logits {(before - after).abs().max().item():.2e}")


        set_lora_enabled(model, False)
        predict_zs = model_predictor(model)
        for j in range(i + 1):
            results_zs[i, j] = accuracy_parts(predict_zs, test_loaders[j], seen, TASK_CLASSES[j])[0]
        set_lora_enabled(model, True)
        predict = model_predictor(model)
        for j in range(i + 1):
            results[i, j], results_within[i, j], results_other[i, j] = accuracy_parts(
                predict, test_loaders[j], seen, TASK_CLASSES[j])
            print(f"[{s} → {t}] Target Accuracy on Task {j} (fused model, no task ID): {results[i, j] * 100:.2f}% "
                  f"(zero-shot {results_zs[i, j] * 100:.2f}%) | within-task {results_within[i, j] * 100:.2f}% | "
                  f"predicted as another task {results_other[i, j] * 100:.2f}%", flush=True)
        save_results(args.out_dir, args.dataset, seed, results[i, :], mode="task")

    print("\nFinal Target Accuracy Matrix:\n", results)
    final_tgt, final_zs = np.mean(results[-1, :]), np.mean(results_zs[-1, :])
    print(f"\nFinal Average Target Accuracy: {final_tgt * 100:.2f}%")
    print(f"Final Average Zero-Shot Accuracy: {final_zs * 100:.2f}%")
    forget_tgt, forget_tgt_t = compute_forgetting(results)
    forget_zs, _ = compute_forgetting(results_zs)
    print(f"\nTarget Forgetting per task: {forget_tgt_t}")
    print(f"Average Target Forgetting: {forget_tgt:.4f}")
    print(f"Average Zero-Shot Forgetting: {forget_zs:.4f}", flush=True)
    save_results(args.out_dir, args.dataset, seed, [], final_avg=final_tgt, forgetting=(forget_tgt, forget_tgt_t),
                 mode="final")

    out = Path(args.out_dir) / "results" / args.dataset / "json"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"seed{seed}_{s}_to_{t}.json", "w") as f:
        json.dump({"seed": seed, "source": s, "target": t, "args": vars(args), "final_acc": final_tgt,
                   "final_acc_zero_shot": final_zs, "forgetting": forget_tgt, "forgetting_zero_shot": forget_zs,
                   "results": results.tolist(), "results_zero_shot": results_zs.tolist(),
                   "results_within": results_within.tolist(), "results_other": results_other.tolist(),
                   "results_source": results_src.tolist(), "final_acc_source": float(np.mean(results_src[-1, :])),
                   "mu": mus, "gor_mean_p": ranks, "lambda_mean_end": float(np.mean(diff_lambda_values(model)))}, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="Office31", choices=list(DATASETS))
    p.add_argument("--data_root", default="~/datasets", help="folder with office31, officehome, visda, domainnet")
    p.add_argument("--out_dir", default="experiments/manual")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=int, default=1, help="how many seeds: seed, seed + 1, ... (the cache must exist)")
    p.add_argument("--pairs", default="all", help="'all' or a list like Art-Clipart,Real_World-Art")
    p.add_argument("--max_tasks", type=int, default=None, help="default: all tasks of the dataset")
    p.add_argument("--workers", type=int, default=4)

    p.add_argument("--cache_root", default=str(CACHE_ROOT), help="cache of the fused source (default: outputs/cl_fused here)")
    p.add_argument("--ipc", type=int, default=10, help="anchors per class")
    p.add_argument("--recover_iters", type=int, default=2000)
    p.add_argument("--source_epochs", type=int, default=50)
    p.add_argument("--source_lr", type=float, default=5e-4)
    p.add_argument("--source_ce", default="task", choices=["task", "seen"],
                   help="source cross-entropy over the classes of task k (default) or over all seen classes")

    p.add_argument("--epochs", type=int, default=30, help="adaptation epochs per task")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--r", type=int, default=8, help="LoRA rank")
    p.add_argument("--lr", type=float, default=0.0005, help="learning rate of AdamW for A and λ")
    p.add_argument("--lr_mu", type=float, default=0.01, help="learning rate of μ")
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--rho", type=float, default=0.01, help="SAM radius ρ")
    p.add_argument("--temperature", type=float, default=2.0, help="temperature τ of L_task")
    p.add_argument("--lam_mmd", type=float, default=0.0, help="weight of an MMD loss, 0: not computed")
    p.add_argument("--lam_zs", type=float, default=0.5, help="weight β of L_ZS")
    p.add_argument("--lam_nv", type=float, default=0.0, help="weight of a visual noise loss, 0: not computed")
    p.add_argument("--lam_orth", type=float, default=1e-4,
                   help="weight of L_orth (mean |cos| between μ of the new task and of earlier tasks), 0: not computed")
    p.add_argument("--mu_init", default="uniform", choices=["uniform", "one"],
                   help="μ of a new target task: U[0.5, 1.5] (default) or 1")
    p.add_argument("--delta", type=float, default=0.1, help="noise ratio of the visual noise loss")
    p.add_argument("--gor", action="store_true", help="gradient orthogonal refreshing (projected gradients)")
    p.add_argument("--gor_eps", type=float, default=0.95, help="energy threshold of the GOR subspace")
    p.add_argument("--no_osam", action="store_true", help="no SAM: one plain gradient step")
    p.add_argument("--loss_classes", default="task", choices=["task", "seen"],
                   help="classes of L_task and L_ZS: task k only (default) or all seen classes")
    p.add_argument("--slot_init", default="source", choices=["source", "zero"],
                   help="start A of the target slot from the source A_k (default) or from 0")
    p.add_argument("--smoke", action="store_true", help="very short run: 1 pair, 2 tasks, 1 epoch, 3 batches")
    args = p.parse_args()
    if args.smoke:
        args.runs, args.max_tasks, args.pairs = 1, 2, "-".join(DATASETS[args.dataset]["pairs"][0])
        args.epochs, args.out_dir = 1, "experiments/smoke"
    assert dev == "cuda", "No GPU is visible. Check CUDA_VISIBLE_DEVICES: this run would be very slow on the CPU"

    pairs = DATASETS[args.dataset]["pairs"]
    if args.pairs != "all":
        chosen = [tuple(x.split("-")) for x in args.pairs.split(",")]
        pairs = [x for x in pairs if x in chosen]
        assert len(pairs) == len(chosen), f"Unknown pair in {args.pairs}"
    log(f"Device: {dev} | {vars(args)}")
    for run_idx in range(args.runs):
        seed = args.seed + run_idx
        log(f"========== Run {run_idx + 1}/{args.runs} (seed={seed}) ==========")
        for s, t in pairs:
            run_pair(args, seed, s, t)
    log("All runs done.")
