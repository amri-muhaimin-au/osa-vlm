# OSA-VLM: source-free cross-domain continual learning, class-incremental, no task identifier at test time.
# Whole procedure of Algorithm 1 for every (seed, domain pair); one json result per (seed, pair).
import argparse, json, os, random, time
from pathlib import Path
import numpy as np
import torch

from data import DATASETS, DomainTasks, task_classes, prompt_template
from model import dev, build_model, add_task_all, set_active_task, load_newest_lora, make_newest_plain, \
    lora_parameters, lambda_parameters
from source import source_phase
from adapt import adapt_task
from routing import task_statistics, task_bank, evaluate


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True


def forgetting(results):
    # results[i, j] = accuracy on task j after task i; mean over tasks 1..n-1 of (best accuracy - final accuracy)
    f = [np.max(results[:, t]) - results[-1, t] for t in range(results.shape[0] - 1)]
    return (float(np.mean(f)) if f else 0.0), f


def run_pair(args, seed, s, t):
    seed_everything(seed)
    log(f"===== seed {seed} | {s} → {t} =====")
    src, tgt = DomainTasks(args.dataset, s, args.data_root), DomainTasks(args.dataset, t, args.data_root)
    assert src.classes == tgt.classes, "Class order differs between domains"
    TASKS = task_classes(args.dataset)
    n_tasks = len(TASKS)

    teacher = build_model(src.names, prompt_template(args.dataset, s), args.r)    # source models (one LoRA per task)
    model = build_model(src.names, prompt_template(args.dataset, t), args.r)      # target experts (one per task)
    test_loaders = [tgt.loader(tgt.test_idx[j], workers=args.workers) for j in range(n_tasks)]
    cache = (Path(args.cache_root).expanduser() / args.dataset / s / f"seed{seed}"
             / f"difflora_r{args.r}_ep{args.source_epochs}_lr{args.source_lr}_ipc{args.ipc}_it{args.recover_iters}")
    acc, routing, oracle = np.zeros((n_tasks, n_tasks)), np.zeros((n_tasks, n_tasks)), np.zeros((n_tasks, n_tasks))
    seen, stats = [], []

    for i in range(n_tasks):
        log(f"--- seed {seed} | {s} → {t} | task {i} ---")
        classes = TASKS[i]
        seen = seen + classes

        # Source side; the seed is reset so that a cached or a newly computed source gives the same target run
        seed_everything(seed + 1000 * (i + 1))
        anchors = source_phase(teacher, src, i, classes, seen, cache / f"task{i}.pt", args)

        # Target adaptation: new expert initialized from the source LoRA, experts of earlier tasks frozen
        seed_everything(seed + 2000 * (i + 1))
        train_loader = tgt.loader(tgt.train_idx[i], workers=args.workers)       # center-cropped, labels not used
        add_task_all(model)
        load_newest_lora(model, anchors["lora"])
        set_active_task(model, i)
        if args.plain_lora:
            make_newest_plain(model)
        n_params = sum(p.numel() for p in lora_parameters(model) + lambda_parameters(model))
        log(f"  trainable params {n_params:,} | target images {len(tgt.train_idx[i])}")
        adapt_task(model, teacher, tgt, tgt.train_idx[i], anchors, classes, args, log)

        # Task bank for the routing, then test on all tasks seen so far without task identifier
        stats.append(task_statistics(model, train_loader))
        bank = task_bank(stats)
        log(f"  task bank {i}: {stats[-1]['n']} target train images | Ledoit-Wolf shrinkage {stats[-1]['shrinkage']:.3f}")

        for j in range(i + 1):
            acc[i, j], routing[i, j], oracle[i, j] = evaluate(model, test_loaders[j], j, TASKS, seen, bank)
            print(f"[{s} → {t}] Task {j}: accuracy {acc[i, j] * 100:.2f}% | routing {routing[i, j] * 100:.1f}% | "
                  f"oracle {oracle[i, j] * 100:.2f}%", flush=True)

    final, final_route, final_oracle = float(acc[-1].mean()), float(routing[-1].mean()), float(oracle[-1].mean())
    forget, forget_t = forgetting(acc)
    print(f"\nFinal Target Accuracy Matrix:\n{acc}")
    print(f"\nFinal Average Target Accuracy: {final * 100:.2f}%")
    print(f"Final Average Routing Accuracy: {final_route * 100:.2f}%")
    print(f"Final Average Oracle Accuracy (task identifier given, analysis only): {final_oracle * 100:.2f}%")
    print(f"Average Target Forgetting: {forget:.4f}", flush=True)

    out = Path(args.out_dir) / "results" / args.dataset / "json"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"seed{seed}_{s}_to_{t}.json", "w") as f:
        json.dump({"seed": seed, "source": s, "target": t, "args": vars(args), "final_acc": final,
                   "final_routing": final_route, "final_acc_oracle": final_oracle, "forgetting": forget,
                   "forgetting_per_task": forget_t, "results": acc.tolist(), "routing": routing.tolist(),
                   "results_oracle": oracle.tolist()}, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="Office31", choices=list(DATASETS))
    p.add_argument("--data_root", default="~/datasets")
    p.add_argument("--out_dir", default="experiments/manual")
    p.add_argument("--cache_root", default=str(Path(__file__).parent / "outputs" / "cl"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=int, default=1, help="seeds: seed, seed + 1, ...")
    p.add_argument("--pairs", default="all", help="'all' or e.g. amazon-dslr,dslr-webcam")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--source_epochs", type=int, default=50)
    p.add_argument("--source_lr", type=float, default=5e-4)
    p.add_argument("--ipc", type=int, default=10, help="synthetic images per class")
    p.add_argument("--recover_iters", type=int, default=2000)
    p.add_argument("--r", type=int, default=8, help="LoRA rank")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0025)
    p.add_argument("--rho", type=float, default=0.01)
    p.add_argument("--temperature", type=float, default=2.0, help="τ of L_task")
    p.add_argument("--lam_zs", type=float, default=0.5, help="β of L_ZS")
    p.add_argument("--no_osam", action="store_true", help="no SAM: plain AdamW step")
    p.add_argument("--plain_lora", action="store_true", help="λ = 0 and Q2 LoRA frozen in the target experts")
    args = p.parse_args()
    assert dev == "cuda", "No GPU visible"

    pairs = DATASETS[args.dataset]["pairs"]
    if args.pairs != "all":
        chosen = [tuple(x.split("-")) for x in args.pairs.split(",")]
        pairs = [x for x in pairs if x in chosen]
        assert len(pairs) == len(chosen), f"Unknown pair in {args.pairs}"
    log(f"Device: {dev} | {vars(args)}")
    for run_idx in range(args.runs):
        for s, t in pairs:
            seed = args.seed + run_idx
            # Resume: a pair with a saved result is skipped. Every pair resets its own seeds, so the remaining
            # pairs give the same results as an uninterrupted run.
            if (Path(args.out_dir) / "results" / args.dataset / "json" / f"seed{seed}_{s}_to_{t}.json").exists():
                log(f"Skip seed {seed} | {s} → {t}: result already saved")
                continue
            run_pair(args, seed, s, t)
    log("All runs done.")
