# 2-D t-SNE of the test features after every task (class-incremental, no task identifier at test time).
# Runs the same procedure as main.py (same seeds, same source cache), and after task i keeps, for the test images
# of tasks 1..i: the frozen CLIP feature (used by the routing) and the feature of the routed expert (Eqs. 20-21).
# The adapted experts and the task bank are saved too, so later analyses need no new adaptation.
#   python tsne.py --dataset Office31 --pairs amazon-webcam,dslr-amazon --cache_root ~/osa-vlm-cl-full-data-v4/outputs/cl
import argparse, time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from data import DATASETS, DomainTasks, task_classes, prompt_template
from model import dev, build_model, add_task_all, set_active_task, load_newest_lora, make_newest_plain, \
    set_lora_enabled, newest_lora_state
from source import source_phase
from adapt import adapt_task
from routing import task_statistics, task_bank, route, evaluate
from main import seed_everything, log


@torch.no_grad()
def test_features(model, loader, task_classes_, bank):
    # Frozen CLIP feature, routed expert, feature of the routed expert and its prediction, per test image
    model.eval()
    Zc, Ze, Y, K, P = [], [], [], [], []
    for x, y in loader:
        x = x.to(dev)
        set_lora_enabled(model, False)
        zc = model.image_features(x).float()
        set_lora_enabled(model, True)
        k_hat = route(zc, bank)
        ze, pred = torch.empty_like(zc), torch.empty(len(x), dtype=torch.long, device=dev)
        for e in k_hat.unique().tolist():
            set_active_task(model, e)
            pick = k_hat == e
            cls = torch.tensor(task_classes_[e], device=dev)
            z = model.image_features(x[pick]).float()
            ze[pick] = z
            pred[pick] = cls[model.logits_from_features(z, model.text_features(cls)).argmax(1)]
        Zc.append(zc.cpu()); Ze.append(ze.cpu()); Y.append(y); K.append(k_hat.cpu()); P.append(pred.cpu())
    return [torch.cat(v).numpy() for v in (Zc, Ze, Y, K, P)]


def run_pair(args, seed, s, t, out):
    # Identical to main.run_pair (seed order included) plus the feature dump after every task
    seed_everything(seed)
    log(f"===== t-SNE | seed {seed} | {s} → {t} =====")
    src, tgt = DomainTasks(args.dataset, s, args.data_root), DomainTasks(args.dataset, t, args.data_root)
    TASKS = task_classes(args.dataset)
    teacher = build_model(src.names, prompt_template(args.dataset, s), args.r)
    model = build_model(src.names, prompt_template(args.dataset, t), args.r)
    test_loaders = [tgt.loader(tgt.test_idx[j], workers=args.workers) for j in range(len(TASKS))]
    cache = (Path(args.cache_root).expanduser() / args.dataset / s / f"seed{seed}"
             / f"difflora_r{args.r}_ep{args.source_epochs}_lr{args.source_lr}_ipc{args.ipc}_it{args.recover_iters}")
    (out / "experts").mkdir(parents=True, exist_ok=True)
    seen, stats = [], []
    for i, classes in enumerate(TASKS):
        seen = seen + classes
        seed_everything(seed + 1000 * (i + 1))
        anchors = source_phase(teacher, src, i, classes, seen, cache / f"task{i}.pt", args)
        seed_everything(seed + 2000 * (i + 1))
        train_loader = tgt.loader(tgt.train_idx[i], workers=args.workers)
        add_task_all(model)
        load_newest_lora(model, anchors["lora"])
        set_active_task(model, i)
        if args.plain_lora:
            make_newest_plain(model)
        adapt_task(model, teacher, tgt, tgt.train_idx[i], anchors, classes, args, log)
        stats.append(task_statistics(model, train_loader))
        bank = task_bank(stats)
        torch.save({"lora": newest_lora_state(model), "stats": stats[-1], "classes": classes},
                   out / "experts" / f"task{i}.pt")
        accs = [evaluate(model, test_loaders[j], j, TASKS, seen, bank)[0] for j in range(i + 1)]
        log(f"  after task {i}: accuracy {np.mean(accs) * 100:.2f}% (same value as main.py)")
        parts = [test_features(model, test_loaders[j], TASKS, bank) + [np.full(len(test_loaders[j].dataset), j)]
                 for j in range(i + 1)]
        Zc, Ze, Y, K, P, T = [np.concatenate(v) for v in zip(*parts)]
        np.savez(out / f"feats_task{i}.npz", clip=Zc, expert=Ze, y=Y, task=T, routed=K, pred=P)
    return len(TASKS), [n.title() for n in tgt.names]


def embed(Z, seed):
    perplexity = min(30.0, (len(Z) - 1) / 3)
    return TSNE(n_components=2, perplexity=perplexity, init="pca", metric="cosine", random_state=seed).fit_transform(Z)


def stages(n_tasks, max_cols):
    # Tasks shown as columns: all of them, or max_cols evenly spaced ones that include the first and the last
    if n_tasks <= max_cols:
        return list(range(n_tasks))
    return sorted(set(np.linspace(0, n_tasks - 1, max_cols).round().astype(int).tolist()))


def plot_pair(out, n_tasks, names, title, seed, max_cols=5):
    # Rows: routed expert, frozen CLIP. Columns: after selected tasks. One figure coloured by class, one by task.
    S = stages(n_tasks, max_cols)
    D = [np.load(out / f"feats_task{i}.npz") for i in S]
    E = {(r, c): embed(D[c][r], seed) for r in ("expert", "clip") for c in range(len(S))}
    rows = (("expert", "Routed expert"), ("clip", "Frozen CLIP"))
    for colour_by in ("class", "task"):
        fig, axes = plt.subplots(2, len(S), figsize=(3.2 * len(S), 6.6), squeeze=False)
        n_col = len(names) if colour_by == "class" else n_tasks
        cmap = plt.get_cmap("turbo" if colour_by == "class" or n_tasks > 10 else "tab10", n_col)
        for col, d in enumerate(D):
            i = col
            c = d["y"] if colour_by == "class" else d["task"]
            wrong = d["routed"] != d["task"]
            for r, (key, label) in enumerate(rows):
                ax, xy = axes[r, i], E[(key, i)]
                ax.scatter(xy[~wrong, 0], xy[~wrong, 1], c=c[~wrong], cmap=cmap, vmin=0, vmax=n_col - 1, s=6)
                ax.scatter(xy[wrong, 0], xy[wrong, 1], c=c[wrong], cmap=cmap, vmin=0, vmax=n_col - 1, s=18,
                           marker="x", linewidths=0.8)
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"after task {S[col] + 1}", fontsize=10)
                if i == 0:
                    ax.set_ylabel(label, fontsize=10)
        fig.suptitle(f"{title}, coloured by {colour_by} (x = routed to a wrong expert)", fontsize=11)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"tsne_{colour_by}.{ext}", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="Office31", choices=list(DATASETS))
    p.add_argument("--data_root", default="~/datasets")
    p.add_argument("--out_dir", default="tsne_out")
    p.add_argument("--cache_root", default=str(Path(__file__).parent / "outputs" / "cl"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pairs", default="all", help="'all' or e.g. amazon-webcam,dslr-amazon")
    p.add_argument("--plot_only", action="store_true", help="only redraw from saved features")
    p.add_argument("--max_cols", type=int, default=5, help="tasks shown per figure (evenly spaced, last included)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--source_epochs", type=int, default=50)
    p.add_argument("--source_lr", type=float, default=5e-4)
    p.add_argument("--ipc", type=int, default=10)
    p.add_argument("--recover_iters", type=int, default=2000)
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0025)
    p.add_argument("--rho", type=float, default=0.01)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--lam_zs", type=float, default=0.5)
    p.add_argument("--no_osam", action="store_true")
    p.add_argument("--plain_lora", action="store_true")
    args = p.parse_args()

    pairs = DATASETS[args.dataset]["pairs"]
    if args.pairs != "all":
        chosen = [tuple(x.split("-")) for x in args.pairs.split(",")]
        pairs = [x for x in pairs if x in chosen]
        assert len(pairs) == len(chosen), f"Unknown pair in {args.pairs}"
    for s, t in pairs:
        out = Path(args.out_dir) / args.dataset / f"{s}_to_{t}" / f"seed{args.seed}"
        title = f"{args.dataset} {s} → {t}, seed {args.seed}"
        n_tasks = len(task_classes(args.dataset))
        if args.plot_only or (out / f"feats_task{n_tasks - 1}.npz").exists():   # features saved: only redraw
            names = [n.title() for n in DomainTasks(args.dataset, t, args.data_root).names]
        else:
            assert dev == "cuda", "No GPU visible"
            start = time.time()
            n_tasks, names = run_pair(args, args.seed, s, t, out)
            log(f"  {s} → {t} done in {(time.time() - start) / 60:.1f} min")
        plot_pair(out, n_tasks, names, title, args.seed, args.max_cols)
        log(f"  figures: {out}/tsne_class.png, {out}/tsne_task.png")
