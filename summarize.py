# Results table from the json files (no GPU needed).
#   python summarize.py                  every run folder in experiments/
#   python summarize.py experiments/X    one run folder, with every pair
# Accuracy = mean over the pairs for every seed, then mean ± std over the seeds that have all pairs.
import glob, json, sys
from collections import defaultdict
import numpy as np

folders = sys.argv[1:] or sorted(glob.glob("experiments/*_*runs_*"))
for folder in folders:
    res = [json.load(open(f)) for f in sorted(glob.glob(f"{folder}/results/*/json/*.json"))]
    if not res:
        print(f"{folder}: no pair finished yet"); continue
    by_seed, by_pair = defaultdict(list), defaultdict(list)
    for d in res:
        by_seed[d["seed"]].append(d["final_acc"] * 100)
        by_pair[f"{d['source']}->{d['target']}"].append(d)
    n_pairs = len(by_pair)
    full = [np.mean(v) for v in by_seed.values() if len(v) == n_pairs]
    route = np.mean([d["final_routing"] for d in res]) * 100
    forget = np.mean([d["forgetting"] for d in res])
    by_seed_orc = defaultdict(list)                                    # older json files have no oracle
    for d in res:
        if "final_acc_oracle" in d:
            by_seed_orc[d["seed"]].append(d["final_acc_oracle"] * 100)
    orc = [np.mean(v) for v in by_seed_orc.values() if len(v) == n_pairs]
    orc = f" | oracle {np.mean(orc):.2f} ± {np.std(orc):.2f}" if orc else ""
    print(f"\n{folder}: {len(res)} pair runs | accuracy {np.mean(full):.2f} ± {np.std(full):.2f} ({len(full)} full seeds)"
          f" | routing {route:.1f}{orc} | forgetting {forget:.4f}" if full else f"\n{folder}: {len(res)} pair runs")
    if len(sys.argv) > 1:
        for p, ds in by_pair.items():
            a = np.array([d["final_acc"] for d in ds]) * 100
            print(f"  {p:<24} n={len(a)}  {a.mean():6.2f} ± {a.std():5.2f} | routing "
                  f"{np.mean([d['final_routing'] for d in ds]) * 100:5.1f}")
