# Fused variant

Code of the **fused model** in the section *Analysis of Expert Fusion* of the paper. Instead of one expert per task with routing, all tasks share **one fused differential LoRA**:

- the LoRA of every finished task is added to a fixed buffer, `H += μ_k A_k B_k`, with a trainable weight `μ_k` per task;
- the mixing coefficient λ is shared by all tasks;
- the gradients of a new task are projected onto the orthogonal complement of the subspace of the earlier tasks (gradient orthogonal refreshing, `--gor`);
- the source side is a fused continual learner too, with its own cache in `outputs/cl_fused`;
- there is no routing: at test time the fused model predicts among all classes seen so far, without task identifier.

This folder is the exact code of the reported fused runs (seed 0, Office-31 and Office-Home). Only comments were edited for the release, so some comments refer to an earlier numbering of the draft equations. It is independent of the main code in the parent folder and uses the same Python environment (`../requirements.txt`).

## Running

From this folder:

```bash
GPU=0 bash run.sh Office31 OfficeHome
```

or a single pair:

```bash
python evaluate_cl.py --dataset Office31 --pairs amazon-dslr --seed 0 --runs 1 --gor --out_dir experiments/test
```

Quick check that everything runs (a few minutes; `--smoke` shortens only the adaptation, so the source settings are shortened too, with a separate cache):

```bash
python evaluate_cl.py --dataset Office31 --smoke --source_epochs 1 --recover_iters 10 --cache_root /tmp/smoke_cache_fused
```

The default arguments are those of the reported runs: 30 adaptation epochs, batch size 32, rank 8, AdamW with learning rate 5e-4 for A and λ and 1e-2 for μ, ρ = 0.01, τ = 2, β = 0.5, orthogonality weight 1e-4 on μ, GOR threshold 0.95. The source LoRA and the anchors use the same settings as the main code (50 epochs, learning rate 5e-4, 10 images per class, 2000 iterations).

## Output

One json per (seed, pair) in `experiments/<run>/results/<dataset>/json/`, with `final_acc` (average accuracy after the last task, without task identifier), `forgetting` and the accuracy matrix `results`.

## Reported results (seed 0)

| Dataset | Accuracy (%) | Forgetting (%) |
|---|---|---|
| Office-31 (average of 6 pairs) | 85.63 | 6.95 |
| Office-Home (average of 12 pairs) | 61.72 | 21.30 |
