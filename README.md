# OSA-VLM

Code of the paper **"Source-Free Cross-Domain Continual Learning via Orthogonal Sharpness-Aware Vision Language Models"**.

OSA-VLM learns a sequence of tasks with new classes in a labeled source domain and an unlabeled target domain. The source data of a task are not available after that task, the target labels are never used for training, no exemplar is stored, and no task identifier is given at test time (class-incremental setting).

For every task *k*:

1. **Source side.** A differential LoRA expert is trained on top of a frozen CLIP ViT-B/16 with the labeled source data, and the task is distilled into a few synthetic anchor images per class. Only the anchors and the source LoRA are passed on.
2. **Target adaptation.** A new expert is initialized from the source LoRA and adapted to the unlabeled target images. Each target image is paired with its nearest anchor, whose soft label is the training target, together with a zero-shot consistency loss. Every step is a sharpness-aware (SAM) update. The experts of earlier tasks stay frozen.
3. **Task bank.** The mean and the Ledoit-Wolf covariance of the frozen CLIP features of the target images are stored (statistics only, no images).
4. **Inference.** A test image is routed to one expert by the Mahalanobis distance with a shared covariance, and that expert predicts the class among the classes of its task.

## Files

| File | Content |
|---|---|
| `main.py` | Whole procedure per task and evaluation; saves one json per (seed, domain pair) |
| `model.py` | CLIP with one differential LoRA expert per task (random orthogonal down-projection) |
| `source.py` | Source training, dataset distillation, anchors (cached) |
| `adapt.py` | Anchor pairing, task loss, zero-shot loss, SAM step |
| `routing.py` | Task bank, shared covariance, Mahalanobis routing, evaluation |
| `data.py` | Datasets, task split (alphabetical class order), 90% / 10% train / test split per class |
| `run.sh` | Runs all domain pairs and seeds of one or more datasets |
| `summarize.py` | Accuracy table (mean ± std over seeds) from the json files |
| `trace.ipynb` | Step-by-step trace of one domain pair on a few images (short settings, for reading the code) |

## Installation

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

The CLIP weights (`openai/clip-vit-base-patch16`) are downloaded from Hugging Face on the first run.

## Data

Put the datasets under one folder (default `~/datasets`), one subfolder per class (`ImageFolder` layout):

```
datasets/
├── office31/{amazon,dslr,webcam}/images/<class>/*.jpg
├── officehome/{Art,Clipart,Product,Real_World}/<class>/*.jpg
├── visda/{train,validation}/<class>/*.jpg
└── domainnet/{clipart,sketch}/<class>/*.jpg
```

| Dataset | Classes | Tasks | Domain pairs |
|---|---|---|---|
| Office-31 | 31 | 5 (6, 6, 6, 6, 7 classes) | all 6 |
| Office-Home | 65 | 13 × 5 classes | all 12 |
| VisDA | 12 | 4 × 3 classes | train → validation |
| DomainNet | 345 | 15 × 23 classes | clipart → sketch, sketch → clipart |

## Running

```bash
GPU=0 RUNS=5 DATA_ROOT=~/datasets bash run.sh Office31
python summarize.py                                   # all runs
python summarize.py experiments/<run folder>          # one run, with every pair
```

A run can take many hours, so use `tmux` or `screen`. If a run stops, the same command resumes it: the pairs that already have a json result are skipped, and the remaining pairs give the same results as an uninterrupted run, because every pair resets its own seeds.

The source LoRA and the anchors are computed once per (dataset, source domain, seed, task) and cached in `outputs/cl` (`CACHE_ROOT`); all pairs with the same source domain reuse them. The first run of a source domain is therefore slower.

Single pairs or seeds can be run with `main.py` directly, e.g.

```bash
python main.py --dataset Office31 --pairs amazon-dslr --seed 0 --runs 1 --out_dir experiments/test
```

### Default hyperparameters

| | Argument | Default |
|---|---|---|
| Source LoRA: epochs, learning rate (AdamW) | `--source_epochs`, `--source_lr` | 50, 5e-4 |
| Anchors: images per class, distillation iterations | `--ipc`, `--recover_iters` | 10, 2000 |
| LoRA rank | `--r` | 8 |
| Target adaptation: epochs, batch size, learning rate (AdamW) | `--epochs`, `--batch`, `--lr` | 50, 32, 2.5e-3 |
| SAM radius ρ | `--rho` | 0.01 |
| Temperature τ of the task loss | `--temperature` | 2 |
| Weight β of the zero-shot loss | `--lam_zs` | 0.5 |

### Ablations

| Argument | Effect |
|---|---|
| `--lam_zs 0` | no zero-shot loss |
| `--no_osam` | one plain AdamW step instead of the SAM update |
| `--plain_lora` | no differential branch: λ = 0 and the second query LoRA frozen in every target expert |

For example `GPU=0 RUNS=5 EXTRA="--no_osam" bash run.sh Office31`.

## Output

Each (seed, pair) gives `experiments/<run>/results/<dataset>/json/seed{s}_{source}_to_{target}.json` with

- `final_acc`: average accuracy over all tasks after the last task, without task identifier;
- `final_routing`: share of test images routed to the expert of their own task;
- `forgetting`: average forgetting;
- `results`, `routing`: accuracy and routing matrices (row = after task *i*, column = test task *j*).

Target labels are used only for these test metrics.

## Citation

```bibtex
@article{osavlm,
  title  = {Source-Free Cross-Domain Continual Learning via Orthogonal Sharpness-Aware Vision Language Models},
  author = {Muhaimin, Amri and Pratama, Mahardhika and Arigusti, Rizal Hamdan},
  note   = {Under review},
  year   = {2026}
}
```
