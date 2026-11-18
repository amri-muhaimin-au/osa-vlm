# Datasets as class-incremental tasks (Section 5.1 of the paper).
import copy
from pathlib import Path
import numpy as np
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

DATASETS = {
    "Office31": dict(folder="office31/{}/images", n_classes=31, task_sizes=[6, 6, 6, 6, 7], shuffle_split=False,
                     pairs=[("amazon", "dslr"), ("amazon", "webcam"), ("dslr", "amazon"),
                            ("dslr", "webcam"), ("webcam", "amazon"), ("webcam", "dslr")]),
    "OfficeHome": dict(folder="officehome/{}", n_classes=65, task_sizes=[5] * 13, shuffle_split=False,
                       pairs=[("Art", "Clipart"), ("Art", "Product"), ("Art", "Real_World"),
                              ("Clipart", "Art"), ("Clipart", "Product"), ("Clipart", "Real_World"),
                              ("Product", "Art"), ("Product", "Clipart"), ("Product", "Real_World"),
                              ("Real_World", "Art"), ("Real_World", "Clipart"), ("Real_World", "Product")]),
    "VisDA": dict(folder="visda/{}", n_classes=12, task_sizes=[3] * 4, shuffle_split=True,
                  pairs=[("train", "validation")]),
    "DomainNet": dict(folder="domainnet/{}", n_classes=345, task_sizes=[23] * 15, shuffle_split=True,
                      pairs=[("clipart", "sketch"), ("sketch", "clipart")]),
}
SPLIT = 0.9                                                       # per class: 90% train, 10% test

# Images are normalized with ImageNet statistics; model.py converts them to the CLIP normalization.
_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
clean_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), _norm])
source_tf = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
                                transforms.ToTensor(), _norm])
adapt_tf = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.5, 1.0)), transforms.RandomHorizontalFlip(),
                               transforms.ToTensor(), _norm])


def task_classes(dataset):
    # Tasks follow the alphabetical class order (ImageFolder), e.g. [[0..5], [6..11], ...]
    out, start = [], 0
    for size in DATASETS[dataset]["task_sizes"]:
        out.append(list(range(start, start + size)))
        start += size
    return out


def prompt_template(dataset, domain):
    if dataset == "DomainNet":
        return {"clipart": "a clipart drawing of a {}", "sketch": "a black-and-white sketch of a {}"}[domain]
    return "a photo of a {}"


def domain_folder(data_root, dataset, domain):
    std = Path(data_root).expanduser() / DATASETS[dataset]["folder"].format(domain)
    for cand in (std, Path(str(std).removesuffix("/images"))):
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"Folder of {dataset}/{domain} not found: {std}")


class DomainTasks:
    # The split is random and depends on the seed: call seed_everything(seed) first, then build the source and the
    # target domain in this order (main.py), so that a seed always gives the same split.
    def __init__(self, dataset, domain, data_root):
        cfg = DATASETS[dataset]
        self.ds = datasets.ImageFolder(domain_folder(data_root, dataset, domain))
        assert len(self.ds.classes) == cfg["n_classes"], f"{domain}: {len(self.ds.classes)} classes"
        self.classes = self.ds.classes
        self.names = [c.replace("_", " ").lower() for c in self.classes]
        targets = np.asarray(self.ds.targets)
        self.train_idx, self.test_idx = [], []
        for classes in task_classes(dataset):
            train, test = [], []
            for cls in classes:
                idx = (targets == cls).nonzero()[0]
                n = int(SPLIT * len(idx))
                if cfg["shuffle_split"]:
                    np.random.shuffle(idx)
                    chosen = idx[:n].tolist()
                else:
                    chosen = np.random.choice(idx, n, replace=False).tolist()
                picked = set(chosen)
                train += chosen
                test += [x for x in idx.tolist() if x not in picked]
            assert set(train).isdisjoint(test), "Train and test overlap"
            self.train_idx.append(train)
            self.test_idx.append(test)

    def _subset(self, idx, tf):
        ds = copy.copy(self.ds)
        ds.transform = tf
        return Subset(ds, idx)

    def loader(self, idx, tf=clean_tf, batch_size=64, shuffle=False, workers=4):
        return DataLoader(self._subset(idx, tf), batch_size=batch_size, shuffle=shuffle, num_workers=workers)


class AdaptTaskSet(Dataset):
    # Unlabeled target images for the adaptation: the label is dropped here, so training never sees it.
    def __init__(self, tasks, idx):
        self.ds = tasks._subset(idx, adapt_tf)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i][0]
