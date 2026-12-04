from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def balanced_indices(labels: np.ndarray, count: int, rng: np.random.Generator,
                     excluded: set[int] | None = None) -> np.ndarray:
    excluded = excluded or set()
    ids = []
    for c in range(10):
        available = np.asarray([int(i) for i in np.flatnonzero(labels == c) if int(i) not in excluded])
        if len(available) < count:
            raise ValueError(f"Not enough samples in class {c}")
        ids.extend(rng.choice(available, count, replace=False).tolist())
    return np.asarray(ids, dtype=np.int64)


def prepare(dataset: str, destination: Path, seed: int) -> None:
    """Explicit download command. Training/validation never import holdout labels."""
    if (destination / "dataset.npz").exists():
        raise ValueError("Prepared data already exists; choose a new directory")
    import torchvision.datasets as datasets

    destination.mkdir(parents=True, exist_ok=True)
    raw = destination / "raw"
    if dataset == "cifar10":
        official_train = datasets.CIFAR10(str(raw), train=True, download=True)
        official_test = datasets.CIFAR10(str(raw), train=False, download=True)
        x_train, y_train = official_train.data, np.asarray(official_train.targets)
        x_test, y_test = official_test.data, np.asarray(official_test.targets)
    elif dataset == "svhn":
        official_train = datasets.SVHN(str(raw), split="train", download=True)
        official_test = datasets.SVHN(str(raw), split="test", download=True)
        x_train, y_train = official_train.data.transpose(0, 2, 3, 1), official_train.labels
        x_test, y_test = official_test.data.transpose(0, 2, 3, 1), official_test.labels
    else:
        raise ValueError(dataset)
    rng = np.random.default_rng(seed)
    tr = balanced_indices(y_train, 1000, rng)
    val = balanced_indices(y_train, 200, rng, set(tr.tolist()))
    public = balanced_indices(y_test, 200, rng)
    holdout = balanced_indices(y_test, 50, rng, set(public.tolist()))
    arrays = {"train_x": x_train[tr], "train_y": y_train[tr],
              "validation_x": x_train[val], "validation_y": y_train[val],
              "public_x": x_test[public], "public_y": y_test[public]}
    np.savez_compressed(destination / "dataset.npz", **arrays)
    np.savez_compressed(destination / "holdout_inputs.npz", x=x_test[holdout], ids=holdout)
    # Kept separate from dataset.npz; not read by the experiment runner.
    np.savez_compressed(destination / "holdout_labels.npz", ids=holdout, y=y_test[holdout])
    with (destination / "split_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "source", "original_index", "split", "row"])
        writer.writeheader()
        for split, source, indices in [("train", "train", tr), ("validation", "train", val),
                                       ("public", "test", public), ("holdout", "test", holdout)]:
            writer.writerows({"sample_id": f"{dataset}:{source}:{i}", "source": source,
                              "original_index": int(i), "split": split, "row": row}
                             for row, i in enumerate(indices))
    manifest = {"dataset": dataset, "seed": seed, "torchvision": __import__("torchvision").__version__,
                "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in destination.iterdir() if p.is_file()}}
    (destination / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def image_tensor(array: np.ndarray) -> torch.Tensor:
    # Official sources use uint8 NHWC; normalization is (ToTensor - .5) / .5.
    if array.dtype != np.uint8 or array.ndim != 4 or array.shape[1:] != (32, 32, 3):
        raise ValueError("Expected uint8 images with shape [N,32,32,3]")
    return torch.from_numpy(array.copy()).permute(0, 3, 1, 2).float().div(127.5).sub(1)


def synthetic(seed: int) -> dict:
    """Small wiring test, deliberately not a scientific benchmark."""
    rng = np.random.default_rng(seed)
    result = {}
    prototypes = rng.normal(0, 0.3, (10, 3, 32, 32)).astype(np.float32)
    for name, per_class in [("train", 40), ("validation", 4), ("public", 4)]:
        labels = np.repeat(np.arange(10), per_class)
        images = prototypes[labels] + rng.normal(0, 0.1, (len(labels), 3, 32, 32)).astype(np.float32)
        result[name + "_x"] = torch.from_numpy(images)
        result[name + "_y"] = torch.from_numpy(labels).long()
    return result
