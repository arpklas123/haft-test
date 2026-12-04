from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class CNN(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(channels, channels * 2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(channels * 2 * 8 * 8, 128), nn.ReLU(),
        )
        self.head = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def snapshot(model: nn.Module, optimizer: torch.optim.Optimizer, step: int) -> dict:
    return copy.deepcopy({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    })


def restore(model: nn.Module, optimizer: torch.optim.Optimizer, state: dict) -> None:
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def random_batches(ids: np.ndarray, steps: int, batch_size: int, seed: int) -> list[list[int]]:
    if len(ids) == 0 or steps <= 0 or batch_size <= 0:
        raise ValueError("Nonempty IDs and positive step/batch counts required")
    rng = np.random.default_rng(seed)
    stream: list[int] = []
    while len(stream) < steps * batch_size:
        stream.extend(rng.permutation(ids).tolist())
    return [stream[i * batch_size:(i + 1) * batch_size] for i in range(steps)]


def episode_batches(ids: np.ndarray, repeats: int, batch_size: int, seed: int) -> list[list[int]]:
    if len(ids) % batch_size:
        raise ValueError("Episode size must be divisible by batch size")
    rng = np.random.default_rng(seed)
    return [batch.tolist() for _ in range(repeats)
            for batch in np.split(rng.permutation(ids), len(ids) // batch_size)]


def exposure(schedule: list[list[int]], forget_ids: np.ndarray) -> dict[int, dict[str, int]]:
    result = {int(i): {"count": 0, "first_step": -1, "last_step": -1} for i in forget_ids}
    for step, batch in enumerate(schedule):
        for i in batch:
            if i in result:
                row = result[i]
                row["count"] += 1
                if row["first_step"] < 0:
                    row["first_step"] = step
                row["last_step"] = step
    return result


@dataclass(frozen=True)
class HAFTConfig:
    steps: int = 50
    base_lr: float = 0.0001
    tau: float = 80.0
    low: float = 0.5
    high: float = 2.0

    def __post_init__(self) -> None:
        if self.steps <= 0 or not all(math.isfinite(v) for v in
                (self.base_lr, self.tau, self.low, self.high)):
            raise ValueError("HAFT parameters must be finite with positive steps")
        if self.base_lr <= 0 or self.tau <= 0 or not 0 < self.low <= self.high:
            raise ValueError("Invalid HAFT learning-rate bounds or timescale")


def haft_policy(history: dict[int, dict[str, int]], completed_steps: int,
                config: HAFTConfig, use_history: bool = True) -> dict[str, Any]:
    """Only exposure metadata enters the policy; no labels, predictions or reference."""
    if not use_history:
        return {"name": "HAFT-no-history", "formula": "lr=base_lr", "uses_history": False,
                "recency": None, "mean_age": None, "lr_multiplier": 1.0,
                "lr": config.base_lr, "config": asdict(config)}
    if not history or completed_steps <= 0:
        raise ValueError("A nonempty, observed deletion request is required")
    ages = []
    for row in history.values():
        if (row["count"] <= 0 or not 0 <= row["first_step"] <= row["last_step"] < completed_steps):
            raise ValueError("Invalid or unobserved exposure record")
        ages.append(completed_steps - 1 - row["last_step"])
    recency = float(np.exp(-np.asarray(ages, dtype=np.float64) / config.tau).mean())
    multiplier = config.low + (config.high - config.low) * recency
    return {"name": "HAFT-v1",
            "formula": "lr=base_lr*(low+(high-low)*mean(exp(-age/tau)))",
            "uses_history": True, "recency": recency,
            "mean_age": float(np.mean(ages)),
            "lr_multiplier": multiplier, "lr": config.base_lr * multiplier,
            "config": asdict(config)}


def train(model: nn.Module, optimizer: torch.optim.Optimizer, x: torch.Tensor,
          y: torch.Tensor, schedule: list[list[int]], device: torch.device,
          capture: set[int] | None = None, offset: int = 0, on_step=None) -> tuple[list[dict], dict, float]:
    capture = capture or set()
    checkpoints = {}
    model.train()
    if offset in capture:
        checkpoints[offset] = snapshot(model, optimizer, offset)
    history = []
    sync(device)
    started = time.perf_counter()
    for local_step, ids in enumerate(schedule):
        batch_x, batch_y = x[ids].to(device), y[ids].to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(batch_x), batch_y)
        loss.backward()
        optimizer.step()
        step = offset + local_step + 1
        history.append({"step": step, "loss": float(loss.detach()),
                        "lr": optimizer.param_groups[0]["lr"]})
        if on_step is not None:
            on_step(local_step + 1, len(schedule), history[-1])
        if step in capture:
            checkpoints[step] = snapshot(model, optimizer, step)
    sync(device)
    return history, checkpoints, time.perf_counter() - started


@torch.inference_mode()
def predict(model: CNN, x: torch.Tensor, device: torch.device,
            batch_size: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    probabilities, features = [], []
    for batch in x.split(batch_size):
        f = model.features(batch.to(device))
        probabilities.append(model.head(f).softmax(dim=1).cpu())
        features.append(f.cpu())
    return torch.cat(probabilities), torch.cat(features)


class MemoryBank:
    def __init__(self, ids: np.ndarray, labels: torch.Tensor, features: torch.Tensor):
        self.ids = np.asarray(ids)
        self.labels = labels.cpu().clone()
        self.features = nn.functional.normalize(features.cpu(), dim=1)

    def delete(self, ids: np.ndarray) -> "MemoryBank":
        mask = ~np.isin(self.ids, ids)
        return MemoryBank(self.ids[mask], self.labels[mask], self.features[mask])

    def probabilities(self, query_ids: np.ndarray, query_features: torch.Tensor, k: int = 5):
        if len(self.ids) <= k:
            raise ValueError("Memory Bank must contain more than k entries")
        result = []
        for start in range(0, len(query_ids), 256):
            q = nn.functional.normalize(query_features[start:start + 256].cpu(), dim=1)
            similarity = q @ self.features.T
            same = torch.from_numpy(query_ids[start:start + 256, None] == self.ids[None, :])
            similarity[same] = -torch.inf
            neighbors = similarity.topk(k, dim=1).indices
            result.append(nn.functional.one_hot(self.labels[neighbors], 10).float().mean(dim=1))
        return torch.cat(result)


def scores(p: torch.Tensor, labels: torch.Tensor, reference: torch.Tensor) -> dict:
    if len(p) != len(labels) or p.shape != reference.shape or len(p) == 0:
        raise ValueError("Mismatched evaluation arrays")
    loss = -p[torch.arange(len(p)), labels].clamp_min(1e-12).log()
    correct = p.argmax(dim=1) == labels
    return {"accuracy": float(correct.float().mean()), "cross_entropy": float(loss.mean()),
            "gap": float((0.5 * (p - reference).abs().sum(dim=1)).mean()),
            "class_accuracy": {str(c): float(correct[labels == c].float().mean())
                               for c in range(10) if (labels == c).any()}}


def membership_auc(member: torch.Tensor, nonmember: torch.Tensor) -> float:
    # Negative CE scores; exact pairwise definition gives half credit for ties.
    if not len(member) or not len(nonmember):
        raise ValueError("Both MIA groups must be nonempty")
    difference = member[:, None] - nonmember[None, :]
    return float(((difference > 0).double() + 0.5 * (difference == 0).double()).mean())
