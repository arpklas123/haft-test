from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import traceback
import platform
import time
from dataclasses import asdict
from pathlib import Path

# Must precede the first CUDA context for deterministic CUDA BLAS.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from .core import (CNN, HAFTConfig, MemoryBank, episode_batches, exposure, haft_policy,
                   membership_auc, predict, random_batches, restore, scores, seed_all, sync, train)
from .data import balanced_indices, image_tensor, prepare, synthetic


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def experiment(args: argparse.Namespace) -> dict:
    config_path = Path(args.config)
    settings = json.loads(config_path.read_text(encoding="utf-8"))
    config = HAFTConfig(**settings["haft"])
    if args.evaluation == "public":
        if not args.lock:
            raise ValueError("Public evaluation requires --lock from the freeze command")
        lock = json.loads(Path(args.lock).read_text(encoding="utf-8"))
        if lock != provenance(config_path):
            raise ValueError("Configuration or implementation changed after freeze")
    if args.output.exists():
        raise ValueError("Output directory already exists; use a new experiment ID")
    if args.dataset != "synthetic" and args.data is None:
        raise ValueError("Use prepare first, then supply --data DIRECTORY/dataset.npz")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; no silent CPU fallback")
    seed_all(args.seed)
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True)
    def notify(phase, step=0, total=0, detail=None):
        temporary = args.output / "progress.tmp"
        write_json(temporary, {"status": "running", "phase": phase, "step": step,
                              "total": total, "detail": detail, "updated": time.time()})
        temporary.replace(args.output / "progress.json")

    def callback(phase):
        def update(step, total, detail):
            if step == 1 or step % 10 == 0 or step == total:
                notify(phase, step, total, detail)
        return update

    notify("Loading dataset")
    smoke = args.dataset == "synthetic"
    if smoke:
        data = synthetic(args.seed)
        batch_size, episode_size, repeats, core_steps, epochs = 5, 20, 1, 8, 1
        config = HAFTConfig(**{**asdict(config), "steps": 3, "tau": 4.0})
        memory_per_class = 3
    else:
        assert args.data is not None
        manifest_path = args.data.parent / "dataset_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["dataset"] != args.dataset or manifest["seed"] != args.seed:
            raise ValueError("Prepared dataset name/seed does not match experiment")
        if digest(args.data) != manifest["sha256"][args.data.name]:
            raise ValueError("Dataset hash mismatch")
        with np.load(args.data, allow_pickle=False) as arrays:
            # Validation runs do not load public labels or images.
            keys = ["train", "validation"] + (["public"] if args.evaluation == "public" else [])
            data = {f"{key}_{kind}": (image_tensor(arrays[f"{key}_{kind}"]) if kind == "x"
                    else torch.from_numpy(arrays[f"{key}_{kind}"].copy()).long())
                    for key in keys for kind in ("x", "y")}
        batch_size, episode_size, repeats, core_steps, epochs = 50, 500, 4, 160, 5
        memory_per_class = 100
        if len(data["train_y"]) != 10000 or len(data["validation_y"]) != 2000:
            raise ValueError("Unexpected official split sizes")
    x, y = data["train_x"], data["train_y"]
    rng = np.random.default_rng(args.seed)
    if args.scenario == "S1":
        forget = balanced_indices(y.numpy(), episode_size // 10, rng)
    else:
        forget = rng.choice(np.flatnonzero(y.numpy() == 3), episode_size, replace=False)
    base = np.setdiff1d(np.arange(len(y)), forget)
    assert len(set(base) & set(forget)) == 0 and len(base) + len(forget) == len(y)
    base_schedule = [batch for epoch in range(epochs) for batch in
                     random_batches(base, int(np.ceil(len(base) / batch_size)), batch_size,
                                    args.seed + 100 + epoch)]
    # Exactly one pass per epoch, with a partial final batch if necessary.
    for epoch in range(epochs):
        last = (epoch + 1) * int(np.ceil(len(base) / batch_size)) - 1
        remainder = len(base) % batch_size
        if remainder:
            base_schedule[last] = base_schedule[last][:remainder]
    e = episode_batches(forget, repeats, batch_size, args.seed + 200)
    bcore = random_batches(base, core_steps, batch_size, args.seed + 300)
    bfill = random_batches(base, len(e), batch_size, args.seed + 400)
    ft = random_batches(base, config.steps, batch_size, args.seed + 500)
    schedules = {"early": e + bcore, "late": bcore + e,
                 "reference_early": bfill + bcore, "reference_late": bcore + bfill}
    total = len(e) + core_steps
    capture = {0, len(e), total // 2, core_steps, total}
    write_json(args.output / "batch_schedule.json", {**schedules, "base": base_schedule, "fine_tuning": ft})
    write_csv(args.output / "forget_requests.csv", [{"row": int(i), "label": int(y[i])} for i in forget])
    write_json(args.output / "method_config.json", {
        "dataset": args.dataset, "scenario": args.scenario, "seed": args.seed,
        "evaluation": args.evaluation, "synthetic_smoke_only": smoke, "settings": settings,
        "effective_haft": asdict(config), "frozen_provenance": provenance(config_path),
        "dataset_sha256": None if smoke else digest(args.data),
        "no_history_is_identical_to_M2": True,
    })
    write_json(args.output / "environment.json", {
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "threads": args.threads, "deterministic_algorithms": True,
    })
    channels = int(settings.get("cnn_channels", 32))
    if channels < 1:
        raise ValueError("cnn_channels must be positive")
    initial = CNN(channels).to(device)
    opt = torch.optim.Adam(initial.parameters(), lr=0.001)
    base_history, _, base_seconds = train(initial, opt, x, y, base_schedule, device,
                                         on_step=callback("Base training"))
    torch.save(initial.state_dict(), args.output / "base_model.pt")
    print(f"Base trained in {base_seconds:.3f}s", flush=True)
    memory_ids = balanced_indices(y.numpy(), memory_per_class, np.random.default_rng(args.seed + 600), set(forget))
    bank_ids = np.concatenate([memory_ids, forget])
    sync(device)
    started = time.perf_counter()
    notify("Building Memory Bank")
    _, fixed_features = predict(initial, x, device)
    bank = MemoryBank(bank_ids, y[bank_ids], fixed_features[bank_ids])
    deleted_bank = bank.delete(forget)
    memory_build_seconds = time.perf_counter() - started
    assert len(deleted_bank.ids) == 10 * memory_per_class
    torch.save({"ids": bank.ids, "labels": bank.labels, "features": bank.features}, args.output / "memory_bank.pt")
    eval_name = "validation" if args.evaluation == "validation" else "public"
    eval_x, eval_y = data[eval_name + "_x"], data[eval_name + "_y"]
    eval_ids = np.arange(len(eval_y)) + len(y)
    _, eval_features = predict(initial, eval_x, device)
    all_query_features = torch.cat([fixed_features, eval_features])
    all_query_ids = np.concatenate([np.arange(len(y)), eval_ids])
    sync(device)
    started = time.perf_counter()
    knn_original = bank.probabilities(all_query_ids, all_query_features)
    knn_deleted = deleted_bank.probabilities(all_query_ids, all_query_features)
    memory_query_seconds = time.perf_counter() - started
    partitions = {"forget": forget, "retain": base, eval_name: np.arange(len(eval_y)) + len(y)}
    all_labels = torch.cat([y, eval_y])
    histories, metric_rows, exposure_rows, checkpoint_rows, summaries = [], [], [], [], {}
    for timing in ("early", "late"):
        history = exposure(schedules[timing], forget)
        assert all(row["count"] == repeats for row in history.values())
        assert all(row["count"] == 0 for row in exposure(schedules["reference_" + timing], forget).values())
        exposure_rows.extend({"timing": timing, "row": i, **row} for i, row in history.items())
        checkpoints, models, seconds, updates = {}, {}, {}, {}
        for name, schedule in [("M0", schedules[timing]), ("reference", schedules["reference_" + timing])]:
            model = copy.deepcopy(initial)
            opt = torch.optim.Adam(model.parameters(), lr=0.0003)
            log, cp, duration = train(model, opt, x, y, schedule, device, capture,
                                      on_step=callback(f"{timing}: {name}"))
            models[name], seconds[name], updates[name] = model, duration, len(schedule)
            checkpoints[name] = cp
            histories.extend({"timing": timing, "method": name, **row} for row in log)
            for step, state in cp.items():
                filename = f"{timing}_{name}_step{step}.pt"
                torch.save(state, args.output / filename)
                checkpoint_rows.append({"timing": timing, "method": name, "step": step,
                                        "file": filename, "bytes": (args.output / filename).stat().st_size})
        original_training_seconds = seconds["M0"]
        reference_training_seconds = seconds["reference"]
        # M0 is the already-trained input to a deletion request: zero deletion updates.
        seconds["M0"], updates["M0"] = 0.0, 0
        models["M1"] = copy.deepcopy(models["M0"])
        started = time.perf_counter()
        _ = bank.delete(forget)
        seconds["M1"], updates["M1"] = time.perf_counter() - started, 0
        policy_started = time.perf_counter()
        policies = {"M2": {"lr": config.base_lr}, "M4_HAFT": haft_policy(history, total, config),
                    "HAFT_no_history": haft_policy({}, total, config, use_history=False)}
        policy_seconds = time.perf_counter() - policy_started
        for name, policy in policies.items():
            model = copy.deepcopy(models["M0"])
            opt = torch.optim.Adam(model.parameters(), lr=policy["lr"])
            log, _, duration = train(model, opt, x, y, ft, device,
                                      on_step=callback(f"{timing}: {name}"))
            models[name], seconds[name], updates[name] = model, duration + seconds["M1"], len(ft)
            histories.extend({"timing": timing, "method": name, **row} for row in log)
        # Required matched continuation of the reference for M2.
        ref_ft = copy.deepcopy(models["reference"])
        opt = torch.optim.Adam(ref_ft.parameters(), lr=config.base_lr)
        _, _, seconds["reference_ft"] = train(ref_ft, opt, x, y, ft, device,
                                               on_step=callback(f"{timing}: reference FT"))
        models["reference_ft"], updates["reference_ft"] = ref_ft, len(ft)
        rollback = copy.deepcopy(initial)
        opt = torch.optim.Adam(rollback.parameters(), lr=0.0003)
        rollback_step = 0 if timing == "early" else core_steps
        sync(device)
        started = time.perf_counter()
        restore(rollback, opt, checkpoints["M0"][rollback_step])
        replay = bfill + bcore if timing == "early" else bfill
        log, _, _ = train(rollback, opt, x, y, replay, device, offset=rollback_step,
                           on_step=callback(f"{timing}: M3 replay"))
        sync(device)
        seconds["M3"], updates["M3"], models["M3"] = time.perf_counter() - started + seconds["M1"], len(replay), rollback
        histories.extend({"timing": timing, "method": "M3", **row} for row in log)
        evaluation_started = time.perf_counter()
        probs = {}
        for name, model in models.items():
            notify(f"{timing}: evaluating {name}")
            p = torch.cat([predict(model, x, device)[0], predict(model, eval_x, device)[0]])
            mem = knn_original if name == "M0" else knn_deleted
            probs[name] = {"cnn": p, "knn": mem, "combined": 0.8 * p + 0.2 * mem}
            torch.save(model.state_dict(), args.output / f"{timing}_{name}_model.pt")
        max_error = float((probs["M3"]["cnn"] - probs["reference"]["cnn"]).abs().max())
        if max_error > 1e-6:
            raise AssertionError(f"Rollback does not reproduce reference: {max_error}")
        assert all(torch.equal(a, b) for a, b in zip(models["M0"].parameters(), models["M1"].parameters()))
        assert torch.equal(probs["M2"]["cnn"], probs["HAFT_no_history"]["cnn"])
        # Match class distributions once; S2 uses a fixed 200-member subset in official runs.
        mia_rng = np.random.default_rng(args.seed + 700)
        member_ids, nonmember_ids = [], []
        for c in range(10):
            members = forget[y[forget].numpy() == c]
            candidates = np.flatnonzero(eval_y.numpy() == c) + len(y)
            count = min(len(members), len(candidates), 200 if args.scenario == "S2" else len(members))
            member_ids.extend(mia_rng.choice(members, count, replace=False).tolist())
            nonmember_ids.extend(mia_rng.choice(candidates, count, replace=False).tolist())
        write_json(args.output / f"{timing}_mia_ids.json", {"member": member_ids, "nonmember": nonmember_ids,
                    "nonmember_split": eval_name, "validation_proxy": args.evaluation == "validation"})
        saved = {"query_ids": all_query_ids, "labels": all_labels.numpy()}
        for name, modes in probs.items():
            for mode, p in modes.items():
                saved[f"{name}__{mode}"] = p.numpy()
                for partition, indices in partitions.items():
                    row = scores(p[indices], all_labels[indices], probs["reference"][mode][indices])
                    before = scores(probs["M0"][mode][indices], all_labels[indices],
                                    probs["reference"][mode][indices])["gap"]
                    row.update({"timing": timing, "method": name, "prediction": mode,
                                "partition": partition, "gap_reduction": before - row["gap"],
                                "class_accuracy": json.dumps(row["class_accuracy"]),
                                "updates": updates[name], "seconds": seconds[name]})
                    metric_rows.append(row)
                loss_scores = p[torch.arange(len(p)), all_labels].clamp_min(1e-12).log()
                auc = membership_auc(loss_scores[member_ids], loss_scores[nonmember_ids])
                summaries[f"{timing}/{name}/{mode}"] = {"mia_auc": auc,
                    "forget_gap": scores(p[forget], y[forget], probs["reference"][mode][forget])["gap"],
                    "eval_accuracy": scores(p[partitions[eval_name]], eval_y,
                                            probs["reference"][mode][partitions[eval_name]])["accuracy"]}
        np.savez_compressed(args.output / f"{timing}_predictions.npz", **saved)
        # Checkpoint metrics are validation-only, including in final runs.
        for step, state in checkpoints["M0"].items():
            intermediate = copy.deepcopy(initial)
            intermediate.load_state_dict(state["model"])
            ref_intermediate = copy.deepcopy(initial)
            ref_intermediate.load_state_dict(checkpoints["reference"][step]["model"])
            p = predict(intermediate, data["validation_x"], device)[0]
            rp = predict(ref_intermediate, data["validation_x"], device)[0]
            saved_score = scores(p, data["validation_y"], rp)
            write_json(args.output / f"{timing}_step{step}_validation.json", saved_score)
        write_json(args.output / f"{timing}_policies.json", policies)
        write_json(args.output / f"{timing}_checks.json", {"rollback_max_probability_error": max_error,
                    "episode_exposures_per_sample": repeats, "memory_remaining": len(deleted_bank.ids),
                    "M1_cnn_unchanged": True, "no_history_matches_M2": True,
                    "original_additional_training_seconds": original_training_seconds,
                    "reference_training_seconds": reference_training_seconds,
                    "policy_computation_seconds_both_variants": policy_seconds,
                    "evaluation_seconds": time.perf_counter() - evaluation_started,
                    "M2_gap_to_continued_reference": scores(probs["M2"]["cnn"][forget], y[forget],
                                                           probs["reference_ft"]["cnn"][forget])["gap"]})
        print(f"{timing}: rollback error {max_error:.3g}, HAFT lr {policies['M4_HAFT']['lr']:.6g}", flush=True)
    write_csv(args.output / "training_history.csv", [{"timing": "base", "method": "base", **r} for r in base_history] + histories)
    write_csv(args.output / "exposure_log.csv", exposure_rows)
    write_csv(args.output / "checkpoint_manifest.csv", checkpoint_rows)
    write_csv(args.output / "metrics.csv", metric_rows)
    write_json(args.output / "summary.json", {"synthetic_smoke_only": smoke, "results": summaries,
        "base_seconds": base_seconds, "memory_build_seconds": memory_build_seconds,
        "memory_query_seconds": memory_query_seconds,
        "checkpoint_bytes": sum(row["bytes"] for row in checkpoint_rows)})
    write_json(args.output / "progress.json", {"status": "completed", "phase": "Completed",
                "step": 1, "total": 1, "updated": time.time()})
    return summaries


def provenance(config_path: Path) -> dict:
    return {"config_sha256": digest(config_path), "implementation_sha256": {
        name: digest(Path(__file__).parent / name) for name in ("core.py", "data.py", "run.py")}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimental HAFT-v1; defaults are not validated findings")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--dataset", choices=["cifar10", "svhn"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=[21, 42], required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--config", default="configs/haft-v1.json")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--dataset", choices=["synthetic", "cifar10", "svhn"], default="synthetic")
    p.add_argument("--data", type=Path)
    p.add_argument("--scenario", choices=["S1", "S2"], default="S1")
    p.add_argument("--seed", type=int, choices=[21, 42], default=21)
    p.add_argument("--config", default="configs/haft-v1.json")
    p.add_argument("--evaluation", choices=["validation", "public"], default="validation")
    p.add_argument("--lock", type=Path)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.dataset, args.output, args.seed)
    elif args.command == "freeze":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, provenance(Path(args.config)))
    else:
        try:
            experiment(args)
        except Exception:
            # An existing completed run is never overwritten by a failed restart.
            if args.output.exists() and not (args.output / "summary.json").exists():
                write_json(args.output / "error.json", {"error": traceback.format_exc()})
            raise


if __name__ == "__main__":
    main()
