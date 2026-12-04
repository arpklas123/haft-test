"""Freeze the already-validated v1 engine, then run all eight public-test jobs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(root):
    return {"config_sha256": digest(root / "configs" / "haft-v1.json"),
            "implementation_sha256": {n: digest(root / "haft" / n) for n in ("core.py", "data.py", "run.py")}}


def plan(root, validation):
    frozen = provenance(root)
    jobs = []
    for dataset in ("cifar10", "svhn"):
        for seed in (21, 42):
            for scenario in ("S1", "S2"):
                name = f"{dataset}-{seed}-{scenario}"
                folder = validation / name
                config = read(folder / "method_config.json")
                summary = read(folder / "summary.json")
                if (config["dataset"], config["seed"], config["scenario"], config["evaluation"]) != (dataset, seed, scenario, "validation"):
                    raise RuntimeError(f"Unexpected validation configuration: {name}")
                if summary["synthetic_smoke_only"] or config["frozen_provenance"] != frozen:
                    raise RuntimeError(f"Code/configuration changed since validation: {name}. No public test was started.")
                jobs.append({"id": name, "dataset": dataset, "seed": seed,
                             "scenario": scenario, "status": "pending"})
    return frozen, jobs


def verify_same_models(validation_folder, public_folder):
    import torch
    methods = ("M0", "M1", "M2", "M3", "M4_HAFT", "HAFT_no_history", "reference", "reference_ft")
    count = 0
    for timing in ("early", "late"):
        for method in methods:
            name = f"{timing}_{method}_model.pt"
            a = torch.load(validation_folder / name, map_location="cpu", weights_only=True)
            b = torch.load(public_folder / name, map_location="cpu", weights_only=True)
            if a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a):
                raise RuntimeError(f"Public rerun model differs from frozen validation model: {name}")
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--check", action="store_true", help="Check v1 provenance and the eight-job plan, without training")
    args = parser.parse_args()
    root = args.project.resolve()
    validation = args.validation or root / "runs" / "gpu-validation-v1"
    frozen, jobs = plan(root, validation)
    print("Validated v1 configuration found. Eight public-test jobs planned.", flush=True)
    if args.check:
        print(json.dumps({"frozen": frozen, "jobs": jobs}, indent=2))
        return
    for dataset in ("cifar10", "svhn"):
        for seed in (21, 42):
            if not (root / "data" / f"{dataset}-{seed}" / "dataset.npz").is_file():
                raise RuntimeError("Prepared data missing; no public evaluation was started")
    subprocess.run([sys.executable, "-c", "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'"], check=True)
    # Use the existing OS-held GPU queue lock, without changing the frozen engine.
    sys.path.insert(0, str(root))
    from haft.batch import gpu_lock
    output = root / "runs" / "gpu-public-v1"
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "frozen.json"
    if lock.exists():
        if read(lock) != frozen:
            raise RuntimeError("Existing public-test lock differs. Do not overwrite or retune using test results.")
    else:
        save(lock, frozen)
    status = {"status": "running", "stage": "public", "started": time.time(), "jobs": jobs,
              "message": "Fixed v1 settings; no test-based tuning"}
    with gpu_lock():
        try:
            save(output / "public_status.json", status)
            for number, job in enumerate(jobs, 1):
                destination = output / job["id"]
                if (destination / "summary.json").exists():
                    config = read(destination / "method_config.json")
                    if config["frozen_provenance"] != frozen or config["evaluation"] != "public":
                        raise RuntimeError("Existing result has a different protocol")
                    verified = verify_same_models(validation / job["id"], destination)
                    job.update(status="completed", models_identical=verified)
                    print(f"[{number}/8] {job['id']}: already complete and verified", flush=True)
                    save(output / "public_status.json", status)
                    continue
                if destination.exists():
                    raise RuntimeError(f"Incomplete result preserved at {destination}; inspect its error log before retry")
                job.update(status="running", started=time.time())
                status["active"] = job["id"]
                save(output / "public_status.json", status)
                command = [sys.executable, "-u", "-m", "haft.run", "run", "--dataset", job["dataset"],
                    "--seed", str(job["seed"]), "--scenario", job["scenario"], "--device", "cuda",
                    "--data", str(root / "data" / f"{job['dataset']}-{job['seed']}" / "dataset.npz"),
                    "--config", str(root / "configs" / "haft-v1.json"), "--evaluation", "public",
                    "--lock", str(lock), "--output", str(destination)]
                print(f"[{number}/8] PUBLIC TEST: {job['id']}", flush=True)
                with (output / f"{job['id']}.log").open("w", encoding="utf-8") as logfile:
                    process = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                               encoding="utf-8", errors="replace", bufsize=1)
                    assert process.stdout is not None
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        logfile.write(line)
                        logfile.flush()
                    if process.wait():
                        raise RuntimeError(f"Public test failed: {job['id']}; see its log")
                verified = verify_same_models(validation / job["id"], destination)
                save(destination / "public_model_identity.json", {"models_identical_to_validation": verified,
                    "comparison": "Every saved parameter tensor exactly equal", "frozen": frozen})
                job.update(status="completed", completed=time.time(), models_identical=verified)
                print(f"[{number}/8] completed; {verified} model states identical to validation", flush=True)
                save(output / "public_status.json", status)
            status.update(status="completed", completed=time.time(), active=None)
            save(output / "public_status.json", status)
            print("ALL 8 PUBLIC-TEST JOBS COMPLETE", flush=True)
            print("Results:", output, flush=True)
            print("The original dashboard still displays Validation. Public results are in the new folder.")
        except Exception:
            status.update(status="failed", error=traceback.format_exc())
            save(output / "public_status.json", status)
            raise


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
