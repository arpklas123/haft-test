"""Sequential, resumable validation matrix. Never selects settings using public test."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from contextlib import contextmanager


ROOT = Path(__file__).resolve().parent.parent


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_json(path, fallback=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return fallback


@contextmanager
def gpu_lock():
    """OS-held lock is released after crashes; file contents are not credentials."""
    path = ROOT / "runs" / ".gpu-worker.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if path.stat().st_size == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class Matrix:
    def __init__(self, output: Path, device="cuda", datasets=None, seeds=None, scenarios=None):
        self.output = output.resolve()
        self.device = device
        self.output.mkdir(parents=True, exist_ok=True)
        self.jobs = [{"id": f"{d}-{seed}-{s}", "dataset": d, "seed": seed, "scenario": s,
                      "status": "pending"}
                     for d in (datasets or ["cifar10", "svhn"])
                     for seed in (seeds or [21, 42]) for s in (scenarios or ["S1", "S2"])]
        self.state = {"status": "idle", "device": device, "pid": os.getpid(), "jobs": self.jobs,
                      "output": str(self.output),
                      "evaluation": "validation", "message": "Ready; public test and holdout remain untouched"}
        self.thread = None

    def save(self):
        self.state["updated"] = time.time()
        atomic_json(self.output / "batch_status.json", self.state)

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.thread = threading.Thread(target=self.work, name="haft-matrix", daemon=False)
        self.thread.start()

    def execute(self, args, logfile):
        with logfile.open("a", encoding="utf-8") as log:
            process = subprocess.Popen([sys.executable, "-u", "-m", "haft.run", *args],
                                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.state["worker_pid"] = process.pid
            self.save()
            return process.wait()

    def work(self):
        try:
            with gpu_lock():
                self._work_locked()
        except Exception as error:
            self.state.update(status="failed", message=f"GPU queue lock unavailable: {error}")
            self.save()

    def _work_locked(self):
        try:
            import torch
            if self.device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable: GPU jobs were not started")
            self.state.update(status="running", started=time.time())
            self.save()
            for job in self.jobs:
                run = self.output / job["id"]
                if (run / "summary.json").exists():
                    job["status"] = "completed"
                    self.save()
                    continue
                if run.exists():
                    # Preserve failed/incomplete work; explicit retry gets its own directory.
                    number = 1
                    while (self.output / f"{job['id']}-retry{number}").exists():
                        number += 1
                    run = self.output / f"{job['id']}-retry{number}"
                job.update(status="preparing", run=str(run), started=time.time())
                self.state["active"] = job["id"]
                self.save()
                data_dir = ROOT / "data" / f"{job['dataset']}-{job['seed']}"
                logfile = self.output / (job["id"] + ".log")
                if job["dataset"] != "synthetic" and not (data_dir / "dataset.npz").exists():
                    code = self.execute(["prepare", "--dataset", job["dataset"], "--seed", str(job["seed"]),
                                         "--output", str(data_dir)], logfile)
                    if code:
                        raise RuntimeError(f"Dataset preparation failed ({code}); see {logfile.name}")
                job["status"] = "running"
                self.save()
                command = ["run", "--dataset", job["dataset"], "--seed", str(job["seed"]),
                           "--scenario", job["scenario"], "--device", self.device, "--output", str(run),
                           "--config", str(ROOT / "configs" / "haft-v1.json")]
                if job["dataset"] != "synthetic":
                    command.extend(["--data", str(data_dir / "dataset.npz")])
                code = self.execute(command, logfile)
                if code or not (run / "summary.json").exists():
                    job["status"] = "failed"
                    raise RuntimeError(f"Experiment failed ({code}); see {logfile.name}")
                job.update(status="completed", completed=time.time())
                self.save()
            self.state.update(status="completed", active=None, message="Validation matrix completed")
            self.save()
        except Exception as error:
            for job in self.jobs:
                if job["status"] in ("preparing", "running"):
                    job["status"] = "failed"
            self.state.update(status="failed", message=str(error))
            self.save()

    def view(self):
        state = read_json(self.output / "batch_status.json", self.state)
        for job in state["jobs"]:
            path = Path(job.get("run", str(self.output / job["id"])))
            job["progress"] = read_json(path / "progress.json", {})
            job["summary"] = read_json(path / "summary.json", {})
            job["error"] = read_json(path / "error.json", {})
            logfile = self.output / (job["id"] + ".log")
            try:
                with logfile.open("rb") as f:
                    f.seek(max(0, logfile.stat().st_size - 5000))
                    job["log"] = f.read().decode("utf-8", errors="replace")
            except OSError:
                job["log"] = ""
        return state
