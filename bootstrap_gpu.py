"""One manual launch on dnslab-hce; installs into this project's venv only."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request
import venv
import webbrowser


ROOT = Path(__file__).resolve().parent


def run(command):
    print("Running:", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=ROOT, check=True)


def main():
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise RuntimeError(f"Selected Python {sys.version.split()[0]} at {sys.executable}; "
                           "please use Python 3.11, 3.12 or 3.13 for the pinned PyTorch environment")
    report = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True)
    (ROOT / "gpu_preflight.txt").write_text(report.stdout, encoding="utf-8")
    print(report.stdout, flush=True)
    environment = ROOT / ".gpu-venv"
    if not (environment / "Scripts" / "python.exe").exists():
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(environment)
    python = environment / "Scripts" / "python.exe"
    run([python, "-m", "pip", "install", "Flask==3.1.3", "numpy==2.2.4", "scipy>=1.15,<2"])
    probe = subprocess.run([python, "-c", "import torch,torchvision; assert torch.__version__.split('+')[0]=='2.8.0'; assert torchvision.__version__.split('+')[0]=='0.23.0'; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"], cwd=ROOT)
    if probe.returncode:
        # Official PyTorch 2.8 Windows CUDA wheel pair; no global installation changed.
        run([python, "-m", "pip", "install", "torch==2.8.0", "torchvision==0.23.0",
             "--index-url", "https://download.pytorch.org/whl/cu128", "--upgrade"])
    run([python, "-c", "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable; no CPU fallback'; a=torch.ones((8,8),device='cuda'); print('GPU:',torch.cuda.get_device_name(0),'VRAM GiB:',torch.cuda.get_device_properties(0).total_memory/2**30,'compute:',float((a@a).sum()))"])
    run([python, "-m", "unittest", "discover", "-s", "tests", "-v"])
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    output = runs / "gpu-validation-v1"
    url = "http://127.0.0.1:8765"
    try:
        with urllib.request.urlopen(url + "/api/state", timeout=2) as response:
            state = json.load(response)
        if state.get("output") != str(output.resolve()):
            raise RuntimeError("Port 8765 is already used by another dashboard")
        print("Existing dashboard found. No duplicate GPU queue started.")
        webbrowser.open(url)
        return
    except urllib.error.URLError:
        pass
    with (runs / "dashboard.log").open("a", encoding="utf-8") as logfile:
        process = subprocess.Popen([str(python), "-u", "-m", "haft.dashboard", "--auto-run", "--device", "cuda",
                                   "--output", str(output)], cwd=ROOT,
                                   stdin=subprocess.DEVNULL, stdout=logfile, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) |
                                                 getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    (runs / "dashboard.pid").write_text(str(process.pid), encoding="ascii")
    for _ in range(45):
        if process.poll() is not None:
            raise RuntimeError("Dashboard exited; inspect runs/dashboard.log")
        try:
            with urllib.request.urlopen(url + "/api/state", timeout=2) as response:
                json.load(response)
            webbrowser.open(url)
            print("Dashboard:", url, "PID:", process.pid)
            print("M0-M4 validation matrix is starting. This launcher can now close.")
            return
        except urllib.error.URLError:
            time.sleep(1)
    raise RuntimeError("Dashboard startup timed out; inspect runs/dashboard.log")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        error = traceback.format_exc()
        (ROOT / "bootstrap_error.txt").write_text(error, encoding="utf-8")
        print(error)
        sys.exit(1)
