from __future__ import annotations

import argparse
import csv
from pathlib import Path
import socket
import subprocess
import threading
import webbrowser

from flask import Flask, jsonify, send_file

from .batch import Matrix, ROOT


def create_app(matrix: Matrix):
    app = Flask(__name__)

    @app.get("/")
    def index():
        return send_file(ROOT / "web" / "index.html")

    @app.get("/api/state")
    def state():
        result = matrix.view()
        result["hostname"] = socket.gethostname()
        result["gpu"] = gpu_info()
        response = jsonify(result)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/metrics/<job_id>")
    def metrics(job_id):
        jobs = {j["id"]: j for j in matrix.view()["jobs"]}
        if job_id not in jobs:
            return jsonify(error="Unknown job"), 404
        job = jobs[job_id]
        path = Path(job.get("run", str(matrix.output / job_id))) / "metrics.csv"
        try:
            with path.open(encoding="utf-8", newline="") as f:
                return jsonify(list(csv.DictReader(f)))
        except OSError:
            return jsonify([])

    return app


def gpu_info():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                 timeout=3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return result.stdout.strip() if result.returncode == 0 else "GPU status unavailable"
    except (OSError, subprocess.TimeoutExpired):
        return "NVIDIA GPU status unavailable on this host"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "gpu-validation-v1")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--auto-run", action="store_true")
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    matrix = Matrix(args.output, args.device, datasets=["synthetic"] if args.smoke else None,
                    seeds=[21] if args.smoke else None, scenarios=["S1"] if args.smoke else None)
    app = create_app(matrix)
    if args.auto_run:
        matrix.start()
    if args.open:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()
    print(f"HAFT dashboard http://127.0.0.1:{args.port}", flush=True)
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
