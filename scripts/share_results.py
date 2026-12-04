"""Publish portable evidence; retain full weights/predictions as release archives."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
STAGES = {"validation": "gpu-validation-v1", "public": "gpu-public-v1"}


def sanitize(value):
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items() if k not in ("hostname", "pid", "worker_pid")}
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    if isinstance(value, str):
        normalized = value.replace("\\", "/")
        for marker in ("/runs/", "/data/"):
            if marker in normalized and re.match(r"^[A-Za-z]:/", normalized):
                return marker.strip("/") + "/" + normalized.split(marker, 1)[1]
        if re.match(r"^[A-Za-z]:/", normalized) or normalized.startswith("/home/"):
            return "artifact:" + normalized.rsplit("/", 1)[-1]
        return value
    return value


def file_bytes(path):
    data = path.read_bytes()
    if path.suffix == ".json":
        data = (json.dumps(sanitize(json.loads(data.decode("utf-8"))), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    elif path.suffix == ".log":
        text = data.decode("utf-8", errors="replace")
        text = re.sub(r"[A-Za-z]:[\\/]Users[\\/][^\r\n\"']+", "<local-path>", text)
        data = text.encode("utf-8")
    return data


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def evidence(stage):
    source = ROOT / "runs" / STAGES[stage]
    destination = ROOT / "results" / stage
    if not source.is_dir():
        raise FileNotFoundError(source)
    manifest = []
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix not in (".csv", ".json", ".log"):
            continue
        relative = path.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        original = path.read_bytes()
        published = file_bytes(path)
        target.write_bytes(published)
        manifest.append({"file": target.relative_to(ROOT).as_posix(), "original_sha256": hashlib.sha256(original).hexdigest(),
                         "published_sha256": hashlib.sha256(published).hexdigest(), "bytes": len(published),
                         "metadata_normalized": original != published})
    (destination / "publication_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def portable_report(stage):
    from haft.analyze import make_html
    original = ROOT / "output" / ("analysis" if stage == "validation" else "public-analysis")
    output = ROOT / "reports" / stage
    output.mkdir(parents=True, exist_ok=True)
    report = json.loads((original / "analysis.json").read_text(encoding="utf-8"))
    raw_roots = {s: (ROOT / "runs" / name).resolve() for s, name in STAGES.items()}

    def portable_path(value):
        if not isinstance(value, str):
            return value
        p = Path(value)
        for s, root in raw_roots.items():
            if p.is_absolute() and p.is_relative_to(root):
                relative = p.relative_to(root)
                published = ROOT / "results" / s / relative
                return (Path("results") / s / relative).as_posix() if published.is_file() else (Path("runs") / STAGES[s] / relative).as_posix()
        if p.is_absolute() and p.is_relative_to(ROOT / "output"):
            return "reports/validation/analysis.json" if p.name == "analysis.json" and "public-analysis" not in p.parts else "reports/public/analysis.json"
        return value

    def transform(value):
        if isinstance(value, dict):
            return {k: transform(v) for k, v in value.items()}
        if isinstance(value, list):
            return [transform(v) for v in value]
        return portable_path(value)

    report = transform(report)
    for source in report["source_files"]:
        target = ROOT / source["file"]
        source["published"] = target.is_file() and source["file"].startswith(("results/", "reports/"))
        if source["published"]:
            source["original_sha256"] = source["sha256"]
            source["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
            source["bytes"] = target.stat().st_size
            source["href"] = "../../" + source["file"]
        else:
            source["release_artifact"] = "Download the matching raw-result release archive into runs/"
    (output / "analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for name in ("paired-effects.png", "paired-effects.svg"):
        shutil.copy2(original / name, output / name)
    make_html(report, output)


def release_archive(stage):
    source = ROOT / "runs" / STAGES[stage]
    output = ROOT / "output" / "release"
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{STAGES[stage]}-artifacts.zip"
    manifest = []
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            data = file_bytes(path)
            name = (Path(STAGES[stage]) / path.relative_to(source)).as_posix()
            archive.writestr(name, data)
            manifest.append({"file": name, "sha256": hashlib.sha256(data).hexdigest(),
                             "original_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": len(data)})
        archive.writestr(STAGES[stage] + "/release_manifest.json", json.dumps(manifest, indent=2))
    checksum = digest_file(target)
    target.with_suffix(".zip.sha256").write_text(f"{checksum}  {target.name}\n", encoding="ascii")
    print(f"Release archive: {target.name} ({target.stat().st_size:,} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", action="store_true")
    args = parser.parse_args()
    for stage in STAGES:
        evidence(stage)
    for stage in STAGES:
        portable_report(stage)
        if args.archives:
            release_archive(stage)


if __name__ == "__main__":
    main()
