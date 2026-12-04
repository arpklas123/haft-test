"""Normalize nested result folders/ZIPs without editing experiment records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent.parent
MARKERS = {"validation": "batch_status.json", "public": "public_status.json"}


def discover(source: Path, stage: str) -> Path:
    candidates = [p.parent for p in source.rglob(MARKERS[stage])]
    valid = []
    for folder in candidates:
        metrics = list(folder.glob("*/metrics.csv"))
        if len(metrics) != 8:
            continue
        configs = [json.loads((p.parent / "method_config.json").read_text(encoding="utf-8")) for p in metrics]
        if all(c["evaluation"] == stage and not c["synthetic_smoke_only"] for c in configs):
            valid.append(folder)
    if len(valid) != 1:
        raise ValueError(f"Expected one complete {stage} result root, found {len(valid)}")
    return valid[0]


def extract_checked(source: Path, destination: Path) -> None:
    with zipfile.ZipFile(source) as archive:
        for entry in archive.infolist():
            name = PurePosixPath(entry.filename.replace("\\", "/"))
            if name.is_absolute() or ".." in name.parts or any(":" in p for p in name.parts):
                raise ValueError(f"Unsafe archive path: {entry.filename}")
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Archive symlinks are not supported")
            if not (destination / str(name)).resolve().is_relative_to(destination.resolve()):
                raise ValueError("Archive entry escapes destination")
        archive.extractall(destination)


def import_results(source: Path, stage: str, destination: Path, move=False) -> Path:
    source, destination = source.resolve(), destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Destination already exists; preserved unchanged: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        with tempfile.TemporaryDirectory(prefix="haft-import-") as temp:
            extracted = Path(temp)
            extract_checked(source, extracted)
            folder = discover(extracted, stage)
            shutil.copytree(folder, destination)
    else:
        folder = discover(source, stage).resolve()
        if destination.is_relative_to(folder):
            raise ValueError("Destination must not be inside the source result folder")
        if move:
            # Refuse a recursive move outside this checkout, including on Windows.
            if not folder.is_relative_to(ROOT.resolve()) or not destination.is_relative_to(ROOT.resolve()):
                raise ValueError("--move is limited to source and destination inside this checkout")
            shutil.move(str(folder), str(destination))
        else:
            shutil.copytree(folder, destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--stage", choices=MARKERS, required=True)
    parser.add_argument("--move", action="store_true", help="Move a local result root inside this checkout")
    args = parser.parse_args()
    destination = ROOT / "runs" / ("gpu-validation-v1" if args.stage == "validation" else "gpu-public-v1")
    print(import_results(args.source, args.stage, destination, args.move))


if __name__ == "__main__":
    main()
