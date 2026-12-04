import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.import_results import discover, extract_checked, import_results
from scripts.share_results import sanitize


def fixture(root, stage="validation"):
    root.mkdir(parents=True)
    marker = "batch_status.json" if stage == "validation" else "public_status.json"
    (root / marker).write_text('{}')
    for dataset in ("cifar10", "svhn"):
        for seed in (21, 42):
            for scenario in ("S1", "S2"):
                job = root / f"{dataset}-{seed}-{scenario}"
                job.mkdir()
                (job / "metrics.csv").write_text("accuracy\n0.5\n")
                (job / "method_config.json").write_text(json.dumps({"evaluation": stage, "synthetic_smoke_only": False}))
    return root


class ResultPathTests(unittest.TestCase):
    def test_nested_export_imports_without_rewriting_measurements(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = fixture(base / "export" / "gpu-validation-v1" / "gpu-validation-v1")
            target = base / "canonical"
            self.assertEqual(discover(base / "export", "validation"), source)
            import_results(base / "export", "validation", target)
            self.assertEqual((source / "cifar10-21-S1/metrics.csv").read_bytes(), (target / "cifar10-21-S1/metrics.csv").read_bytes())
            with self.assertRaises(FileExistsError):
                import_results(base / "export", "validation", target)

    def test_ambiguous_result_roots_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            fixture(base / "one")
            fixture(base / "two")
            with self.assertRaises(ValueError):
                discover(base, "validation")

    def test_zip_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            archive = base / "unsafe.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("../escape.txt", "bad")
            with self.assertRaises(ValueError):
                extract_checked(archive, base / "extract")
            self.assertFalse((base / "escape.txt").exists())

    def test_shared_metadata_preserves_experiment_identity(self):
        original = {"hostname": "private-machine", "run": "C:\\Users\\someone\\project\\runs\\gpu-public-v1\\job",
                    "seed": 21, "dataset_sha256": "abc", "score": 0.75}
        result = sanitize(original)
        self.assertNotIn("hostname", result)
        self.assertEqual(result["run"], "runs/gpu-public-v1/job")
        self.assertEqual(result["dataset_sha256"], original["dataset_sha256"])
        self.assertEqual(result["score"], original["score"])
        self.assertIn("hostname", original)
