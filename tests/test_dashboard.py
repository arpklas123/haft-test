import json
from pathlib import Path
import tempfile
import unittest

from haft.batch import Matrix, atomic_json
from haft.dashboard import create_app


class DashboardTests(unittest.TestCase):
    def test_dashboard_reports_real_persisted_status(self):
        with tempfile.TemporaryDirectory() as directory:
            matrix = Matrix(Path(directory), "cpu", ["synthetic"], [21], ["S1"])
            matrix.save()
            run = Path(directory) / "synthetic-21-S1"
            atomic_json(run / "progress.json", {"phase": "early: M4_HAFT", "step": 20, "total": 50})
            with create_app(matrix).test_client() as client:
                response = client.get("/")
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"HAFT Experiment Control", response.data)
                response.close()
                # GPU probe is not necessary to verify file-backed state.
                import unittest.mock
                with unittest.mock.patch("haft.dashboard.gpu_info", return_value="test GPU"):
                    state = client.get("/api/state").json
                self.assertEqual(state["jobs"][0]["progress"]["step"], 20)
                self.assertEqual(state["gpu"], "test GPU")
                self.assertEqual(client.get("/api/metrics/unknown").status_code, 404)
                self.assertEqual(client.post("/api/start").status_code, 404)

    def test_completed_jobs_are_resumed_without_rerunning(self):
        with tempfile.TemporaryDirectory() as directory:
            matrix = Matrix(Path(directory), "cpu", ["synthetic"], [21], ["S1"])
            atomic_json(Path(directory) / "synthetic-21-S1" / "summary.json", {"synthetic_smoke_only": True})
            import unittest.mock
            with unittest.mock.patch.object(matrix, "execute", side_effect=AssertionError("Must not rerun")):
                matrix._work_locked()
            state = json.loads((Path(directory) / "batch_status.json").read_text())
            self.assertEqual(state["status"], "completed")
            self.assertEqual(state["jobs"][0]["status"], "completed")
