from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock

from task_manager import ModelTaskManager


TEST_ROOT = Path(__file__).resolve().parent


class FakeService:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root

    def run_task(self, *, data_dir: Path, task_spec: dict, run_name: str, progress_callback=None):
        return self.output_root, {"status": "succeeded"}


class FailingService:
    def run_task(self, *, data_dir: Path, task_spec: dict, run_name: str, progress_callback=None):
        raise RuntimeError("inference failed")


class ModelTaskManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_completes_and_persists_task(self) -> None:
        manager = ModelTaskManager({"precipitation_nowcasting": FakeService(TEST_ROOT)}, TEST_ROOT)
        manager._save = Mock()
        await manager.start()
        try:
            await manager.submit(
                run_id="run_test",
                model_id="precipitation_nowcasting",
                input_dir=TEST_ROOT,
                task_spec={"start_timestamp": "20250601131200"},
                input_files=["frame.nc"],
            )
            await manager._queue.join()
            record = manager.get("run_test")
            self.assertEqual("succeeded", record["status"])
            self.assertEqual(100, record["progress"])
            self.assertGreaterEqual(manager._save.call_count, 3)
        finally:
            await manager.stop()

    async def test_queued_task_can_be_cancelled(self) -> None:
        manager = ModelTaskManager({"precipitation_nowcasting": FakeService(TEST_ROOT)}, TEST_ROOT)
        manager._save = Mock()
        await manager.submit(
            run_id="run_cancel",
            model_id="precipitation_nowcasting",
            input_dir=TEST_ROOT,
            task_spec={"start_timestamp": "20250601131200"},
            input_files=["frame.nc"],
        )
        record = manager.cancel("run_cancel")
        self.assertEqual("cancelled", record["status"])
        self.assertEqual(100, record["progress"])

    async def test_worker_reports_retryable_failure_stage(self) -> None:
        manager = ModelTaskManager({"precipitation_nowcasting": FailingService()}, TEST_ROOT)
        manager._save = Mock()
        await manager.start()
        try:
            await manager.submit(
                run_id="run_failure",
                model_id="precipitation_nowcasting",
                input_dir=TEST_ROOT,
                task_spec={"run_mode": "forecast"},
                input_files=["frame.nc"],
            )
            await manager._queue.join()
            record = manager.get("run_failure")
            self.assertEqual("failed", record["status"])
            self.assertEqual("model_execution", record["error_stage"])
            self.assertIn("inference failed", record["error"])
        finally:
            await manager.stop()




class ActivityCountTests(unittest.TestCase):
    def test_pending_and_running_activity_is_visible_without_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            manager=ModelTaskManager({},Path(directory))
            manager._tasks={str(i):{'status':state} for i,state in enumerate(['queued','running','cancelling','succeeded','failed','cancelled'])}
            before=json.dumps(manager._tasks,sort_keys=True)
            self.assertEqual(manager.active_task_count,3)
            self.assertEqual(json.dumps(manager._tasks,sort_keys=True),before)

if __name__ == "__main__":
    unittest.main()
