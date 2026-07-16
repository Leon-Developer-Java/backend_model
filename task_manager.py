"""Small persistent single-GPU task queue for backend_model."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskNotFoundError(KeyError):
    pass


class ModelTaskManager:
    def __init__(self, services: dict[str, Any], data_root: Path) -> None:
        self.services = services
        self.data_root = Path(data_root).resolve()
        self.data_root.mkdir(parents=True, exist_ok=True)
        self._tasks: dict[str, dict[str, Any]] = {}
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self._load_existing_tasks()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._worker_loop(), name="model-gpu-worker")

    async def stop(self) -> None:
        if self._worker is None:
            return
        self._worker.cancel()
        try:
            await self._worker
        except asyncio.CancelledError:
            pass
        self._worker = None

    def _task_dir(self, run_id: str) -> Path:
        return self.data_root / run_id

    def _task_file(self, run_id: str) -> Path:
        return self._task_dir(run_id) / "task.json"

    def _save(self, record: dict[str, Any]) -> None:
        target = self._task_file(record["run_id"])
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(target)

    def _load_existing_tasks(self) -> None:
        for path in self.data_root.glob("*/task.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if record.get("status") in {"queued", "running", "cancelling"}:
                record["status"] = "failed"
                record["progress"] = 100
                record["finished_at"] = utc_now()
                record["error"] = "服务重启中断了尚未完成的任务，请重新提交。"
                self._save(record)
            if record.get("run_id"):
                self._tasks[record["run_id"]] = record

    async def submit(
        self,
        *,
        run_id: str,
        model_id: str,
        input_dir: Path,
        task_spec: dict[str, Any],
        input_files: list[str],
    ) -> dict[str, Any]:
        record = {
            "run_id": run_id,
            "model_id": model_id,
            "status": "queued",
            "progress": 0,
            "submitted_at": utc_now(),
            "started_at": None,
            "finished_at": None,
            "task_spec": task_spec,
            "input_dir": str(Path(input_dir).resolve()),
            "input_files": input_files,
            "result_dir": None,
            "error": None,
            "cancel_requested": False,
        }
        self._tasks[run_id] = record
        self._save(record)
        await self._queue.put(run_id)
        return self.public_record(record)

    def get(self, run_id: str) -> dict[str, Any]:
        record = self._tasks.get(run_id)
        if record is None:
            raise TaskNotFoundError(run_id)
        return self.public_record(record)

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        records = sorted(
            self._tasks.values(),
            key=lambda item: item.get("submitted_at") or "",
            reverse=True,
        )
        return [self.public_record(record) for record in records[: max(1, min(limit, 200))]]

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    def result_dir(self, run_id: str) -> Path | None:
        record = self._tasks.get(run_id)
        if record is None:
            raise TaskNotFoundError(run_id)
        value = record.get("result_dir")
        return Path(value) if value else None

    def cancel(self, run_id: str) -> dict[str, Any]:
        record = self._tasks.get(run_id)
        if record is None:
            raise TaskNotFoundError(run_id)
        if record["status"] == "queued":
            record["status"] = "cancelled"
            record["progress"] = 100
            record["finished_at"] = utc_now()
        elif record["status"] == "running":
            # PyTorch kernels cannot be forcefully interrupted safely. The worker
            # finishes the current inference and discards the task result.
            record["status"] = "cancelling"
            record["cancel_requested"] = True
        self._save(record)
        return self.public_record(record)

    @staticmethod
    def public_record(record: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in record.items()
            if key not in {"input_dir", "result_dir", "cancel_requested"}
        }

    async def _worker_loop(self) -> None:
        while True:
            run_id = await self._queue.get()
            try:
                record = self._tasks.get(run_id)
                if record is None or record["status"] == "cancelled":
                    continue
                record["status"] = "running"
                record["progress"] = 10
                record["started_at"] = utc_now()
                self._save(record)
                try:
                    service = self.services.get(record["model_id"])
                    if service is None:
                        raise ValueError(f"No service registered for model {record['model_id']!r}.")
                    run_dir, _result = await asyncio.to_thread(
                        service.run_task,
                        data_dir=Path(record["input_dir"]),
                        task_spec=dict(record["task_spec"]),
                        run_name=run_id,
                    )
                    if record.get("cancel_requested"):
                        record["status"] = "cancelled"
                        record["error"] = None
                    else:
                        record["status"] = "succeeded"
                        record["result_dir"] = str(run_dir)
                    record["progress"] = 100
                    record["finished_at"] = utc_now()
                except Exception as exc:  # noqa: BLE001 - task failure is persisted for API clients.
                    record["status"] = "failed"
                    record["progress"] = 100
                    record["finished_at"] = utc_now()
                    record["error_stage"] = "model_execution"
                    record["error"] = str(exc)
                self._save(record)
            finally:
                self._queue.task_done()
