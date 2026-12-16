"""Small persistent single-GPU task queue for backend_model."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from cleanup_plan import CleanupApprovalRequired
from forecast_products import BUSINESS_TABLES, ForecastProductIndex

logger = logging.getLogger(__name__)

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskNotFoundError(KeyError):
    pass


class ModelTaskManager:
    def __init__(self, services: dict[str, Any], data_root: Path, *,
                 products: ForecastProductIndex | None = None) -> None:
        self.services = services
        self.products = products
        self.data_root = Path(data_root).resolve()
        self.data_root.mkdir(parents=True, exist_ok=True)
        self._tasks: dict[str, dict[str, Any]] = {}
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None

    @property
    def active_task_count(self) -> int:
        return sum(record.get("status") in {"queued", "running", "cancelling"}
                   for record in self._tasks.values())

    async def start(self) -> None:
        self._load_existing_tasks()
        if self.products is not None:
            self.products.initialize()
            for record in self._tasks.values():
                self.products.publish(record)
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

    def _update_stage(
        self,
        record: dict[str, Any],
        stage: str,
        *,
        progress: int | None = None,
        detail: str | None = None,
        artifacts: list[str] | None = None,
        retry_count: int | None = None,
    ) -> None:
        history = record.setdefault("stage_history", [])
        if not history or history[-1].get("stage") != stage:
            history.append({"stage": stage, "started_at": utc_now(), "detail": detail})
        elif detail is not None:
            history[-1]["detail"] = detail
        if artifacts:
            history[-1]["artifacts"] = list(dict.fromkeys(artifacts))
        if retry_count is not None:
            history[-1]["retry_count"] = max(0, int(retry_count))
        record["stage"] = stage
        if progress is not None:
            record["progress"] = max(0, min(100, int(progress)))
        self._save(record)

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
            "stage": "queued",
            "stage_history": [{"stage": "queued", "started_at": utc_now(), "detail": "等待任务执行"}],
            "failed_stage": None,
            "artifacts": {},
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

    def list(self, limit: int = 50, *, owner: str | None = None) -> list[dict[str, Any]]:
        records = sorted(
            (record for record in self._tasks.values()
             if record.get("model_id") not in BUSINESS_TABLES
             or (owner and (record.get("task_spec") or {}).get("owner") == owner)),
            key=lambda item: item.get("submitted_at") or "",
            reverse=True,
        )
        return [self.public_record(record) for record in records[: max(1, min(limit, 200))]]

    def has_gfs_cycle(self, model_id: str, cycle: str) -> bool:
        """Avoid submitting the same scheduled GFS cycle after a process restart."""
        for record in self._tasks.values():
            spec = record.get("task_spec", {})
            if (
                record.get("model_id") == model_id
                and spec.get("source") == "gfs"
                and spec.get("gfs_cycle") == cycle
                and record.get("status") in {"queued", "running", "cancelling", "succeeded"}
            ):
                return True
        return False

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
    def _record_time(record: dict[str, Any]) -> datetime | None:
        value = record.get("finished_at") or record.get("submitted_at")
        if not value:
            return None
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            return None

    def cleanup_model_artifacts(
        self,
        model_id: str,
        *,
        input_retention_days: int,
        record_retention_days: int,
    ) -> dict[str, int]:
        """Reject legacy automatic deletion; retain compatibility without side effects."""
        raise CleanupApprovalRequired("Automatic cleanup is disabled. Generate a model_cleanup_plan manifest, obtain explicit user confirmation, and perform a separate controlled maintenance task.")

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
                record["started_at"] = utc_now()
                self._update_stage(record, "running", progress=10, detail="模型任务已开始")
                try:
                    service = self.services.get(record["model_id"])
                    if service is None:
                        raise ValueError(f"No service registered for model {record['model_id']!r}.")

                    def report(
                        stage: str,
                        progress: int,
                        detail: str | None = None,
                        *,
                        artifacts: list[str] | None = None,
                        retry_count: int | None = None,
                    ) -> None:
                        if record["status"] == "running":
                            self._update_stage(
                                record,
                                stage,
                                progress=progress,
                                detail=detail,
                                artifacts=artifacts,
                                retry_count=retry_count,
                            )

                    run_dir, _result = await asyncio.to_thread(
                        service.run_task,
                        data_dir=Path(record["input_dir"]),
                        task_spec=dict(record["task_spec"]),
                        run_name=run_id,
                        progress_callback=report,
                    )
                    if record.get("cancel_requested"):
                        record["status"] = "cancelled"
                        record["error"] = None
                    else:
                        record["status"] = "succeeded"
                        record["result_dir"] = str(run_dir)
                        if record["model_id"] == "icing_prediction":
                            record["artifacts"] = {
                                "input": [
                                    value
                                    for value in (_result.get("raw_input_file"), _result.get("prepared_input_file"))
                                    if value
                                ],
                                "output": [
                                    value
                                    for value in (_result.get("icing_forecast_url"),)
                                    if value
                                ],
                                "raster_frame_count": len(_result.get("frames", [])),
                            }
                        self._update_stage(record, "completed", progress=100, detail="结果已生成")
                    if record.get("cancel_requested"):
                        record["progress"] = 100
                        self._save(record)
                    record["finished_at"] = utc_now()
                except Exception as exc:  # noqa: BLE001 - task failure is persisted for API clients.
                    record["status"] = "failed"
                    record["progress"] = 100
                    record["finished_at"] = utc_now()
                    record["error_stage"] = "model_execution"
                    error = str(exc)
                    if record["model_id"] in BUSINESS_TABLES and not (
                        isinstance(exc, ValueError)
                        or (isinstance(exc, FileNotFoundError) and exc.filename is None)
                    ):
                        # Keep unexpected paths, remote connection details and traces out of chat.
                        logger.exception("Business model task %s failed", run_id)
                        error = "业务任务执行失败，请按任务编号检查模型服务日志。"
                    record["error"] = error
                    record["failed_stage"] = record.get("stage")
                    history = record.setdefault("stage_history", [])
                    if history:
                        history[-1]["error"] = error
                self._save(record)
                if self.products is not None and record["status"] == "succeeded":
                    await asyncio.to_thread(self.products.publish, record)
            finally:
                self._queue.task_done()
