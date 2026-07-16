"""Dedicated weather-model API and single-GPU asynchronous task service."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from auth import install_auth
from model_runtime.nowcast_runtime import list_records, select_fixed_sequence
from services.icing_prediction import IcingPredictionService
from services.precipitation_nowcasting import NowcastService
from task_manager import ModelTaskManager, TaskNotFoundError


BACKEND_DIR = Path(__file__).resolve().parent
TASK_DATA_DIR = Path(os.getenv("MODEL_TASK_DATA_DIR", BACKEND_DIR / "data" / "model_runs")).resolve()
OUTPUT_STATIC_DIR = (BACKEND_DIR / "outputs").resolve()
MAX_FILE_BYTES = int(os.getenv("MODEL_MAX_FILE_BYTES", 100 * 1024 * 1024))
MAX_TOTAL_BYTES = int(os.getenv("MODEL_MAX_TOTAL_BYTES", 1024 * 1024 * 1024))

OUTPUT_STATIC_DIR.mkdir(parents=True, exist_ok=True)
nowcast_service = NowcastService()
icing_service = IcingPredictionService()
task_manager = ModelTaskManager(
    {
        nowcast_service.model_id: nowcast_service,
        icing_service.model_id: icing_service,
    },
    TASK_DATA_DIR,
)


MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "precipitation_nowcasting": {
        "id": "precipitation_nowcasting",
        "name": "降水短临预报",
        "description": "使用5帧组合反射率预报未来20帧，并支持25帧真实值评估。",
        "status": "available",
        "architecture": "motipre_phaseplus_amp_hier",
        "version": "ckpt-37440",
        "input": {
            "mode": "forecast",
            "formats": [".nc"],
            "frames_total": 5,
            "frames_in": 5,
            "step_seconds": 360,
            "variable": "observation.prdt_crf_raw_log",
            "max_file_bytes": MAX_FILE_BYTES,
            "max_total_bytes": MAX_TOTAL_BYTES,
        },
        "output": {
            "type": "geospatial_time_series_forecast",
            "forecast_frames": 20,
            "unit": "dBZ",
            "task_api_implemented": True,
        },
        "run_modes": {
            "forecast": {
                "label": "业务预报",
                "description": "上传5帧历史观测，生成未来20帧预报。",
                "file_count": 5,
                "default": True,
            },
            "evaluation": {
                "label": "模型评估",
                "description": "上传5帧历史观测和20帧未来真实值，生成对比与指标。",
                "file_count": 25,
                "default": False,
            },
        },
        "parameters": [
            {"key": "frames_in", "label": "历史输入", "value": 5, "unit": "帧", "editable": False, "description": "模型固定输入长度"},
            {"key": "frames_out", "label": "预报长度", "value": 20, "unit": "帧", "editable": False, "description": "未来两小时共20个时次"},
            {"key": "step_minutes", "label": "时间间隔", "value": 6, "unit": "分钟", "editable": False, "description": "相邻输入与输出时次间隔"},
        ],
    },
    "icing_prediction": {
        "id": "icing_prediction",
        "name": "覆冰预测",
        "description": "面向输电线路等场景的覆冰风险预测任务。",
        "status": "available",
        "architecture": icing_service.architecture,
        "version": icing_service.version,
        "input": {
            "mode": "single_24_hour_netcdf",
            "formats": [".nc"],
            "file_count": 1,
            "time_steps": 24,
            "step_seconds": 3600,
            "variables": ["t", "d2m", "u10", "clwc", "ciwc"],
            "max_file_bytes": MAX_FILE_BYTES,
            "max_total_bytes": MAX_TOTAL_BYTES,
        },
        "output": {"type": "geospatial_time_series_points", "display_mode": "single_point_markers", "unit": "mm", "task_api_implemented": True},
        "run_modes": {
            "forecast": {
                "label": "业务预报",
                "description": "运行24小时覆冰预测。",
                "file_count": 1,
                "default": True,
            }
        },
        "parameters": [
            {"key": "time_steps", "label": "预报长度", "value": 24, "unit": "小时", "editable": False, "description": "固定24个逐小时时次"},
            {"key": "output_unit", "label": "结果单位", "value": "mm", "unit": "", "editable": False, "description": "累计覆冰厚度"},
        ],
    },
}

@asynccontextmanager
async def lifespan(_app: FastAPI):
    await task_manager.start()
    try:
        yield
    finally:
        await task_manager.stop()


app = FastAPI(
    title="Weather Dedicated Model Backend",
    description="降水短临预报与后续专用模型的统一异步任务服务。",
    version="0.2.0",
    lifespan=lifespan,
)

# 模型目录、任务接口和结果图层沿用管理端权限：role >= 2。
install_auth(
    app,
    [
        ("/api/models", 2),
        ("/api/model-runs", 2),
        ("/outputs", 2),
    ],
)

cors_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,"
    "http://localhost:5174,http://127.0.0.1:5174,"
    "http://localhost:5177,http://127.0.0.1:5177",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[item.strip() for item in cors_origins if item.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=OUTPUT_STATIC_DIR), name="model-outputs")


def ok(data: Any = None, message: str = "success") -> dict[str, Any]:
    return {"code": 0, "data": data, "message": message}


def get_task_or_404(run_id: str) -> dict[str, Any]:
    try:
        return task_manager.get(run_id)
    except TaskNotFoundError:
        raise HTTPException(status_code=404, detail="模型任务不存在。") from None


def model_descriptor(model_id: str) -> dict[str, Any]:
    model = MODEL_REGISTRY.get(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="专用模型不存在。")
    item = dict(model)
    if model_id == nowcast_service.model_id:
        item.update(nowcast_service.availability())
    return item


async def save_uploaded_files(run_id: str, files: list[UploadFile], expected_count: int) -> tuple[Path, list[str]]:
    if len(files) != expected_count:
        raise HTTPException(status_code=400, detail=f"该模型要求{expected_count}个NetCDF文件，当前为{len(files)}个。")

    input_dir = TASK_DATA_DIR / run_id / "inputs"
    input_dir.mkdir(parents=True, exist_ok=False)
    names: list[str] = []
    total_size = 0
    try:
        for upload in files:
            original = upload.filename or ""
            safe_name = Path(original).name
            if not safe_name or safe_name != original or Path(safe_name).suffix.lower() != ".nc":
                raise HTTPException(status_code=400, detail=f"非法NetCDF文件名：{original!r}")
            if safe_name in names:
                raise HTTPException(status_code=400, detail=f"文件名重复：{safe_name}")

            file_size = 0
            target = input_dir / safe_name
            with target.open("xb") as output:
                while chunk := await upload.read(1024 * 1024):
                    file_size += len(chunk)
                    total_size += len(chunk)
                    if file_size > MAX_FILE_BYTES:
                        raise HTTPException(status_code=413, detail=f"文件超过大小限制：{safe_name}")
                    if total_size > MAX_TOTAL_BYTES:
                        raise HTTPException(status_code=413, detail="上传文件总大小超过限制。")
                    output.write(chunk)
            names.append(safe_name)
            await upload.close()
    except Exception:
        shutil.rmtree(TASK_DATA_DIR / run_id, ignore_errors=True)
        raise
    return input_dir, names


def result_payload(run_id: str) -> dict[str, Any]:
    record = get_task_or_404(run_id)
    if record["status"] != "succeeded":
        raise HTTPException(
            status_code=409,
            detail={"message": "任务尚未成功完成。", "status": record["status"]},
        )
    run_dir = task_manager.result_dir(run_id)
    if run_dir is None:
        raise HTTPException(status_code=500, detail="任务结果目录缺失。")
    meta_file = run_dir / "meta.json"
    if not meta_file.is_file():
        raise HTTPException(status_code=500, detail="任务结果元数据缺失。")

    result = json.loads(meta_file.read_text(encoding="utf-8"))
    provenance = dict(result.get("provenance") or {})
    provenance.update(
        {
            "submitted_at": record.get("submitted_at"),
            "started_at": record.get("started_at"),
            "finished_at": record.get("finished_at"),
            "inference_seconds": result.get("inference_seconds"),
        }
    )
    result["provenance"] = provenance
    relative_run_dir = run_dir.resolve().relative_to(OUTPUT_STATIC_DIR).as_posix()
    base_url = f"/outputs/{relative_run_dir}/"
    for frame in result.get("frames", []):
        for key in ("truth_url", "prediction_url", "points_url"):
            if frame.get(key) and not str(frame[key]).startswith("/"):
                frame[key] = base_url + frame[key]
    for key in (
        "metrics_url",
        "lead_metrics_url",
        "input_arrays_url",
        "truth_arrays_url",
        "prediction_arrays_url",
        "icing_arrays_url",
    ):
        if result.get(key) and not str(result[key]).startswith("/"):
            result[key] = base_url + result[key]
    result["meta_url"] = base_url + "meta.json"
    return result


@app.get("/")
def root() -> dict[str, Any]:
    return ok({"service": "weather-dedicated-model-backend", "docs": "/docs"})


@app.get("/api/health")
def health() -> dict[str, Any]:
    return ok(
        {
            "status": "online",
            "mode": "async_task_service",
            "model_device": nowcast_service.device,
            "nowcast": nowcast_service.availability(),
            "queue_size": task_manager.queue_size,
        }
    )


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    return ok({"items": [model_descriptor(model_id) for model_id in MODEL_REGISTRY]})


@app.get("/api/models/{model_id}")
def get_model(model_id: str) -> dict[str, Any]:
    return ok(model_descriptor(model_id))


@app.post("/api/model-runs", status_code=202)
async def create_model_run(
    model_id: str = Form(...),
    files: list[UploadFile] = File(...),
    start_timestamp: str | None = Form(None),
    run_mode: str = Form("forecast"),
) -> dict[str, Any]:
    model = model_descriptor(model_id)
    if model["status"] != "available":
        raise HTTPException(status_code=501, detail="该模型的任务运行时尚未接入。")

    mode = model.get("run_modes", {}).get(run_mode)
    if mode is None:
        raise HTTPException(status_code=400, detail=f"该模型不支持运行模式：{run_mode}")

    run_id = f"run_{uuid.uuid4().hex}"
    expected_count = int(mode.get("file_count", model["input"].get("file_count", 1)))
    input_dir, names = await save_uploaded_files(run_id, files, expected_count)
    try:
        if model_id == "precipitation_nowcasting":
            records = list_records(input_dir)
            selected_start = start_timestamp or records[0].stamp
            selected = select_fixed_sequence(
                records,
                start_timestamp=selected_start,
                total_frames=expected_count,
                expected_step_seconds=360,
            )
            if len(records) != len(selected):
                raise ValueError(f"上传目录必须恰好包含指定连续窗口的{expected_count}帧数据。")
            task_spec = {"start_timestamp": selected_start, "run_mode": run_mode}
            input_files = [record.path.name for record in selected]
        elif model_id == "icing_prediction":
            icing_service.validate_input(input_dir / names[0])
            task_spec = {"input_file": names[0], "run_mode": run_mode}
            input_files = names
        else:
            raise ValueError(f"未配置模型任务校验：{model_id}")
    except Exception as exc:
        shutil.rmtree(TASK_DATA_DIR / run_id, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    task = await task_manager.submit(
        run_id=run_id,
        model_id=model_id,
        input_dir=input_dir,
        task_spec=task_spec,
        input_files=input_files,
    )
    return ok(task, message="任务已进入模型队列。")


@app.get("/api/model-runs")
def list_model_runs(limit: int = 50) -> dict[str, Any]:
    return ok({"items": task_manager.list(limit)})


@app.get("/api/model-runs/{run_id}")
def get_model_run(run_id: str) -> dict[str, Any]:
    return ok(get_task_or_404(run_id))


@app.get("/api/model-runs/{run_id}/result")
def get_model_run_result(run_id: str) -> dict[str, Any]:
    return ok(result_payload(run_id))


@app.post("/api/model-runs/{run_id}/cancel")
def cancel_model_run(run_id: str) -> dict[str, Any]:
    try:
        return ok(task_manager.cancel(run_id), message="取消请求已处理。")
    except TaskNotFoundError:
        raise HTTPException(status_code=404, detail="模型任务不存在。") from None


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8006, reload=False, workers=1)

