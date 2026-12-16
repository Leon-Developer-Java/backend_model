"""Dedicated weather-model API and single-GPU asynchronous task service."""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import os
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request as UrlRequest, urlopen
from zoneinfo import ZoneInfo

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from auth import install_auth
from business_models import BUSINESSES, ActionRequest, BusinessModel, check_owner, require_owner
from forecast_products import ForecastProductIndex, TABLES as PRODUCT_TABLES, utc_string
from runtime_paths import ModelRuntimePaths, resolve_runtime_path
from model_runtime.nowcast_runtime import RADAR_COLORS, RADAR_THRESHOLDS, list_records, select_fixed_sequence
from services.icing_prediction import IcingPredictionService
from services.precipitation_nowcasting import NowcastService
from task_manager import ModelTaskManager, TaskNotFoundError


BACKEND_DIR = Path(__file__).resolve().parent
TASK_DATA_DIR = resolve_runtime_path(os.getenv("MODEL_TASK_DATA_DIR"), default=BACKEND_DIR / "data" / "model_runs", service_cwd=Path.cwd())
SERVICE_CWD = Path.cwd().resolve()
OUTPUT_STATIC_DIR = (BACKEND_DIR / "outputs").resolve()
MAX_FILE_BYTES = int(os.getenv("MODEL_MAX_FILE_BYTES", 100 * 1024 * 1024))
MAX_TOTAL_BYTES = int(os.getenv("MODEL_MAX_TOTAL_BYTES", 1024 * 1024 * 1024))
UPLOAD_API_BASE = os.getenv("UPLOAD_API_BASE", "http://127.0.0.1:8003").rstrip("/")

OUTPUT_STATIC_DIR.mkdir(parents=True, exist_ok=True)
nowcast_service = NowcastService()
icing_service = IcingPredictionService()
product_index = ForecastProductIndex(
    TASK_DATA_DIR.parent / "forecast_products", OUTPUT_STATIC_DIR, task_root=TASK_DATA_DIR,
)
business_services = {key: BusinessModel(key) for key in BUSINESSES}
task_manager = ModelTaskManager(
    {
        **business_services,
        nowcast_service.model_id: nowcast_service,
        icing_service.model_id: icing_service,
    },
    TASK_DATA_DIR,
    products=product_index,
)
logger = logging.getLogger(__name__)
BEIJING_TIMEZONE = ZoneInfo("Asia/Shanghai")


class CatalogNowcastRequest(BaseModel):
    file_uuids: list[str] = Field(min_length=5, max_length=5)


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
        "description": "基于 GFS 预报的动态覆冰风险预测；自动任务生成未来24小时，手动上传支持 GFS 预报和 ERA5 历史回放。",
        "status": "available",
        "architecture": icing_service.architecture,
        "version": icing_service.version,
        "input": {
            "mode": "gfs_auto_or_uploaded_gfs_or_era5_file",
            "formats": [".grib", ".grib2", ".grb", ".grb2", ".nc"],
            "file_count": 1,
            "gfs_file_counts": [1, "continuous_sequence"],
            "minimum_gfs_time_steps": 2,
            "minimum_netcdf_time_steps": 2,
            "automatic_time_steps": 24,
            "step_seconds": 3600,
            "gfs_variables": ["t2m", "d2m", "u10", "v10", "tp", "clwmr", "icmr"],
            "era5_variables": ["t2m", "d2m", "u10", "v10", "tp", "clwc", "ciwc"],
            "era5_precipitation_semantics": "hourly_incremental",
            "default_source": "NOAA NOMADS GFS 0.25 degree",
            "max_file_bytes": MAX_FILE_BYTES,
            "max_total_bytes": MAX_TOTAL_BYTES,
        },
        "output": {"type": "geospatial_time_series_raster", "display_mode": "single_raster_layer", "unit": "mm", "ice_thickness_semantics": "net_thickness_from_initial_state", "task_api_implemented": True},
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
            {"key": "output_unit", "label": "结果单位", "value": "mm", "unit": "", "editable": False, "description": "从初始状态演变的净冰厚"},
        ],
    },
}

def _retain_unsubmitted_inputs(run_id: str) -> None:
    """Keep failed/unregistered uploads for an explicit, reviewed cleanup."""
    logger.warning("Input directory retained for user-reviewed cleanup: %s", run_id)


async def submit_gfs_icing_task(*, trigger: str, cycle: str | None = None) -> dict[str, Any] | None:
    resolved_cycle = icing_service.resolve_gfs_cycle(cycle)
    if trigger == "scheduled" and task_manager.has_gfs_cycle(icing_service.model_id, resolved_cycle):
        return None
    run_id = f"run_{uuid.uuid4().hex}"
    input_dir = TASK_DATA_DIR / run_id / "inputs"
    input_dir.mkdir(parents=True, exist_ok=False)
    try:
        return await task_manager.submit(
            run_id=run_id,
            model_id=icing_service.model_id,
            input_dir=input_dir,
            task_spec={"source": "gfs", "gfs_cycle": resolved_cycle, "trigger": trigger},
            input_files=[],
        )
    except Exception:
        _retain_unsubmitted_inputs(run_id)
        raise


def seconds_until_next_gfs_scheduled_run(now: datetime | None = None, *, settings: Any | None = None) -> float:
    current = (now or datetime.now(BEIJING_TIMEZONE)).astimezone(BEIJING_TIMEZONE)
    settings = settings or icing_service.settings.gfs
    candidates = [
        current.replace(hour=hour, minute=settings.scheduler_minute_local, second=0, microsecond=0)
        for hour in settings.schedule_hours_local
    ]
    target = next((candidate for candidate in candidates if candidate >= current), None)
    if target is None:
        target = candidates[0] + timedelta(days=1)
    return (target - current).total_seconds()


def seconds_until_next_gfs_nightly_run(now: datetime | None = None) -> float:
    """Compatibility alias for callers using the former once-per-day scheduler name."""
    return seconds_until_next_gfs_scheduled_run(now)


async def gfs_scheduler_loop() -> None:
    while True:
        await asyncio.sleep(seconds_until_next_gfs_scheduled_run())
        try:
            await submit_gfs_icing_task(trigger="scheduled")
        except Exception:  # noqa: BLE001 - keep scheduled forecast generation alive after one failed cycle.
            logger.exception("自动提交 GFS 覆冰任务失败")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await task_manager.start()
    scheduler_task: asyncio.Task[None] | None = None
    if icing_service.gfs_schedule_enabled:
        scheduler_task = asyncio.create_task(gfs_scheduler_loop(), name="gfs-icing-scheduler")
    try:
        yield
    finally:
        if scheduler_task is not None:
            scheduler_task.cancel()
            try:
                await scheduler_task
            except asyncio.CancelledError:
                pass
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

mimetypes.add_type("image/webp", ".webp", strict=True)
app.mount("/outputs", StaticFiles(directory=OUTPUT_STATIC_DIR), name="model-outputs")


def ok(data: Any = None, message: str = "success") -> dict[str, Any]:
    return {"code": 0, "data": data, "message": message}


def get_task_or_404(run_id: str) -> dict[str, Any]:
    try:
        return task_manager.get(run_id)
    except TaskNotFoundError:
        raise HTTPException(status_code=404, detail="模型任务不存在。") from None


def model_descriptor(model_id: str) -> dict[str, Any]:
    if model_id in business_services:
        return business_services[model_id].descriptor()
    model = MODEL_REGISTRY.get(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="专用模型不存在。")
    item = dict(model)
    if model_id == nowcast_service.model_id:
        item.update(nowcast_service.availability())
    return item


async def save_uploaded_files(
    run_id: str,
    files: list[UploadFile],
    expected_count: int | tuple[int, ...] | None,
    allowed_suffixes: tuple[str, ...],
) -> tuple[Path, list[str]]:
    accepted_counts = None if expected_count is None else ((expected_count,) if isinstance(expected_count, int) else expected_count)
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一个输入文件。")
    if accepted_counts is not None and len(files) not in accepted_counts:
        if accepted_counts == (1, 24):
            detail = "覆冰预测接受1个已合并的 GFS/NetCDF 文件，或连续的多个 GFS 文件。"
        else:
            detail = f"该模型要求{accepted_counts[0]}个输入文件，当前为{len(files)}个。"
        raise HTTPException(status_code=400, detail=detail)

    input_dir = TASK_DATA_DIR / run_id / "inputs"
    input_dir.mkdir(parents=True, exist_ok=False)
    names: list[str] = []
    total_size = 0
    try:
        for upload in files:
            original = upload.filename or ""
            safe_name = Path(original).name
            if not safe_name or safe_name != original or Path(safe_name).suffix.lower() not in allowed_suffixes:
                readable_suffixes = "、".join(allowed_suffixes)
                raise HTTPException(status_code=400, detail=f"不支持的输入文件：{original!r}；允许格式：{readable_suffixes}")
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
        _retain_unsubmitted_inputs(run_id)
        raise
    return input_dir, names


def download_catalog_nowcast_inputs(
    run_id: str,
    file_uuids: list[str],
    authorization: str,
) -> tuple[Path, list[str]]:
    if len(set(file_uuids)) != 5:
        raise ValueError("短临预报必须选择5个不同的雷达数据文件。")
    if not authorization.startswith("Bearer "):
        raise ValueError("缺少用户认证信息。")

    input_dir = TASK_DATA_DIR / run_id / "inputs"
    input_dir.mkdir(parents=True, exist_ok=False)
    names: list[str] = []
    total_size = 0
    try:
        for file_uuid in file_uuids:
            endpoint = (
                f"{UPLOAD_API_BASE}/api/catalog/nowcast/resources/"
                f"{quote(file_uuid, safe='')}/input"
            )
            request = UrlRequest(
                endpoint,
                headers={"Authorization": authorization},
                method="GET",
            )
            try:
                response_context = urlopen(request, timeout=300)
            except HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                try:
                    detail = json.loads(body).get("detail")
                except json.JSONDecodeError:
                    detail = body
                if isinstance(detail, dict):
                    detail = detail.get("message") or json.dumps(detail, ensure_ascii=False)
                raise ValueError(str(detail or f"读取雷达数据失败（HTTP {exc.code}）。")) from exc
            except URLError as exc:
                raise ValueError("无法连接数据目录服务。") from exc

            with response_context as response:
                original = str(response.headers.get("X-Weather-File-Name") or "").strip()
                safe_name = Path(original).name
                if (
                    not safe_name
                    or safe_name != original
                    or Path(safe_name).suffix.lower() != ".nc"
                    or "CAP_FMT" not in safe_name.upper()
                ):
                    raise ValueError(f"数据库资源不是模型支持的 CAP_FMT NetCDF：{original!r}")
                if safe_name in names:
                    raise ValueError(f"短临输入文件名重复：{safe_name}")

                file_size = 0
                target = input_dir / safe_name
                with target.open("xb") as output:
                    while chunk := response.read(1024 * 1024):
                        file_size += len(chunk)
                        total_size += len(chunk)
                        if file_size > MAX_FILE_BYTES:
                            raise ValueError(f"雷达文件超过大小限制：{safe_name}")
                        if total_size > MAX_TOTAL_BYTES:
                            raise ValueError("短临输入文件总大小超过限制。")
                        output.write(chunk)
                names.append(safe_name)
    except Exception:
        _retain_unsubmitted_inputs(run_id)
        raise
    return input_dir, names


def forecast_hour_from_name(name: str) -> int | None:
    match = re.search(r"(?<![A-Za-z0-9])f(\d{3})(?![A-Za-z0-9])", Path(name).stem, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def assemble_uploaded_gfs_files(input_dir: Path, names: list[str]) -> tuple[Path, list[str]]:
    """Return one GFS input, concatenating any continuous sequence of GFS steps."""
    paths = [input_dir / name for name in names]
    if len(paths) == 1:
        return paths[0], names
    if any(path.suffix.lower() == ".nc" for path in paths):
        raise ValueError("NetCDF 覆冰输入只能上传1个文件；多文件模式仅支持 GFS GRIB2。")

    ordered = sorted(((forecast_hour_from_name(path.name), path) for path in paths), key=lambda item: item[0] or -1)
    hours = [hour for hour, _ in ordered]
    if any(hour is None for hour in hours) or any(hour < 0 for hour in hours):
        raise ValueError("每个 GFS 文件名都必须包含 f000 形式的三位预报小时。")
    if any(current != previous + 1 for previous, current in zip(hours, hours[1:])):
        raise ValueError("多个 GFS 文件必须构成连续且不重复的预报小时序列，例如 f000–f024 或 f002–f026。")

    combined = input_dir / f"gfs_uploaded_f{hours[0]:03d}_f{hours[-1]:03d}.grib2"
    with combined.open("xb") as output:
        for _, source in ordered:
            with source.open("rb") as input_file:
                shutil.copyfileobj(input_file, output, length=1024 * 1024)
    return combined, [path.name for _, path in ordered]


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
    if result.get("model_id") == nowcast_service.model_id and "colorbar" not in result:
        colors = (RADAR_COLORS * 255).round().astype(int).tolist()
        result["colorbar"] = {
            "unit": "dBZ", "ticks": RADAR_THRESHOLDS[::2].tolist(),
            "colors": [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in colors],
        }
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
    if record["model_id"] in BUSINESSES:
        return result
    relative_run_dir = run_dir.resolve().relative_to(OUTPUT_STATIC_DIR).as_posix()
    base_url = f"/outputs/{relative_run_dir}/"
    for frame in result.get("frames", []):
        for key in ("truth_url", "prediction_url", "points_url", "raster_url", "grid_url"):
            if frame.get(key) and not str(frame[key]).startswith("/"):
                frame[key] = base_url + frame[key]
    for key in (
        "metrics_url",
        "lead_metrics_url",
        "input_arrays_url",
        "truth_arrays_url",
        "prediction_arrays_url",
        "icing_arrays_url",
        "icing_forecast_url",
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
            "gfs_icing_scheduler_enabled": icing_service.gfs_schedule_enabled,
            "queue_size": task_manager.queue_size,
            "activity_schema": "model-local-activity-1",
            "active_task_count": task_manager.active_task_count,
            "retention_cleanup": "user-confirmed-only",
            "runtime_path_fingerprint": ModelRuntimePaths(SERVICE_CWD, TASK_DATA_DIR, icing_service.settings.output_root).fingerprint(),
        }
    )


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    items = [model_descriptor(key) for key in MODEL_REGISTRY]
    items.extend({"id": key, "name": name, "status": "registered", "input": {"type": "business_action"}}
                 for key, name in BUSINESSES.items())
    return ok({"items": items})


@app.get("/api/models/{model_id}")
def get_model(model_id: str) -> dict[str, Any]:
    return ok(model_descriptor(model_id))


@app.get("/api/models/{model_id}/products")
def list_forecast_products(
    model_id: str, request: Request, time_start: datetime | None = None, time_end: datetime | None = None,
) -> dict[str, Any]:
    if model_id not in PRODUCT_TABLES and model_id not in BUSINESSES:
        raise HTTPException(status_code=404, detail="该模型没有预测产品目录。")
    if time_start and time_end and utc_string(time_start) > utc_string(time_end):
        raise HTTPException(status_code=422, detail="结束时间不能早于开始时间。")
    if model_id in BUSINESSES:
        owner = require_owner(request.state.model_user)
        return ok({"items": product_index.list_business(model_id, owner, time_start, time_end)})
    return ok({"items": product_index.list_products(model_id, time_start, time_end)})


@app.post("/api/model-runs/business/{model_id}", status_code=202)
async def submit_business_run(model_id: str, body: ActionRequest, request: Request):
    if model_id not in business_services:
        raise HTTPException(404, "业务模型不存在。")
    owner = require_owner(request.state.model_user)
    return ok(await business_services[model_id].submit(task_manager, body, owner))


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
    expected_count: int | tuple[int, ...] | None = (
        None if model_id == "icing_prediction" else int(mode.get("file_count", model["input"].get("file_count", 1)))
    )
    allowed_suffixes = tuple(str(value).lower() for value in model["input"].get("formats", [".nc"]))
    input_dir, names = await save_uploaded_files(run_id, files, expected_count, allowed_suffixes)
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
            input_path, input_files = assemble_uploaded_gfs_files(input_dir, names)
            if input_path.suffix.lower() == ".nc" and icing_service.is_full_era5_netcdf(input_path):
                icing_service.validate_era5_input(input_path)
                task_spec = {"input_file": input_path.name, "source": "uploaded_era5", "run_mode": run_mode}
            elif input_path.suffix.lower() == ".nc" and icing_service.is_standard_gfs_netcdf(input_path):
                icing_service.validate_gfs_input(input_path)
                task_spec = {"input_file": input_path.name, "source": "uploaded_gfs", "run_mode": run_mode}
            elif input_path.suffix.lower() == ".nc":
                icing_service.validate_input(input_path)
                task_spec = {"input_file": input_path.name, "source": "uploaded_netcdf", "run_mode": run_mode}
            else:
                icing_service.validate_gfs_input(input_path)
                task_spec = {"input_file": input_path.name, "source": "uploaded_gfs", "run_mode": run_mode}
        else:
            raise ValueError(f"未配置模型任务校验：{model_id}")
    except Exception as exc:
        _retain_unsubmitted_inputs(run_id)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    task = await task_manager.submit(
        run_id=run_id,
        model_id=model_id,
        input_dir=input_dir,
        task_spec=task_spec,
        input_files=input_files,
    )
    return ok(task, message="任务已进入模型队列。")


@app.post("/api/model-runs/nowcast/catalog", status_code=202)
async def create_catalog_nowcast_run(
    request: Request,
    payload: CatalogNowcastRequest,
) -> dict[str, Any]:
    """Create a forecast from five parsed radar resources in the shared catalog."""
    model = model_descriptor(nowcast_service.model_id)
    if model["status"] != "available":
        raise HTTPException(status_code=503, detail=model.get("detail") or "短临模型当前不可用。")

    authorization = str(request.headers.get("authorization") or "")
    run_id = f"run_{uuid.uuid4().hex}"
    try:
        input_dir, _ = await asyncio.to_thread(
            download_catalog_nowcast_inputs,
            run_id,
            payload.file_uuids,
            authorization,
        )
        records = list_records(input_dir)
        if len(records) != 5:
            raise ValueError(f"短临预报要求恰好5帧雷达数据，当前识别到{len(records)}帧。")
        selected = select_fixed_sequence(
            records,
            start_timestamp=records[0].stamp,
            total_frames=5,
            expected_step_seconds=nowcast_service.settings.expected_step_seconds,
        )
        if len(selected) != 5:
            raise ValueError("短临预报输入不是连续5帧。")
    except Exception as exc:
        _retain_unsubmitted_inputs(run_id)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        task = await task_manager.submit(
            run_id=run_id,
            model_id=nowcast_service.model_id,
            input_dir=input_dir,
            task_spec={
                "start_timestamp": selected[0].stamp,
                "run_mode": "forecast",
                "source": "catalog",
                "file_uuids": payload.file_uuids,
            },
            input_files=[record.path.name for record in selected],
        )
    except Exception:
        _retain_unsubmitted_inputs(run_id)
        raise
    return ok(task, message="数据库雷达数据已通过校验，短临预报任务已进入队列。")


@app.post("/api/model-runs/icing-gfs", status_code=202)
async def create_gfs_icing_run(cycle: str | None = None) -> dict[str, Any]:
    """Queue an on-demand GFS download and dynamic 24-hour icing forecast."""
    try:
        task = await submit_gfs_icing_task(trigger="manual", cycle=cycle)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ok(task, message="GFS 覆冰预报已进入下载和计算队列。")


@app.get("/api/model-runs")
def list_model_runs(request: Request, limit: int = 50) -> dict[str, Any]:
    return ok({"items": task_manager.list(limit, owner=request.state.model_user)})


@app.get("/api/model-runs/{run_id}")
def get_model_run(run_id: str, request: Request) -> dict[str, Any]:
    record = get_task_or_404(run_id)
    check_owner(record, request.state.model_user)
    return ok(record)


@app.get("/api/model-runs/{run_id}/result")
def get_model_run_result(run_id: str, request: Request) -> dict[str, Any]:
    check_owner(get_task_or_404(run_id), request.state.model_user)
    return ok(result_payload(run_id))


@app.get("/api/model-runs/{run_id}/artifacts/{index}")
def business_file(run_id: str, index: int, request: Request):
    record = get_task_or_404(run_id)
    check_owner(record, request.state.model_user)
    if record["model_id"] not in BUSINESSES or record["status"] != "succeeded":
        raise HTTPException(404, "附件不存在。")
    names = result_payload(run_id).get("artifacts", [])
    if not 0 <= index < len(names):
        raise HTTPException(404, "附件不存在。")
    root = (TASK_DATA_DIR / run_id / "product").resolve()
    path = (root / names[index]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(404, "附件不存在。")
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


@app.post("/api/model-runs/{run_id}/cancel")
def cancel_model_run(run_id: str, request: Request) -> dict[str, Any]:
    record = get_task_or_404(run_id)
    check_owner(record, request.state.model_user)
    if record["status"] == "running" and record.get("task_spec", {}).get("action") == "train_model":
        raise HTTPException(409, "个人模型已开始训练，无法在写入权重过程中取消。")
    try:
        return ok(task_manager.cancel(run_id), message="取消请求已处理。")
    except TaskNotFoundError:
        raise HTTPException(status_code=404, detail="模型任务不存在。") from None


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8006, reload=False, workers=1)

