"""Business actions using the existing model queue and authenticated run API."""
from __future__ import annotations

import base64
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

from fastapi import HTTPException
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field

from task_manager import TaskNotFoundError


BUSINESSES = {
    "pv_forecast": "光伏功率预测",
    "grid_galloping": "输电线路覆冰舞动研判",
    "multi_nowcast": "雷达个例回放与回波风险研判",
}


class ActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan_id: str = Field(pattern=r"^[a-z]+_[0-9a-f]{32}$")
    action: str = Field(min_length=1, max_length=64)
    params: dict[str, Any]
    workbook: str | None = Field(default=None, max_length=14_000_000)


def require_owner(user: str | None) -> str:
    if not user:
        raise HTTPException(401, "模型操作需要有效的用户身份。")
    return user


def check_owner(record: dict, user: str | None) -> None:
    if record["model_id"] in BUSINESSES and record["task_spec"].get("owner") != require_owner(user):
        raise HTTPException(404, "模型任务不存在。")


def decode_workbook(value: str) -> bytes:
    try:
        raw = base64.b64decode(value, validate=True)
        with ZipFile(BytesIO(raw)) as archive:
            if ("xl/workbook.xml" not in archive.namelist()
                    or sum(item.file_size for item in archive.infolist()) > 80 * 1024**2):
                raise ValueError
        return raw
    except (BadZipFile, ValueError) as exc:
        raise HTTPException(422, "请输入有效的线路预测 Excel 文件。") from exc


class BusinessModel:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.name = BUSINESSES[model_id]

    @property
    def module(self):
        # Heavy optional dependencies are loaded only for the selected business.
        return import_module("services." + self.model_id)

    def descriptor(self) -> dict:
        return {
            "id": self.model_id, "name": self.name, "status": "available",
            "input": {"type": "business_action"},
            "output": {"type": "business_result", "task_api_implemented": True},
            "actions": self.module.ACTIONS,
        }

    async def submit(self, manager, request: ActionRequest, owner: str) -> dict:
        action = self.module.ACTIONS.get(request.action)
        if not action:
            raise HTTPException(422, "未注册的业务动作。")
        schema = {"additionalProperties": False, **action["schema"]}
        if not Draft202012Validator(schema).is_valid(request.params):
            raise HTTPException(422, "业务参数与模型要求不符，请核对动作目录。")
        if bool(action.get("requires_file")) != bool(request.workbook):
            raise HTTPException(422, "所选动作与上传文件不匹配。")
        spec = {
            "action": request.action, "params": request.params, "owner": owner,
            "product": action.get("product"), "plan_id": request.plan_id,
        }
        workbook = decode_workbook(request.workbook) if request.workbook else None
        if workbook:
            spec["workbook_sha256"] = sha256(workbook).hexdigest()
        # A retry after a lost response resolves to exactly the original job.
        key = json.dumps([owner, self.model_id, request.plan_id]).encode()
        run_id = "run_" + sha256(key).hexdigest()[:32]
        try:
            existing = manager.get(run_id)
        except TaskNotFoundError:
            existing = None
        if existing:
            if existing["task_spec"] != spec:
                raise HTTPException(409, "同一确认计划不可更换参数。")
            return existing
        previous = request.params.get("previous_run_id")
        previous_data = None
        if previous:
            try:
                record = manager.get(previous)
                check_owner(record, owner)
                if (record["model_id"] != self.model_id or record["status"] != "succeeded"
                        or record["task_spec"].get("product") != "prediction"):
                    raise HTTPException(422, "前次任务与本次业务不匹配。")
                previous_data = (manager.data_root / previous / "product/meta.json").read_bytes()
            except (TaskNotFoundError, OSError) as exc:
                raise HTTPException(404, "前次任务或产品不存在。") from exc
        inputs = manager.data_root / run_id / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        names = []
        if workbook:
            (inputs / "input.xlsx").write_bytes(workbook)
            names.append("input.xlsx")
        if previous_data:
            (inputs / "previous.json").write_bytes(previous_data)
            names.append("previous.json")
        return await manager.submit(
            run_id=run_id, model_id=self.model_id, task_spec=spec,
            input_dir=inputs, input_files=names,
        )

    def run_task(self, *, data_dir: Path, task_spec: dict, run_name: str, progress_callback):
        output = data_dir.parent / "product"
        output.mkdir(exist_ok=False)
        progress_callback("executing", 20, self.name)
        result = self.module.execute(
            task_spec["action"], task_spec["params"], data_dir=data_dir,
            output_dir=output, user_id=task_spec["owner"],
        )
        if not result.get("summary") or not isinstance(result.get("rows", []), list):
            raise ValueError("业务结果缺少摘要或数据行。")
        for filename in result.get("artifacts", []):
            file = (output / filename).resolve()
            file.relative_to(output.resolve())
            if not file.is_file():
                raise ValueError("业务结果附件未生成。")
        result.update(model_id=self.model_id, run_id=run_name, status="succeeded",
                      action=task_spec["action"], product=task_spec["product"])
        (output / "meta.json").write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8",
        )
        return output, result
