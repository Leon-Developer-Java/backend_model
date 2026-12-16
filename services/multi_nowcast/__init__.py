"""Historical radar replay and independent live weather queries for AgentScope."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np

from model_packages.multi_nowcast.evidence import build_evidence
from model_packages.multi_nowcast.registry import CASES, MODELS, compatible, validate_window
from .assessment import ForecastResult, assess
from .runner import run_inference
from .weather import WeatherIntent, query_weather


def _action(description, fields, required=(), product=None):
    return {
        "description": description, "product": product,
        "schema": {"type": "object", "properties": fields, "required": list(required),
                   "additionalProperties": False},
    }


PREVIOUS = {"previous_run_id": {"type": "string", "pattern": "^run_[0-9a-f]{32}$", "description": "本人的上一次雷达回放产品编号"}}
ACTIONS = {
    "cases": _action("列出研究个例、适用模型和输入要求。", {}),
    "forecast": _action(
        "对指定历史个例首次起报，根据通道、数据域与预处理自动选模，输出未来 60 分钟回波。",
        {"case_id": {"type": "string", "enum": list(CASES)}}, ["case_id"], "prediction",
    ),
    "advance": _action(
        "对上次历史回放新增一帧观测后重新起报，对齐共同目标帧。", PREVIOUS,
        ["previous_run_id"], "prediction",
    ),
    "review": _action(
        "查询历史回放的预报帧（lead）或已到达的观测编号（observation_frame），可省略两者。",
        {**PREVIOUS, "lead": {"type": "integer", "minimum": 1, "maximum": 10},
         "observation_frame": {"type": "integer", "minimum": 1, "maximum": 20}},
        ["previous_run_id"],
    ),
    "weather": {
        "description": "和风天气。hourly 查逐小时，rain 查分钟降水，compare 比较出发窗口。地点按中国城市、区县查询。",
        "schema": WeatherIntent.model_json_schema(), "product": None,
    },
}


@dataclass(frozen=True)
class Rules:
    threshold_dbz: float
    area_fraction: float
    duration: int

    @property
    def rule_version(self):
        return f"replay-v1:dbz={self.threshold_dbz:g}:area={self.area_fraction:g}:frames={self.duration}:cikm=p95"

    @classmethod
    def from_env(cls):
        rules = cls(float(os.getenv("NOWCAST_DBZ_THRESHOLD", "40")),
                    float(os.getenv("NOWCAST_AREA_FRACTION", "0.01")),
                    int(os.getenv("NOWCAST_RISK_FRAMES", "2")))
        if not (0 < rules.threshold_dbz <= 80 and 0 < rules.area_fraction <= 1 and 1 <= rules.duration <= 10):
            raise ValueError("回放风险规则参数超出范围。")
        return rules


def _match_model(case_id):
    case = CASES.get(case_id)
    if case is None:
        raise ValueError("请选择已登记的 RadarCIKM 或 NJU-CPOL 历史个例。")
    models = [name for name, model in MODELS.items() if compatible(case, model)]
    if len(models) != 1:
        raise ValueError("无法唯一匹配数据域、变量和预处理，请核对模型目录。")
    return models[0]


def _cases():
    rows = []
    for case_id, case in CASES.items():
        model = MODELS[_match_model(case_id)]
        rows.append({
            "个例": case_id, "数据集": case["domain"], "模型": model["label"],
            "变量": "、".join(case["channels"]), "输入帧数": model["history"],
            "观测总帧数": case["frames"], "预测帧数": model["horizon"], "输出单位": model["unit"],
        })
    return {"title": "雷达历史回放目录", "summary": f"已登记 {len(rows)} 个研究个例，模型运行需另配研究资产。",
            "rows": rows, "artifacts": []}


def _validate_forecast(request, raw, path):
    result = ForecastResult.model_validate(raw)
    model = MODELS[request["model"]]
    if any(getattr(result, key) != request[key] for key in ("model", "case_id", "cutoff")):
        raise ValueError("预测结果和请求的模型、个例或起报帧不一致。")
    if any(getattr(result, key) != model[key] for key in ("version", "unit", "horizon")):
        raise ValueError("预测结果的版本、单位或预报时效不符。")
    if result.unit == "dBZ" and result.threshold != request["threshold_dbz"]:
        raise ValueError("预测结果的强回波阈值不符。")
    size = 256 if result.unit == "dBZ" else 101
    with np.load(path, allow_pickle=False) as archive:
        prediction = archive["prediction"]
        observed = archive["latest_observation"]
        mask = archive["valid_mask"]
    if (prediction.shape != (result.horizon, size, size) or observed.shape != (size, size)
            or mask.shape != observed.shape or mask.dtype != np.bool_):
        raise ValueError("回波数组维度或有效网格掩码与模型不一致。")
    evidence = build_evidence(prediction, observed, mask, result.cutoff, result.threshold)
    if evidence["frames"] != raw["frames"] or evidence["observation"] != raw["observation"]:
        raise ValueError("逐帧统计与推理输出文件不一致。")
    return result


def _review(params, previous):
    result = ForecastResult.model_validate(previous["forecast"])
    facts = previous["assessment"]["facts"]
    lead, frame = params.get("lead"), params.get("observation_frame")
    if lead is not None and frame is not None:
        raise ValueError("请单独查询预报时效或已到达的实况帧。")
    if frame is not None:
        if frame > result.cutoff:
            raise ValueError(f"模拟观测只到第 {result.cutoff} 帧，请先推进回放。")
        note = previous["observations"].get(str(frame))
        if not note:
            raise ValueError("此帧没有独立记录的观测统计。")
        summary, rows = note, []
    elif lead is not None:
        if not 1 <= lead <= result.horizon:
            raise ValueError("预报帧超出范围。")
        summary = facts.get(f"lead{lead}", "该预报帧缺少峰值证据。")
        rows = previous["rows"][lead - 1:lead]
    else:
        summary, rows = previous["summary"], previous["rows"]
    return {"title": f"历史回放复核 · {result.case_id} · 起报帧 {result.cutoff}",
            "summary": summary, "rows": rows, "artifacts": [], "model_version": result.version}


def execute(action: str, params: dict, *, data_dir: Path, output_dir: Path, user_id: str) -> dict:
    if action == "cases":
        return _cases()
    if action == "weather":
        return query_weather(params)
    if action not in ACTIONS:
        raise ValueError("不支持的雷达回放操作。")
    previous = None
    observations = {}
    active = False
    rules = Rules.from_env()
    if action in {"advance", "review"}:
        if not params.get("previous_run_id") or not (data_dir / "previous.json").is_file():
            raise ValueError("请指定本人的历史回放产品编号。")
        record = json.loads((data_dir / "previous.json").read_text(encoding="utf-8"))
        if "forecast" not in record:
            raise ValueError("指定的结果中没有雷达回放预报。")
        if action == "review":
            return _review(params, record)
        previous = ForecastResult.model_validate(record["forecast"])
        case_id = previous.case_id
        cutoff = previous.cutoff + 1
        if cutoff > CASES[case_id]["frames"]:
            raise ValueError("观测已推进至个例末帧，可复核预报或选择新个例。")
        observations = record["observations"]
        active = record["assessment"]["active"] and record["assessment"]["rule_version"] == rules.rule_version
    else:
        case_id = params["case_id"]
        cutoff = MODELS[_match_model(case_id)]["history"]
    model_id = _match_model(case_id)
    validate_window(model_id, case_id, cutoff)
    request = {
        "job_id": uuid5(NAMESPACE_URL, f"{user_id}:{output_dir.resolve()}").hex,
        "model": model_id, "case_id": case_id, "cutoff": cutoff, "threshold_dbz": rules.threshold_dbz,
    }
    raw = run_inference(request, output_dir)
    result = _validate_forecast(request, raw, output_dir / "forecast.npz")
    assessment = assess(result, previous, active, rules)
    facts = assessment["facts"]
    if "observed" in facts:
        observations[str(cutoff)] = facts["observed"].replace("最新观测是", "实况为")
    rows = [
        {"时效 (分钟)": result.lead_minutes(frame.lead), "目标帧": frame.target_frame,
         "峰值": frame.peak, "单位": result.unit, "有效格点": frame.valid_pixels,
         "达阈覆盖率": f"{frame.coverage:.2%}" if frame.coverage is not None else None,
         "集中区域": frame.region}
        for frame in result.frames
    ]
    return {
        "title": f"历史回放 · {case_id} · {MODELS[model_id]['label']} · 起报帧 {cutoff}",
        "summary": " ".join(facts[k] for k in ("risk", "peak", "trend", "change", "rule") if k in facts),
        "model_version": result.version, "rows": rows, "artifacts": ["forecast.npz"],
        "forecast": result.model_dump(), "assessment": assessment, "observations": observations,
        "frame_interval_minutes": result.frame_interval_minutes, "job_id": request["job_id"],
    }
