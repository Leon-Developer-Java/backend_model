"""Electric-line galloping classifier, templates and domain references."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

from .inputs import PREDICT_SCHEMA, from_excel, normalize


BASE = Path(__file__).parent
TEMPLATE = "grid-risk-prediction-template.xlsx"
SAMPLE = "grid-risk-prediction-sample.xlsx"
VERSION = "Model_total/run_20261001"
REFERENCES = {
    "基础知识": "01_覆冰舞动基础知识.md",
    "数据字典": "02_预测Excel数据字典.md",
    "风险研判": "03_风险等级与研判建议.md",
    "工具说明": "04_Model_total使用说明.md",
    "现场巡检": "05_现场巡检与应急处置参考.md",
}
NO_PARAMS = {"type": "object", "properties": {}, "additionalProperties": False}
ACTIONS = {
    "predict_excel": {
        "description": "用本次上传的 .xlsx 预测单条输电线路覆冰舞动风险，提供五级概率和研判建议。",
        "schema": NO_PARAMS,
        "requires_file": True,
        "product": "prediction",
    },
    "predict": {
        "description": "使用九项线路参数及逐小时气象记录预测输电线路覆冰舞动风险。",
        "schema": PREDICT_SCHEMA,
        "product": "prediction",
    },
    "sample": {
        "description": "使用随包模拟样例运行真实模型，仅用于演示。",
        "schema": NO_PARAMS,
        "product": None,
    },
    "template": {
        "description": "下载电网预测 Excel 模板和模拟示例文件。",
        "schema": NO_PARAMS,
        "product": None,
    },
    "reference": {
        "description": "查阅电网覆冰舞动专业资料、输入要求与巡检建议。",
        "schema": {
            "type": "object",
            "properties": {"topic": {"type": "string", "enum": list(REFERENCES)}},
            "required": ["topic"],
            "additionalProperties": False,
        },
        "product": None,
    },
}


def _guidance(level: int) -> str:
    if level <= 2:
        return "跟踪气温、湿度、降水和风速，风速或冰厚持续上升时用最新 12 小时记录复测。"
    if level == 3:
        return "加强重点区段巡检，复核风向与线路夹角，并交叉检查弧垂、张力和振动监测。"
    return "优先核查偏心覆冰、脱冰冲击、相间距离与杆塔受力，向运维人员反馈，按企业规程复核。"


def _forecast(payload: dict, output_dir: Path, sample: bool) -> dict:
    from model_packages.grid_galloping.predict import LABELS, predict

    line, weather = normalize(payload)
    result = predict(line, weather)
    label = result["riskLabel"]
    probabilities = result["probabilities"]
    guidance = _guidance(result["riskLevel"])
    count = len(weather)
    warning = f"仅提供 {count} 条气象记录，已向前复制最早记录补足 12 步。" if count < 12 else None
    quality = warning or "按输入顺序使用最近 12 条气象记录，请确认逐小时连续。"
    title = ("模拟样例 · " if sample else "") + "输电线路覆冰舞动风险预测"
    summary = f"{label}，模型置信度 {max(probabilities):.2%}。{quality}{guidance}"
    if sample:
        summary = "以下预测使用模拟数据。" + summary
    limitation = "单线路推理中，海拔、导线直径、线路长度、舞动区段长度、档距和冰厚经批次标准化归零。"
    details = {
        **result,
        "warning": warning,
        "weatherHistoryCount": count,
        "guidance": guidance,
        "model_version": VERSION,
        "sample": sample,
        "model_limitation": limitation,
    }
    (output_dir / "grid_risk.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return {
        **details,
        "title": title,
        "summary": summary + limitation,
        "rows": [
            {"风险等级": name, "模型概率（%）": round(probability * 100, 4), "预测选中": "是" if name == label else "否"}
            for name, probability in zip(LABELS, probabilities)
        ],
        "artifacts": ["grid_risk.json"],
    }


def execute(action: str, params: dict, *, data_dir: Path, output_dir: Path, user_id: str) -> dict:
    if action == "template":
        for name in (TEMPLATE, SAMPLE):
            shutil.copyfile(BASE / "assets" / name, output_dir / name)
        return {
            "title": "输电线路覆冰舞动预测模板",
            "summary": "请替换模板示例值，填写一条线路及由早到晚的 12 条逐小时气象记录。",
            "rows": [{"工作表": "线路参数", "内容": "地形、线路、覆冰和夹角共九项"},
                     {"工作表": "气象历史", "内容": "温度、湿度、降水、风速、风向"}],
            "artifacts": [TEMPLATE, SAMPLE],
        }
    if action == "reference":
        topic = params["topic"]
        source = BASE / "knowledge" / REFERENCES[topic]
        shutil.copyfile(source, output_dir / "grid_reference.md")
        sections = source.read_text(encoding="utf-8-sig").split("\n## ")
        rows = []
        for section in sections[1:]:
            heading, _, content = section.partition("\n")
            rows.append({"主题": heading, "说明": content.strip()})
        return {
            "title": f"输电线路覆冰舞动 · {topic}",
            "summary": sections[0].lstrip("# ").strip(),
            "rows": rows,
            "artifacts": ["grid_reference.md"],
        }
    if action == "predict_excel":
        params = from_excel(data_dir / "input.xlsx")
    elif action == "sample":
        params = from_excel(BASE / "assets" / SAMPLE)
    elif action != "predict":
        raise ValueError("未知的电网覆冰舞动业务动作。")
    return _forecast(params, output_dir, sample=action == "sample")
