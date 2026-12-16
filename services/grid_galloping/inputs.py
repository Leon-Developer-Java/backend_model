"""Model_total single-line input contract shared by agent parameters and XLSX."""
from __future__ import annotations

from collections import deque
from contextlib import closing
import math
from pathlib import Path
from zipfile import BadZipFile

from jsonschema import Draft202012Validator


LINE = {
    "elevation": ("海拔", "m", {}),
    "slope": ("坡度", "°", {"minimum": 0, "maximum": 90}),
    "aspect": ("坡向", "°", {"minimum": 0, "maximum": 360}),
    "diameter": ("导线直径", "mm", {"exclusiveMinimum": 0}),
    "lineLength": ("线路长度", "km", {"exclusiveMinimum": 0}),
    "gallopLength": ("舞动区段长度", "km", {"minimum": 0}),
    "span": ("区段档距", "m", {"exclusiveMinimum": 0}),
    "iceThickness": ("覆冰厚度", "mm", {"minimum": 0}),
    "attackAngle": ("风向与线路夹角", "°", {"minimum": 0, "maximum": 180}),
}
WEATHER = {
    "temperature": ("温度", "℃", {"exclusiveMinimum": -243.04}),
    "humidity": ("湿度", "%", {"minimum": 0, "maximum": 100}),
    "precipitation": ("降水", "mm", {"minimum": 0}),
    "windSpeed": ("风速", "m/s", {"minimum": 0}),
    "windDirection": ("风向", "°", {"minimum": 0, "maximum": 360}),
}


def _fields(fields: dict) -> dict:
    return {
        key: {"type": "number", "description": f"{name}（{unit}）", **limits}
        for key, (name, unit, limits) in fields.items()
    }


PREDICT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": list(LINE),
    "properties": {
        **_fields(LINE),
        **_fields(WEATHER),
        "weatherHistory": {
            "type": "array",
            "description": "同一线路逐小时气象记录，从早到晚。用最近 12 条，不足时复制最早记录补齐。",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": list(WEATHER),
                "properties": _fields(WEATHER),
            },
        },
    },
    # The original JSON interface also accepts a single observation at the top level.
    "if": {"required": ["weatherHistory"]},
    "then": {"not": {"anyOf": [{"required": [name]} for name in WEATHER]}},
    "else": {"required": list(WEATHER)},
}


def _records(sheet, fields: dict):
    # Bound the columns even if a workbook claims an enormous formatted region.
    rows = sheet.iter_rows(max_col=64, values_only=True)
    header = [str(cell).strip() for cell in next(rows, ())]
    columns = {}
    for name, (label, _, _) in fields.items():
        if header.count(label) != 1:
            raise ValueError(f"“{sheet.title}”缺少或重复列“{label}”，请按模板填写。")
        columns[name] = header.index(label), Draft202012Validator(fields[name][2])
    for index, row in enumerate(rows, start=2):
        if index > 10001:
            raise ValueError(f"“{sheet.title}”超过 10000 行，请仅保留所需记录。")
        if all(row[col] is None for col, _ in columns.values()):
            continue
        record = {}
        for key, (col, validator) in columns.items():
            value = row[col]
            if isinstance(value, bool) or not isinstance(value, (float, int, str)):
                raise ValueError(f"“{sheet.title}”第 {index} 行“{header[col]}”需要填写数值。")
            try:
                number = float(value)
            except ValueError as exc:
                raise ValueError(f"“{sheet.title}”第 {index} 行“{header[col]}”需要填写数值。") from exc
            if not math.isfinite(number) or not validator.is_valid(number):
                raise ValueError(f"“{sheet.title}”第 {index} 行“{header[col]}”超出有效范围。")
            record[key] = number
        yield record


def from_excel(path: Path) -> dict:
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException

    try:
        with closing(load_workbook(path, read_only=True, data_only=True, keep_links=False)) as book:
            if not {"线路参数", "气象历史"}.issubset(book.sheetnames):
                raise ValueError("Excel 必须包含“线路参数”和“气象历史”两个工作表。")
            lines = list(_records(book["线路参数"], LINE))
            if len(lines) != 1:
                raise ValueError("“线路参数”须填写一条线路，多个区段请分开提交。")
            history = deque(_records(book["气象历史"], WEATHER), maxlen=12)
            if not history:
                raise ValueError("“气象历史”须填写至少一条有效气象记录。")
            return {**lines[0], "weatherHistory": list(history)}
    except (InvalidFileException, BadZipFile, KeyError) as exc:
        raise ValueError("无法读取工作簿，请上传完整的 .xlsx 模板文件。") from exc


def normalize(payload: dict) -> tuple[dict, list]:
    error = next(Draft202012Validator(PREDICT_SCHEMA).iter_errors(payload), None)
    if error:
        raise ValueError(f"线路或气象输入错误，{error.json_path} {error.message}")
    line = {key: float(payload[key]) for key in LINE}
    if line["gallopLength"] > line["lineLength"]:
        raise ValueError("舞动区段长度不能超过线路长度，请检查长度单位是否均为 km。")
    history = payload.get("weatherHistory", [payload])[-12:]
    weather = [{key: float(row[key]) for key in WEATHER} for row in history]
    if not all(math.isfinite(v) for record in [line, *weather] for v in record.values()):
        raise ValueError("线路和气象字段须为有限数字。")
    return line, weather
