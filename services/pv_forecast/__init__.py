"""Station PV actions exposed through the shared model service."""

from pathlib import Path


def _station_action(description, product=None, **fields):
    return {
        "description": description,
        "product": product,
        "schema": {
            "type": "object",
            "properties": {
                "station_id": {"type": "string", "description": "光伏站号，字符串 1 至 9，也支持原站点代号。"},
                **fields,
            },
            "required": ["station_id"],
            "additionalProperties": False,
        },
    }


ACTIONS = {
    "stations": {
        "description": "列出九个电站的实测时段及当前用户可用的模型。",
        "schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "product": None,
    },
    "power_predict": _station_action(
        "用 48 小时功率预测下一个白昼 09:00 至 18:00 的 37 点功率曲线（北京时间）。",
        "prediction",
        ref_time={"type": "string", "description": "参考整点 YYYY-MM-DD HH:00；仅日期指当日 23 时，省略用实测末时次。"},
    ),
    "era5_query": _station_action(
        "查站点附近 ERA5 辐照、气温和风速（UTC）。先查缓存，缺少资料时按月请求 CDS。",
        days={"type": "integer", "minimum": 1, "default": 7, "description": "截至本站末条记录所在日期的天数。"},
        start_date={"type": "string", "description": "UTC 开始日期 YYYY-MM-DD 或整点 YYYY-MM-DD HH:00。"},
        end_date={"type": "string", "description": "UTC 结束日期或整点，包含终点，需同时提供开始日期。"},
    ),
    "data_compare": _station_action(
        "用历史序列末 20% 的滑动窗口回测 LSTM，返回全部误差指标。",
        metric={"type": "string", "enum": ["rmse", "mae", "nrmse", "mape", "r2", "accuracy"]},
    ),
    "anomaly_detect": _station_action("检测实测白昼低出力、相邻时次骤变、统计离群。"),
    "anomaly_report": _station_action("生成历史出力异常研判报告和曲线图。", "decision"),
    "train_model": _station_action(
        "训练当前用户的单站 LSTM。已有可用权重时默认跳过，重训仅更新本人的模型。",
        epochs={"type": "integer", "minimum": 1, "default": 100},
        reset={"type": "boolean", "default": False, "description": "用户明确要求重训时才开启。"},
    ),
}


def execute(action: str, params: dict, *, data_dir: Path, output_dir: Path, user_id: str) -> dict:
    from .service import execute_station

    if action not in ACTIONS:
        raise ValueError("未知光伏业务。")
    return execute_station(action, params, output_dir, user_id)
