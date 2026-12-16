"""Adapt the PV-Agent algorithms to authenticated weather model tasks."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic

from .stations import (
    ALIASES, LOCAL_TIME, STATIONS, model_path, parse_hour, private_model, read_station, resolve_station,
)


def _catalog(user_id: str) -> dict:
    rows = []
    for station in STATIONS:
        power, _, _ = read_station(station)
        path = model_path(user_id, station)
        source = "个人" if path == private_model(user_id, station) else "随包"
        rows.append({
            "电站": ALIASES[station], "实测开始": str(power.index[0]), "实测截至": str(power.index[-1]),
            "实测时次数": len(power), "权重": source if path.is_file() else "待训练",
        })
    return {
        "title": "光伏电站目录", "summary": f"共 {len(rows)} 站，实测时间为北京时间。",
        "rows": rows, "artifacts": [],
    }


def _forecast(station, power, params, path):
    from .lstm_model import predict

    ref = params.get("ref_time")
    issue = parse_hour(ref, end_of_day=True) if ref else power.index[-1].to_pydatetime()
    result = predict(station, power, path, issue)
    start = datetime.fromisoformat(result["forecast_start"]).replace(tzinfo=LOCAL_TIME)
    rows = [
        {"北京时间": (start + timedelta(minutes=15 * i)).isoformat(timespec="minutes"), "功率 (kW)": kw}
        for i, kw in enumerate(result["power_curve_kw"])
    ]
    summary = (
        f"北京时间 {start:%Y-%m-%d} 09:00 至 18:00，峰值 {result['peak_power_kw']} kW"
        f"（{result['peak_time']}），窗口均值 {result['avg_power_kw']} kW。"
    )
    if result["recursive_hours"]:
        summary += f"末尾 {result['recursive_hours']} 小时使用模型递推。"
    return {
        **result,
        "title": "白昼功率预测", "summary": summary, "rows": rows,
        "issue_time": issue.replace(tzinfo=LOCAL_TIME).isoformat(),
        "time_start": start.isoformat(), "time_end": (start + timedelta(hours=9)).isoformat(),
        "model_version": f"LSTM-{result['trained_at']}",
    }


def _weather(station, lon, lat, last, params):
    from .era5 import query_station

    if params.get("start_date") or params.get("end_date"):
        if not (params.get("start_date") and params.get("end_date")):
            raise ValueError("查询 ERA5 需同时指定起止日期。")
        start = parse_hour(params["start_date"])
        end = parse_hour(params["end_date"], end_of_day=True)
    else:
        end = last.to_pydatetime().replace(hour=23)
        start = end.replace(hour=0) - timedelta(days=params.get("days", 7) - 1)
    if end < start:
        raise ValueError("结束日期早于开始日期。")
    result = query_station(station, lon, lat, start, end)
    daily = result["daily"]
    rows = [
        {"日期 (UTC)": day, "辐照度 (W/m²)": daily["GHI_mean"][i],
         "气温 (°C)": daily["T2M_mean"][i], "风速 (m/s)": daily["WS_mean"][i]}
        for i, day in enumerate(daily["times"])
    ]
    return {
        **result, "title": "站点 ERA5 查询", "rows": rows,
        "summary": f"UTC {start} 至 {end} 共 {result['n_hours']} 个时次，按日列出最近格点均值。",
        "time_start": start.replace(tzinfo=timezone.utc).isoformat(),
        "time_end": end.replace(tzinfo=timezone.utc).isoformat(),
    }


def _train(station, power, user_id, params):
    from .train_service import train_station

    reset = params.get("reset", False)
    epochs = params.get("epochs", 100)
    if not reset and model_path(user_id, station).is_file():
        return {"title": "模型训练", "summary": "已有可用权重，已跳过训练。", "skipped": True, "rows": []}
    start = monotonic()
    result = train_station(power, private_model(user_id, station), epochs, reset=reset)
    duration = round(monotonic() - start, 1)
    return {
        **result, "title": "模型训练", "duration_s": duration,
        "summary": f"已为本人训练 {epochs} 轮，耗时 {duration} 秒。验证 RMSE {result['val_rmse_kw']} kW。",
        "rows": [{"训练窗口": result["n_train"], "验证窗口": result["n_val"],
                  "RMSE (kW)": result["val_rmse_kw"], "MAE (kW)": result["val_mae_kw"]}],
    }


def _compare(station, power, path, metric):
    from .analytics import backtest_metrics

    result = backtest_metrics(station, power, path)
    return {
        **result, "title": "历史功率回测", "metric": metric,
        "summary": f"后 20% 验证集共 {result['val_windows']} 个窗口，RMSE {result['rmse_kw']} kW。",
        "rows": [{
            "RMSE (kW)": result["rmse_kw"], "MAE (kW)": result["mae_kw"],
            "NRMSE (%)": result["nrmse_pct"], "MAPE (%)": result["mape_pct"],
            "R²": result["r2"], "误差不超过20%的比例 (%)": result["accuracy_20pct_pct"],
        }],
    }


def _anomalies(station, power, output_dir, report):
    from .analytics import detect_anomalies
    from .report import generate_anomaly_report, RISK_LABEL, TYPE_LABEL

    result = detect_anomalies(station, power)
    rows = [
        {"异常类型": TYPE_LABEL[item["type"]], "次数": item["count"], "说明": item["detail"]}
        for item in result["anomalies"]
    ]
    if report:
        generate_anomaly_report(power, result, output_dir)
    return {
        **result, "title": "出力异常报告" if report else "出力异常检测",
        "summary": f"风险等级为{RISK_LABEL[result['risk_level']]}。{result['summary']}",
        "rows": rows, "artifacts": ["report.md", "anomaly_plot.png"] if report else [],
        "model_version": "PV-Agent anomaly rules v1",
        "time_start": power.index[0].replace(tzinfo=LOCAL_TIME).isoformat(),
        "time_end": power.index[-1].replace(tzinfo=LOCAL_TIME).isoformat(),
    }


def execute_station(action: str, params: dict, output_dir: Path, user_id: str) -> dict:
    if action == "stations":
        return _catalog(user_id)
    station = resolve_station(params["station_id"])
    power, lon, lat = read_station(station)
    path = model_path(user_id, station)
    if action == "power_predict":
        result = _forecast(station, power, params, path)
    elif action == "era5_query":
        result = _weather(station, lon, lat, power.index[-1], params)
    elif action == "train_model":
        result = _train(station, power, user_id, params)
    elif action == "data_compare":
        result = _compare(station, power, path, params.get("metric", "rmse"))
    else:
        result = _anomalies(station, power, output_dir, action == "anomaly_report")
    alias = ALIASES[station]
    return {
        "artifacts": [], **result, "station_id": station, "region": f"贵州光伏{alias}站",
        "title": f"光伏{alias}站{result['title']}", "longitude": lon, "latitude": lat,
        "last_observation": power.index[-1].replace(tzinfo=LOCAL_TIME).isoformat(),
    }
