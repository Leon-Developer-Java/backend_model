"""将光伏异常报告和曲线写入本次任务的受控结果目录。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from .stations import ALIASES, DAYLIGHT_START, DAYLIGHT_END

RISK_LABEL = {"warning": "警告", "watch": "关注", "normal": "正常"}
TYPE_LABEL = {"zero_daylight": "白昼零出力", "ramp": "功率骤变", "outlier": "统计离群"}


def generate_anomaly_report(power: pd.Series, result: dict, output_dir: Path) -> None:
    station_id = result["station_id"]
    alias = ALIASES[station_id]
    text = _build_markdown(alias, result, str(power.index[0]), str(power.index[-1]))
    (output_dir / "report.md").write_text(text, encoding="utf-8")
    _build_plot(alias, result, power, output_dir / "anomaly_plot.png")


def _build_markdown(alias: str, result: dict, data_start: str, data_end: str) -> str:
    lines = [
        "# 光伏电站出力异常检测报告",
        "",
        f"- 电站：{alias}",
        f"- 数据时间范围：{data_start} ~ {data_end}",
        f"- 报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 风险等级：{RISK_LABEL.get(result.get('risk_level'), result.get('risk_level'))}",
        f"- 分析时次：{result.get('hours')} 小时",
        f"- 峰值功率：{result.get('peak_kw')} kW",
        "",
        "## 异常摘要",
        "",
        result.get("summary") or "未检出明显异常",
        "",
    ]
    for a in result.get("anomalies") or []:
        lines.append(f"## {TYPE_LABEL.get(a.get('type'), a.get('type'))}")
        lines.append("")
        lines.append(f"- 次数：{a.get('count')}")
        lines.append(f"- 说明：{a.get('detail')}")
        if a.get("first"):
            lines.append(f"- 起始：{a.get('first')}")
        if a.get("last"):
            lines.append(f"- 结束：{a.get('last')}")
        for r in (a.get("top") or []):
            lines.append(f"- 骤变点 {r.get('ts')}：{r.get('delta_kw')} kW（{r.get('delta_pct')}%）")
        lines.append("")
    return "\n".join(lines)


def _build_plot(alias: str, result: dict, power: pd.Series, png_path: Path) -> None:
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    fonts = ["Microsoft YaHei", "SimHei", "SimSun", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"]
    with rc_context({"font.sans-serif": fonts, "axes.unicode_minus": False}):
        fig = Figure(figsize=(12, 5))
        ax = fig.subplots()
        ax.plot(power.index, power, lw=0.8, color="#409eff", label="有功功率 (kW)")
        daytime = (power.index.hour >= DAYLIGHT_START) & (power.index.hour <= DAYLIGHT_END)
        zero = power[daytime & (power < 0.01 * result["peak_kw"])]
        if not zero.empty:
            ax.scatter(zero.index, zero, s=12, color="red", label="白昼低出力")
        for anomaly in result["anomalies"]:
            for ramp in anomaly.get("top", []):
                ax.axvline(pd.Timestamp(ramp["ts"]), color="orange", lw=1.2, alpha=0.7)
        ax.set_title(f"{alias} 出力异常检测（风险等级 {RISK_LABEL[result['risk_level']]}）")
        ax.set_xlabel("电站本地时间")
        ax.set_ylabel("功率 (kW)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(png_path, dpi=110)
