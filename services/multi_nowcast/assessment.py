from statistics import fmean
from typing import Literal

from pydantic import BaseModel, Field, model_validator
from model_packages.multi_nowcast.registry import CASE_DOMAINS, DATASETS


Region = Literal["网格左上", "网格右上", "网格左下", "网格右下"]


class Evidence(BaseModel):
    valid_pixels: int = Field(ge=0)
    peak: float | None = Field(allow_inf_nan=False)
    coverage: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    region: Region | None


class ForecastFrame(Evidence):
    lead: int = Field(ge=1, le=12)
    target_frame: int


class ForecastResult(BaseModel):
    model: str
    case_id: str
    cutoff: int
    horizon: int
    version: str
    unit: str
    elapsed_seconds: float = Field(ge=0, allow_inf_nan=False)
    artifact: Literal["forecast.npz"]
    threshold: float | None = Field(allow_inf_nan=False)
    observation: Evidence
    frames: list[ForecastFrame]

    @property
    def frame_interval_minutes(self):
        return DATASETS[CASE_DOMAINS[self.case_id]]["frame_interval_minutes"]

    def lead_minutes(self, lead):
        return self.frame_interval_minutes * lead

    @model_validator(mode="after")
    def validate_alignment(self):
        if len(self.frames) != self.horizon or any(
            frame.lead != lead or frame.target_frame != self.cutoff + lead
            for lead, frame in enumerate(self.frames, start=1)
        ):
            raise ValueError("forecast leads are not aligned with the observation cutoff")
        return self


def coverage_text(frame):
    return f"{frame.coverage:.2%}" if frame.coverage is not None else "覆盖比例缺失"


def assess(result, previous, was_active, settings):
    runs = []
    run = []
    for frame in result.frames:
        if frame.coverage is not None and frame.coverage >= settings.area_fraction:
            run.append(frame)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    qualifying = next((frames for frames in runs if len(frames) >= settings.duration), [])
    evidence_missing = result.threshold is None or any(frame.coverage is None for frame in result.frames)
    if qualifying:
        status = "持续关注" if was_active else "首次触发"
        active = True
    elif evidence_missing:
        status, active = "证据不足", was_active
    else:
        status, active = "本次未达条件", False

    facts = {}
    relative = result.unit != "dBZ"
    label = "相对高回波关注" if relative else "强回波关注"
    risk_window = None
    if qualifying:
        first, last = qualifying[0], qualifying[-1]
        largest = max(qualifying, key=lambda frame: frame.coverage)
        risk_window = {"start": first.lead, "end": last.lead, "region": largest.region}
        location = f"，主要集中在{largest.region}" if largest.region else ""
        facts["risk"] = (
            f"{label} · {status}。预计从起报后 {result.lead_minutes(first.lead)} 至 {result.lead_minutes(last.lead)} 分钟连续满足条件"
            f"{location}，其中最大覆盖比例为 {coverage_text(largest)}。"
        )
    else:
        facts["risk"] = f"{label} · {status}。"
        if status == "证据不足":
            facts["risk"] += "当前预测的有效网格或回波阈值不足以完整评估。"
    if result.threshold is not None:
        threshold = f"{result.threshold:g} dBZ" if not relative else f"{result.threshold:.3f}（初始正回波的第 95 百分位）"
        facts["rule"] = f"触发条件为达到 {threshold} 的像素占有效网格至少 {settings.area_fraction:.2%}，并持续 {settings.duration} 个预报帧。"
    if result.observation.peak is not None:
        facts["observed"] = (
            f"最新观测是第 {result.cutoff} 帧。观测峰值为 {result.observation.peak:.3f} {result.unit}"
            f"，阈值覆盖比例为 {coverage_text(result.observation)}。"
        )
    peaks = [frame for frame in result.frames if frame.peak is not None]
    if peaks:
        peak = max(peaks, key=lambda item: item.peak)
        facts["peak"] = f"预报峰值出现在起报后 {result.lead_minutes(peak.lead)} 分钟，为 {peak.peak:.3f} {result.unit}。"
    known = [frame for frame in result.frames if frame.coverage is not None]
    if len(known) > 1:
        first, last = known[0], known[-1]
        facts["trend"] = (
            f"阈值覆盖比例从起报后 {result.lead_minutes(first.lead)} 分钟的 {coverage_text(first)} "
            f"变为起报后 {result.lead_minutes(last.lead)} 分钟的 {coverage_text(last)}。"
        )
    if previous is not None and previous.threshold is not None and previous.threshold == result.threshold:
        by_target = {frame.target_frame: frame.coverage for frame in previous.frames}
        differences = [
            frame.coverage - by_target[frame.target_frame] for frame in result.frames
            if frame.coverage is not None and by_target.get(frame.target_frame) is not None
        ]
        if differences:
            change = fmean(differences) * 100
            facts["change"] = f"与上次起报对齐的 {len(differences)} 个目标帧中，阈值覆盖比例平均变化 {change:+.2f} 个百分点。"
    for frame in result.frames:
        if frame.peak is None:
            continue
        location = f"，主要在{frame.region}" if frame.region else ""
        facts[f"lead{frame.lead}"] = (
            f"起报后 {result.lead_minutes(frame.lead)} 分钟对应目标第 {frame.target_frame} 帧，预报峰值为 "
            f"{frame.peak:.3f} {result.unit}，阈值覆盖比例为 {coverage_text(frame)}{location}。"
        )
    return {
        "active": active, "status": status, "facts": facts,
        "rule_version": settings.rule_version, "risk_window": risk_window,
    }
