from datetime import datetime, timedelta, timezone
from fractions import Fraction
from math import ceil
import os
import re
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from pydantic import AwareDatetime, BaseModel, Field, ValidationError

STEP = timedelta(minutes=5)
SOURCE = "https://www.qweather.com/"


class WeatherUnavailable(ValueError):
    pass


class WeatherIntent(BaseModel):
    model_config = {
        "extra": "forbid", "str_strip_whitespace": True,
        "json_schema_extra": {
            "if": {"properties": {"kind": {"const": "compare"}}},
            "then": {
                "required": ["duration"],
                "properties": {"duration": {"type": "integer"}},
                "not": {"required": ["delays", "clocks"]},
            },
        },
    }

    kind: Literal["hourly", "rain", "compare"]
    location: str = Field(min_length=2, max_length=50)
    day_offset: int | None = Field(default=None, ge=0, le=6)
    hour: int | None = Field(default=None, ge=0, le=23)
    metric: Literal["hot", "cold", "wind", "rain"] | None = None
    minutes: int | None = Field(default=None, ge=1, le=120, description="分钟降水查询时长")
    duration: int | None = Field(default=None, ge=1, le=120, description="每个户外活动窗口的时长")
    delays: list[Annotated[int, Field(ge=0, le=120)]] | None = Field(default=None, min_length=2, max_length=2)
    clocks: list[Annotated[str, Field(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")]] | None = Field(default=None, min_length=2, max_length=2)
    choice: int | None = Field(default=None, ge=1, le=5)


class Place(BaseModel):
    id: str
    name: str
    label: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    tz: str


class RainPoint(BaseModel):
    at: AwareDatetime
    mm: float = Field(ge=0, allow_inf_nan=False)
    kind: str


class HourPoint(BaseModel):
    at: AwareDatetime
    condition: str
    temperature: float = Field(allow_inf_nan=False)
    wind: float = Field(ge=0, allow_inf_nan=False)
    mm: float = Field(ge=0, allow_inf_nan=False)
    probability: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)


def source_url(value):
    return value if isinstance(value, str) and re.fullmatch(r"https://(?:[a-z0-9-]+\.)*qweather\.com(?:/[^\s]*)?", value) else SOURCE


def rows(payload, key):
    data = payload.get(key)
    if not isinstance(data, list) or not data:
        raise WeatherUnavailable("所选地点和时段暂无可用的天气预报。")
    return data


class QWeather:
    def __init__(self, client):
        self.client = client

    def request(self, path, **params):
        try:
            response = self.client.get(path, params=params)
            if response.status_code == 204:
                raise WeatherUnavailable("所选地点和时段暂无可用的天气预报。")
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                raise WeatherUnavailable("所选地点和时段暂无可用的天气预报。") from error
            raise WeatherUnavailable("天气接口暂时无法提供预报，请稍后重试。") from error
        except (httpx.HTTPError, ValueError) as error:
            raise WeatherUnavailable("天气接口暂时无法提供预报，请稍后重试。") from error
        if not isinstance(payload, dict):
            raise WeatherUnavailable("天气接口返回的数据无法核验。")
        if str(payload.get("code", 200)) in {"204", "404"}:
            raise WeatherUnavailable("所选地点和时段暂无可用的天气预报。")
        if str(payload.get("code", 200)) != "200":
            raise WeatherUnavailable("天气接口暂时无法提供预报，请稍后重试。")
        return payload

    def places(self, query):
        district = re.fullmatch(r"(.+?市)(.+[区县])", query)
        name = district[2] if district else query
        params = {"location": name, "range": "cn", "number": 10, "lang": "zh"}
        if district:
            params["adm"] = district[1]
        payload = self.request("/geo/v2/city/lookup", **params)
        locations = {}
        for row in rows(payload, "location"):
            label = " · ".join(dict.fromkeys(row[key] for key in ("adm1", "adm2", "name") if row.get(key)))
            place = Place(id=row["id"], name=row["name"], label=label, latitude=row["lat"],
                          longitude=row["lon"], tz=row["tz"])
            locations[place.id] = place
        exact = [place for place in locations.values()
                 if place.name.removesuffix("市") == name.removesuffix("市")]
        return (exact or list(locations.values()))[:5]

    def hourly(self, place, hours):
        payload = self.request(f"/weather/v1/hourly/{place.latitude:.2f}/{place.longitude:.2f}",
                               hours=hours, localTime="true", lang="zh-hans")
        points = []
        for row in rows(payload, "hours"):
            if row["temperature"]["unit"] != "°C" or row["wind"]["speed"]["unit"] != "m/s" or row["precipitation"]["amount"]["unit"] != "mm":
                raise WeatherUnavailable("逐小时天气的计量单位无法核验。")
            points.append(HourPoint(
                at=row["forecastTime"], condition=row["condition"]["text"],
                temperature=row["temperature"]["value"], wind=row["wind"]["speed"]["value"],
                mm=row["precipitation"]["amount"]["value"],
                probability=row["precipitation"].get("probability"),
            ))
        return points, payload.get("metadata", {}).get("attributions") or []

    def minutely(self, place):
        payload = self.request("/v7/minutely/5m", location=f"{place.longitude:.2f},{place.latitude:.2f}", lang="zh")
        points = [RainPoint(at=row["fxTime"], mm=row["precip"], kind=row["type"])
                  for row in rows(payload, "minutely")]
        return points, payload.get("updateTime"), source_url(payload.get("fxLink")), payload.get("refer", {}).get("sources") or []


def window_report(points, start, end):
    """Compare the provider's timestamped samples in a half-open activity window."""
    origin = min(points)
    first = ceil((start - origin) / STEP)
    last = ceil((end - origin) / STEP)
    expected = [origin + i * STEP for i in range(first, last)]
    samples = [points[stamp] for stamp in expected if stamp in points]
    wet = sum(point.mm > 0 for point in samples)
    return {
        "start": start.isoformat(), "end": end.isoformat(),
        "expected": len(expected), "available": len(samples), "wet": wet,
        "max_mm": max((point.mm for point in samples), default=None),
        "complete": bool(expected) and len(expected) == len(samples),
    }, samples


def rank(window):
    return Fraction(window["wet"], window["available"]), window["max_mm"]


def clock_starts(now, clocks):
    starts = []
    for clock in clocks:
        hours, minutes = map(int, clock.split(":"))
        local = now.replace(hour=hours, minute=minutes, second=0, microsecond=0)
        starts.append(local if local >= now else local + timedelta(days=1))
    return starts


def minute_evidence(provider, place, query, now):
    samples, updated_at, link, sources = provider.minutely(place)
    points = {point.at.astimezone(now.tzinfo): point for point in samples}
    if query.kind == "rain":
        duration = query.minutes or 60
        window, samples = window_report(points, now, now + timedelta(minutes=duration))
        wet = [point for point in samples if point.mm > 0]
        if wet:
            headline = (f"已取得的时点中，降水出现在 {wet[0].at.astimezone(now.tzinfo):%H:%M} 至 "
                        f"{wet[-1].at.astimezone(now.tzinfo):%H:%M} 之间，共 {len(wet)} 个时点。")
        elif window["available"]:
            headline = "已有预报时点的降水量均为 0。"
        else:
            headline = "该时段没有可用的 5 分钟预报时点。"
        if not window["complete"]:
            headline += "请求时段资料不齐，结论仅覆盖已有时点。"
        windows, ranked = [window], []
    else:
        duration = query.duration
        explicit = bool(query.clocks or query.delays)
        if query.clocks:
            starts = clock_starts(now, query.clocks)
        elif query.delays:
            starts = [now + timedelta(minutes=delay) for delay in query.delays]
        else:
            starts = [now + i * STEP for i in range((60 - duration) // 5 + 1)]
        if explicit and len(set(starts)) != len(starts):
            raise WeatherUnavailable("请提供两个不同的出发时刻。")
        candidates = [window_report(points, start, start + timedelta(minutes=duration)) for start in starts]
        complete = [i for i, (window, _) in enumerate(candidates) if window["complete"]]
        if (explicit and len(complete) != len(candidates)) or not complete:
            headline = "候选时段的分钟预报资料不齐，暂时无法比较出发窗口。"
            ranked = []
        else:
            best = min(rank(candidates[i][0]) for i in complete)
            ranked = [i for i in complete if rank(candidates[i][0]) == best]
            if len(complete) == 1:
                headline = "目前只有一个候选窗口有完整预报。"
            elif len(ranked) == 1:
                start = datetime.fromisoformat(candidates[ranked[0]][0]["start"])
                headline = f"按这个地点的降水预报，优先考虑 {start:%m-%d %H:%M} 出发。"
            else:
                headline = f"{len(ranked)} 个候选窗口的降水指标并列，可按自己的时间安排选择。"
        indices = (list(range(len(candidates))) if explicit else
                   sorted(complete, key=lambda i: (rank(candidates[i][0]), i))[:3])
        windows = [{**candidates[i][0], "preferred": i in ranked} for i in indices]
        samples = sorted({point.at: point for i in indices for point in candidates[i][1]}.values(), key=lambda point: point.at)
        if not explicit and complete:
            headline += f"共比较 {len(complete)} 个资料完整的窗口，下面列出最多 3 个优先选项。"
    return {
        "kind": query.kind, "headline": headline, "windows": windows,
        "points": [{**point.model_dump(mode="json"), "at": point.at.astimezone(now.tzinfo).isoformat()} for point in samples],
        "updated_at": updated_at, "source_url": link, "attributions": sources,
    }


def hourly_evidence(provider, place, query, now):
    offset = query.day_offset or 0
    target = now.date() + timedelta(days=offset)
    hours, sources = provider.hourly(place, (offset + 1) * 24)
    points = [point.model_copy(update={"at": point.at.astimezone(now.tzinfo)}) for point in hours]
    points = sorted((point for point in points if point.at.date() == target and
                    (query.hour is None or query.hour == point.at.hour)), key=lambda point: point.at)
    if not points:
        raise WeatherUnavailable("该日期或时段暂无可用的逐小时预报。")
    first, last = points[0], points[-1]
    period = f"{first.at:%m-%d} 已有的 {first.at:%H:%M} 至 {last.at:%H:%M} 预报中，"
    if query.hour is not None:
        headline = (f"{first.at:%m-%d %H:%M} 预计{first.condition}，气温 {first.temperature:g} °C，"
                    f"风速 {first.wind:g} m/s，小时降水量 {first.mm:g} mm。")
    elif query.metric == "rain":
        wet = [point for point in points if point.mm > 0]
        headline = period + (f"有 {len(wet)} 个时点预计有降水，最早为 {wet[0].at:%H:%M}。"
                             if wet else "已有时点的预报降水量均为 0。")
    elif query.metric == "wind":
        windiest = max(points, key=lambda point: point.wind)
        headline = period + f"最大预报风速 {windiest.wind:g} m/s，出现在 {windiest.at:%H:%M}。"
    elif query.metric in {"hot", "cold"}:
        feature = max if query.metric == "hot" else min
        point = feature(points, key=lambda point: point.temperature)
        label = "最高" if query.metric == "hot" else "最低"
        headline = period + f"{label}气温 {point.temperature:g} °C，出现在 {point.at:%H:%M}。"
    else:
        low = min(point.temperature for point in points)
        high = max(point.temperature for point in points)
        wet_hours = sum(point.mm > 0 for point in points)
        headline = period + f"气温 {low:g} 至 {high:g} °C，有 {wet_hours} 个时点预计有降水。"
    return {
        "kind": "hourly", "headline": headline, "windows": [], "points": [point.model_dump(mode="json") for point in points],
        "updated_at": None, "source_url": SOURCE, "attributions": sources,
    }


def query_weather(params):
    query = WeatherIntent.model_validate(params)
    if query.kind == "compare":
        if query.delays and query.clocks:
            raise ValueError("请选择出发时刻或延后分钟数其中一种方式。")
        if not query.duration or (query.duration > 60 and not (query.delays or query.clocks)):
            raise ValueError("请提供活动时长。活动超过 60 分钟时，请一并给出两个出发时间。")
    host = os.getenv("NOWCAST_QWEATHER_HOST", "").strip().removeprefix("https://").rstrip("/")
    key = os.getenv("NOWCAST_QWEATHER_API_KEY", "").strip()
    if not key or not re.fullmatch(r"(?:[a-zA-Z0-9-]+\.)+qweatherapi\.com", host):
        raise WeatherUnavailable("请在模型服务配置 NOWCAST_QWEATHER_HOST 和 NOWCAST_QWEATHER_API_KEY。")
    try:
        with httpx.Client(base_url=f"https://{host}", headers={"X-QW-Api-Key": key}, timeout=8) as client:
            provider = QWeather(client)
            places = provider.places(query.location)
            if len(places) > 1 and not query.choice:
                return {
                    "title": "确认天气查询地点", "summary": "存在同名地点，请补充城市或选择序号后重查。",
                    "rows": [{"序号": i, "地点": p.label} for i, p in enumerate(places, 1)],
                    "artifacts": [],
                }
            if not places or (query.choice and query.choice > len(places)):
                raise WeatherUnavailable("地点或序号无效，请补充城市和区县。")
            place = places[(query.choice or 1) - 1]
            now = datetime.now(timezone.utc).astimezone(ZoneInfo(place.tz))
            collect = hourly_evidence if query.kind == "hourly" else minute_evidence
            data = collect(provider, place, query, now)
    except (KeyError, IndexError, AttributeError, TypeError, ValidationError, ZoneInfoNotFoundError) as e:
        raise WeatherUnavailable("和风天气数据的时间、字段或数值无法核验。") from e
    if query.kind == "hourly":
        table = [
            {"当地时间": p["at"], "天气": p["condition"], "气温 (℃)": p["temperature"],
             "风速 (m/s)": p["wind"], "降水 (mm)": p["mm"]}
            for p in data["points"]
        ]
    elif query.kind == "compare":
        table = [
            {"开始": w["start"], "结束": w["end"], "有降水时点": w["wet"], "有效时点": w["available"],
             "应有时点": w["expected"], "最大降水 (mm)": w["max_mm"], "推荐": "是" if w["preferred"] else "否"}
            for w in data["windows"]
        ]
    else:
        table = [{"当地时间": p["at"], "降水 (mm)": p["mm"], "类型": p["kind"]} for p in data["points"]]
    return {
        "title": f"{place.label} · 和风天气",
        "summary": f"{data['headline']} 时间采用 {place.tz}，来源为和风天气（{data['source_url']}）。",
        "region": place.label, "rows": table, "weather": data, "timezone": place.tz,
        "issue_time": now.isoformat(), "artifacts": [],
    }
