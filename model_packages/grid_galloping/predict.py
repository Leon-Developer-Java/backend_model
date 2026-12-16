"""CPU inference for the released Model_total run_20261001 classifier."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import math
from pathlib import Path

import torch

from .model_total import ModelTotal


CHECKPOINT = Path(__file__).parent / "checkpoints" / "best_model.pt"
SHA256 = "ed729a5a3b0eac3f746b16aad52d90d448cce3295a6abf15fbfe99751d3ecd14"
LABELS = ("TAAI/一级", "二级", "三级", "四级", "五级")


@lru_cache(maxsize=1)
def _classifier():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError("缺少 Model_total 的 run_20261001/best_model.pt 权重。")
    with CHECKPOINT.open("rb") as source:
        if sha256(source.read()).hexdigest() != SHA256:
            raise ValueError("Model_total 权重与 run_20261001 版本不匹配。")
        source.seek(0)
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    model = ModelTotal(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.eval(), checkpoint["best_val_accuracy"]


def _meteorology(row: dict) -> list[float]:
    temperature = row["temperature"]
    humidity = max(row["humidity"], 1.0)
    gamma = math.log(humidity / 100.0) + 17.625 * temperature / (243.04 + temperature)
    dewpoint = 243.04 * gamma / (17.625 - gamma)
    direction = math.radians(row["windDirection"])
    wind_v = -row["windSpeed"] * math.cos(direction)
    wind_u = -row["windSpeed"] * math.sin(direction)
    return [temperature, dewpoint, row["precipitation"], wind_v, wind_u]


@torch.inference_mode()
def predict(line: dict, weather: list) -> dict:
    model, validation_accuracy = _classifier()
    padded = [weather[0]] * (12 - len(weather)) + weather
    meteo = torch.tensor([_meteorology(row) for row in padded], dtype=torch.float32)
    # Match the two identical samples used by the author for batch-wise std.
    static = {
        "elevation": line["elevation"],
        "slope": line["slope"],
        "aspect": line["aspect"],
        "diameter": line["diameter"],
        "line_length": line["lineLength"],
        "gallop_length": line["gallopLength"],
        "span": line["span"],
        "ice_thickness": line["iceThickness"],
        "attack_angle": line["attackAngle"],
    }
    fields = ("temperature", "dew_temperature", "precipitation", "wind_v", "wind_u")
    tensors = {key: torch.tensor([value, value], dtype=torch.float32) for key, value in static.items()}
    tensors.update({key: meteo[:, col].repeat(2, 1) for col, key in enumerate(fields)})
    probabilities = torch.softmax(model(**tensors)["logits"], dim=-1)[0]
    if not torch.isfinite(probabilities).all():
        raise ValueError("风险预测出现非有限值，请检查输入的数量级和计量单位。")
    index = int(probabilities.argmax().item())
    return {
        "predictedClass": index,
        "riskLevel": index + 1,
        "riskLabel": LABELS[index],
        "probabilities": [round(float(p), 6) for p in probabilities],
        "weatherHistoryRepeated": len(weather) < 12,
        "bestValidationAccuracy": validation_accuracy,
    }
