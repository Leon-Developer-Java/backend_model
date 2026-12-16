"""End-to-end forward composition of the original feature modules.

The class intentionally contains no data loading, loss, optimizer, or
training loop. It only defines the tensor contract between encoders and the
classification Transformer.
"""

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn

from .modules.EFEM import EngineeringFeatureEncoder
from .modules.Geofeature_module import AdaptivePositionalEncoding, GeoFeatureEncoder
from .modules.MFEM import MeteorologicalFeatureEncoder
from .modules.Transformer_models import TransformerForClassification


class ModelTotal(nn.Module):
    """Connect geo, engineering, meteorological, and Transformer modules.

    Inputs use the original module contracts:
    geo/engineering fields are shaped (B,) or (B, 1) and meteorology fields
    are shaped (B, T) or (B, T, 1). The five meteorological fields are
    temperature, dew-point temperature, precipitation, V wind, and U wind.
    """

    def __init__(
        self,
        d_model: int = 128,
        d_geo: int = 64,
        num_classes: int = 5,
        transformer_heads: int = 8,
        transformer_layers: int = 4,
        transformer_ff: int = 512,
        meteo_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.geo_encoder = GeoFeatureEncoder(d_model=d_model, d_g=d_geo)
        self.engineering_encoder = EngineeringFeatureEncoder(d_model=d_model)
        self.meteo_encoder = MeteorologicalFeatureEncoder(
            d_model=d_model,
            d_lstm=d_model,
            num_layers=meteo_layers,
            dropout=dropout,
        )
        self.adaptive_position = AdaptivePositionalEncoding(
            d_model=d_model,
            d_g=d_geo,
        )
        self.classifier = TransformerForClassification(
            d_model=d_model,
            n_heads=transformer_heads,
            n_layers=transformer_layers,
            d_ff=transformer_ff,
            input_dim=d_model,
            num_classes=num_classes,
        )

    @staticmethod
    def _column(value: Tensor, name: str) -> Tensor:
        if value.ndim == 1:
            value = value.unsqueeze(-1)
        if value.ndim != 2 or value.size(-1) != 1:
            raise ValueError(f"{name} must have shape (B,) or (B, 1), got {tuple(value.shape)}")
        return value

    @staticmethod
    def _sequence(value: Tensor, name: str) -> Tensor:
        if value.ndim == 2:
            value = value.unsqueeze(-1)
        if value.ndim != 3 or value.size(-1) != 1:
            raise ValueError(f"{name} must have shape (B, T) or (B, T, 1), got {tuple(value.shape)}")
        return value

    def forward(
        self,
        *,
        elevation: Tensor,
        slope: Tensor,
        aspect: Tensor,
        diameter: Tensor,
        line_length: Tensor,
        gallop_length: Tensor,
        span: Tensor,
        ice_thickness: Tensor,
        attack_angle: Tensor,
        temperature: Tensor,
        dew_temperature: Tensor,
        precipitation: Tensor,
        wind_v: Tensor,
        wind_u: Tensor,
    ) -> Dict[str, Tensor]:
        elevation = self._column(elevation, "elevation")
        slope = self._column(slope, "slope")
        aspect = self._column(aspect, "aspect")
        diameter = self._column(diameter, "diameter")
        line_length = self._column(line_length, "line_length")
        gallop_length = self._column(gallop_length, "gallop_length")
        span = self._column(span, "span")
        ice_thickness = self._column(ice_thickness, "ice_thickness")
        attack_angle = self._column(attack_angle, "attack_angle")
        temperature = self._sequence(temperature, "temperature")
        dew_temperature = self._sequence(dew_temperature, "dew_temperature")
        precipitation = self._sequence(precipitation, "precipitation")
        wind_v = self._sequence(wind_v, "wind_v")
        wind_u = self._sequence(wind_u, "wind_u")

        geo_token, geo_feature = self.geo_encoder(elevation, slope, aspect)
        engineering_token = self.engineering_encoder(
            diameter,
            line_length,
            gallop_length,
            span,
            ice_thickness,
            attack_angle,
        )
        meteo_token, meteo_sequence = self.meteo_encoder(
            temperature,
            dew_temperature,
            precipitation,
            wind_v,
            wind_u,
        )
        meteo_sequence = self.adaptive_position(meteo_sequence, geo_feature)

        prefix_tokens = torch.stack(
            (geo_token, engineering_token, meteo_token),
            dim=1,
        )
        sequence = torch.cat((prefix_tokens, meteo_sequence), dim=1)
        logits = self.classifier(sequence)

        return {
            "logits": logits,
            "sequence": sequence,
            "geo_token": geo_token,
            "engineering_token": engineering_token,
            "meteo_token": meteo_token,
            "geo_feature": geo_feature,
            "meteo_sequence": meteo_sequence,
        }
