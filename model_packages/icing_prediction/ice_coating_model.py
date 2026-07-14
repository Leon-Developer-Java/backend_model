"""Vectorised implementation of the supplied IceCoatingModel formula."""

from __future__ import annotations

import numpy as np


class IceCoatingModel:
    """Compute one time-step of conductor icing from ERA5 fields."""

    def __init__(self, wire_d: float = 0.026, dt: float = 3600, thick_factor: float = 1.0) -> None:
        self.D = wire_d
        self.dt = dt
        self.k_corr = thick_factor
        self.rho_a = 1.225
        self.rho_w = 1000.0
        self.Lf = 334000.0
        self.Pr = 0.71
        self.lambda_a = 0.024
        self.mu_a = 1.72e-5
        self.nu_a = self.mu_a / self.rho_a
        self.T0 = 273.15

    @staticmethod
    def mag_es(tc: np.ndarray) -> np.ndarray:
        return 6.116441 * np.exp((7.591386 * tc) / (240.7263 + tc))

    def calc_rh(self, tc: np.ndarray, tdc: np.ndarray) -> np.ndarray:
        return np.minimum(self.mag_es(tdc) / self.mag_es(tc) * 100.0, 150.0)

    def calc_lwc(self, ql: np.ndarray, qi: np.ndarray, tc: np.ndarray) -> np.ndarray:
        factor = np.where((tc >= -8.0) & (tc <= 0.0), 1.5, np.where(tc > 0.0, 1.2, 1.0))
        return np.clip(self.rho_a * (ql - qi) * 0.01 * factor, 1e-8, None)

    @staticmethod
    def ice_classify(tc: np.ndarray, rh: np.ndarray, lwc: np.ndarray, wind: np.ndarray) -> np.ndarray:
        ice_type = np.zeros_like(tc, dtype=np.int8)
        ice_type[(tc >= -2.0) & (tc <= 0.0) & (lwc >= 0.3) & (wind >= 4.0)] = 1
        ice_type[(tc >= -8.0) & (tc < -2.0) & (lwc >= 0.1)] = 2
        ice_type[tc < -8.0] = 3
        ice_type[(tc >= -2.0) & (tc <= 0.0) & (lwc < 0.3) & (rh > 120.0) & (ice_type == 0)] = 4
        return ice_type

    def calc_h(self, wind: np.ndarray) -> np.ndarray:
        reynolds = np.maximum(wind, 0.0) * self.D / self.nu_a
        nusselt = np.where(
            reynolds < 5000.0,
            0.683 * reynolds**0.466 * self.Pr ** (1.0 / 3.0),
            0.193 * reynolds**0.618 * self.Pr ** (1.0 / 3.0),
        )
        return np.clip(nusselt * self.lambda_a / self.D, 0.1, None)

    @staticmethod
    def calc_rho_ice(ice_type: np.ndarray, tc: np.ndarray, wind: np.ndarray) -> np.ndarray:
        rho = np.zeros_like(tc, dtype=np.float64)
        rime = (ice_type == 3) | (ice_type == 4)
        glaze = (ice_type == 1) | (ice_type == 2)
        rho[rime] = np.clip(200.0 + 12.0 * tc[rime] + np.where(wind[rime] >= 3.0, 8.0 * wind[rime], 24.0), 100.0, 400.0)
        rho[glaze] = np.clip(850.0 + 200.0 * (tc[glaze] + 2.0) / 2.0, 800.0, 920.0)
        return rho

    def calc_alpha1(self, ice_type: np.ndarray, wind: np.ndarray) -> np.ndarray:
        droplet_d = np.where((ice_type == 3) | (ice_type == 4), 10e-6, 50e-6)
        stokes = self.rho_w * droplet_d**2 * np.maximum(wind, 0.0) / (18.0 * self.mu_a * self.D)
        alpha = np.zeros_like(stokes, dtype=np.float64)
        rime = (ice_type == 3) | (ice_type == 4)
        glaze = (ice_type == 1) | (ice_type == 2)
        alpha[rime] = np.where(stokes[rime] < 0.1, 10.0 * stokes[rime], 1.0)
        alpha[glaze] = np.where(stokes[glaze] < 0.2, 5.0 * stokes[glaze], 1.0)
        return alpha

    def calc_alpha2(self, tabs: np.ndarray, h: np.ndarray, lwc: np.ndarray, alpha1: np.ndarray, wind: np.ndarray, ice_type: np.ndarray) -> np.ndarray:
        delta_t = self.T0 - tabs
        qf = lwc * np.maximum(wind, 0.0) * alpha1 * self.Lf * delta_t
        qc = h * delta_t
        alpha = np.divide(qc, qf, out=np.zeros_like(qc, dtype=np.float64), where=np.abs(qf) > 1e-12)
        alpha[(ice_type == 1) | (ice_type == 2)] *= 1.1
        return np.clip(alpha, 0.0, 1.0)

    def calc_ice_thickness(self, lwc: np.ndarray, alpha1: np.ndarray, alpha2: np.ndarray, rho_ice: np.ndarray, wind: np.ndarray) -> np.ndarray:
        numerator = self.rho_a * lwc * alpha1 * alpha2 * np.maximum(wind, 0.0) * self.dt
        side = np.divide(numerator, 2.0 * rho_ice, out=np.zeros_like(numerator, dtype=np.float64), where=rho_ice > 0.0)
        return 2.0 * side * self.k_corr

    def run_fields(self, tabs: np.ndarray, tdabs: np.ndarray, wind: np.ndarray, ql: np.ndarray, qi: np.ndarray) -> dict[str, np.ndarray]:
        arrays = [np.asarray(value, dtype=np.float64) for value in (tabs, tdabs, wind, ql, qi)]
        if len({value.shape for value in arrays}) != 1:
            raise ValueError("All icing input fields must have the same shape.")
        tc = arrays[0] - self.T0
        tdc = arrays[1] - self.T0
        rh = self.calc_rh(tc, tdc)
        lwc = self.calc_lwc(arrays[3], arrays[4], tc)
        ice_type = self.ice_classify(tc, rh, lwc, arrays[2])
        h = self.calc_h(arrays[2])
        rho_ice = self.calc_rho_ice(ice_type, tc, arrays[2])
        alpha1 = self.calc_alpha1(ice_type, arrays[2])
        alpha2 = self.calc_alpha2(arrays[0], h, lwc, alpha1, arrays[2], ice_type)
        increment_m = self.calc_ice_thickness(lwc, alpha1, alpha2, rho_ice, arrays[2])
        return {"ice_type": ice_type, "increment_m": increment_m, "rh": rh, "lwc": lwc}
